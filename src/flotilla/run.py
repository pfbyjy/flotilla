"""Unified async `Flotilla` / `Run` runtime powering both Python SDK and GitHub-Actions-style Workflows.

Every execution primitive (`harbor_task`, `agent`, `map`, `swarm`, `pod_map`, `dag`, `workflow`)
runs through one clean engine:
- Unique Harbor `trial_name` per run + node (prevents cross-run Docker Compose collisions)
- Runtime `upload_file` input staging (zero Dockerfile rebuilds during live prod runs)
- Event-driven streaming scheduler in `Run.workflow()` with matrix support for all job kinds
- Quorum-aware manifest status, secret templatization, and frozen snapshots for `flotilla promote`
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import (
    AgentConfig as HarborAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as HarborEnvConfig,
)
from harbor.models.trial.config import (
    TaskConfig as HarborTrialTaskConfig,
)
from harbor.models.trial.config import (
    TrialConfig,
    templatize_sensitive_env,
)
from harbor.models.trial.config import (
    VerifierConfig as HarborVerifierConfig,
)
from harbor.trial.trial import Trial

from flotilla.control import (
    ControlChannel,
    SessionMemory,
    reset_active_control_channel,
    reset_active_session_memory,
    set_active_control_channel,
    set_active_session_memory,
)
from flotilla.events import EventLog
from flotilla.models.agents import AgentRef, AgentSpec
from flotilla.models.dag import (
    BoardConfig,
    CollabParticipant,
    ExecutionConfig,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    StepFile,
    StepInput,
    StepOutput,
    StepRetryConfig,
    TaskEnvironmentSection,
)
from flotilla.models.run import (
    EnvironmentSpec,
    EnvRef,
    ModelUsageRecord,
    NodeRecord,
    RunManifest,
    ServiceSpec,
)
from flotilla.models.workflow import (
    JobSpec,
    JobStep,
    Workflow,
    expand_matrix,
    parse_input_ref,
    render_matrix_template,
)
from flotilla.runtime.compiler import FlotillaCompiler, sanitize_task_config_secrets, slugify
from flotilla.runtime.step_dag import install_flotilla_runtime
from flotilla.runtime.usage import merge_model_usage
from flotilla.settings import FlotillaSettings


def _sanitize_env_spec(env: EnvironmentSpec) -> EnvironmentSpec:
    return env.model_copy(
        update={
            "env": templatize_sensitive_env(env.env),
            "services": {
                k: v.model_copy(update={"env": templatize_sensitive_env(v.env)})
                for k, v in env.services.items()
            },
        }
    )


def _referenced_agents(
    cfg: FlotillaTaskConfig,
    all_agents: dict[str, AgentSpec],
) -> dict[str, AgentSpec]:
    """Keep agents referenced by `cfg.steps` (or all agents when any swarm is dynamic)."""
    if any(step.mode in ("collab", "swarm") and step.board.dynamic for step in cfg.steps):
        return {k: all_agents[k] for k in sorted(all_agents)}
    used: set[str] = set()
    for step in cfg.steps:
        if step.agent_name:
            used.add(step.agent_name)
        for p in step.participants:
            if isinstance(p.agent, str):
                used.add(p.agent)
        for sub in step.loop_steps:
            if sub.agent_name:
                used.add(sub.agent_name)
    return {k: all_agents[k] for k in sorted(used) if k in all_agents}


@dataclass
class NodeResult:
    """Ergonomic handle returned by `r.agent`, `r.harbor_task`, `r.swarm`, and `r.dag`."""

    record: NodeRecord
    outputs_dir: Path

    @property
    def name(self) -> str:
        return self.record.name

    @property
    def ok(self) -> bool:
        return self.record.status == "succeeded"

    @property
    def cost_usd(self) -> float:
        return self.record.cost_usd

    @property
    def rewards(self) -> dict[str, float] | None:
        return self.record.rewards

    @property
    def trajectories(self) -> list[Path]:
        return [Path(p) for p in self.record.trajectory_paths]

    @property
    def transcript(self) -> Path | None:
        return Path(self.record.transcript_path) if self.record.transcript_path else None

    def output(self, name: str) -> Path:
        if name in self.record.outputs:
            return Path(self.record.outputs[name])
        candidate = self.outputs_dir / name
        if candidate.exists():
            return candidate
        matches = sorted(self.outputs_dir.rglob(name))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            rels = [str(m.relative_to(self.outputs_dir)) for m in matches]
            raise FileNotFoundError(
                f"Ambiguous output '{name}' in node '{self.name}'; specify relative path from: {rels}"
            )
        raise FileNotFoundError(
            f"Output '{name}' not found in node '{self.name}' "
            f"(available: {sorted(self.record.outputs.keys())})."
        )

    def text(self, name: str) -> str:
        return self.output(name).read_text(encoding="utf-8")

    def json(self, name: str) -> Any:
        return json.loads(self.text(name))


@dataclass
class MapResult:
    """Result of `r.map(...)` or `r.pod_map(...)` across parallel isolated sandboxes."""

    name: str
    results: list[NodeResult]
    outputs_dir: Path
    min_succeeded: int

    @property
    def succeeded(self) -> list[NodeResult]:
        return [res for res in self.results if res.ok]

    @property
    def failed(self) -> list[NodeResult]:
        return [res for res in self.results if not res.ok]

    @property
    def ok(self) -> bool:
        return len(self.succeeded) >= self.min_succeeded

    @property
    def cost_usd(self) -> float:
        return round(sum(res.cost_usd for res in self.results), 8)


@dataclass
class SandboxOutcome:
    """Normalized result returned by a `SandboxBackend` for one Harbor trial execution."""

    status: str  # "succeeded" | "failed"
    outputs: dict[str, Path] = field(default_factory=dict)
    trajectory_paths: list[Path] = field(default_factory=list)
    transcript_path: Path | None = None
    events_path: Path | None = None
    rewards: dict[str, float] | None = None
    model_usage: dict[str, ModelUsageRecord] = field(default_factory=dict)
    cost_usd: float = 0.0
    error: str | None = None


class SandboxBackend(Protocol):
    """Pluggable execution backend (defaults to real Harbor `Trial` with Flotilla DAG runtime)."""

    async def execute_trial(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        trial_name: str,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> SandboxOutcome: ...


class HarborSandboxBackend:
    """Default backend executing real Harbor `0.27.0` `Trial` instances."""

    def __init__(self, settings: FlotillaSettings | None = None) -> None:
        self.settings = settings or FlotillaSettings()

    async def execute_trial(
        self,
        *,
        task_dir: Path,
        trial_dir: Path,
        trial_name: str,
        agent_config: HarborAgentConfig,
        environment_provider: str,
        disable_verifier: bool,
        load_trajectory: str | None = None,
    ) -> SandboxOutcome:
        install_flotilla_runtime(self.settings)
        effective_agent = (
            agent_config.model_copy(update={"load_trajectory": load_trajectory})
            if load_trajectory is not None
            else agent_config
        )
        trial_config = TrialConfig(
            task=HarborTrialTaskConfig(path=task_dir),
            trials_dir=trial_dir.parent,
            trial_name=trial_name,
            agent=effective_agent,
            environment=HarborEnvConfig(type=EnvironmentType(environment_provider)),
            verifier=HarborVerifierConfig(disable=disable_verifier),
        )
        trial = await Trial.create(trial_config)
        result = await trial.run()
        actual_trial_dir = trial.paths.trial_dir

        usage_map: dict[str, ModelUsageRecord] = {}
        total_cost = 0.0
        if result.agent_result is not None:
            if result.agent_result.model_usage:
                for model_name, mu in result.agent_result.model_usage.items():
                    usage_map[model_name] = ModelUsageRecord(
                        n_input_tokens=mu.n_input_tokens,
                        n_cache_tokens=mu.n_cache_tokens,
                        n_output_tokens=mu.n_output_tokens,
                        cost_usd=mu.cost_usd or 0.0,
                    )
                    total_cost += mu.cost_usd or 0.0
            elif result.agent_result.cost_usd is not None:
                model_key = effective_agent.model_name or effective_agent.name or "default"
                usage_map[model_key] = ModelUsageRecord(
                    n_input_tokens=result.agent_result.n_input_tokens or 0,
                    n_cache_tokens=result.agent_result.n_cache_tokens or 0,
                    n_output_tokens=result.agent_result.n_output_tokens or 0,
                    cost_usd=result.agent_result.cost_usd,
                )
                total_cost = result.agent_result.cost_usd

        # Collect outputs across ALL Harbor artifact locations preserving relative paths.
        outputs: dict[str, Path] = {}
        transcript_path: Path | None = None
        artifact_roots: list[tuple[str, Path]] = [
            ("", actual_trial_dir / "step_artifacts"),
            ("", actual_trial_dir / "artifacts"),
        ]
        steps_dir = actual_trial_dir / "steps"
        if steps_dir.is_dir():
            for step_sub in sorted(steps_dir.iterdir()):
                if (step_sub / "artifacts").is_dir():
                    artifact_roots.append((step_sub.name, step_sub / "artifacts"))

        for prefix, root in artifact_roots:
            if not root.is_dir():
                continue
            for p in sorted(root.rglob("*")):
                if not p.is_file():
                    continue
                if p.name == "room-transcript.json":
                    transcript_path = p
                rel = str(p.relative_to(root))
                key = f"{prefix}/{rel}" if prefix else rel
                outputs[key] = p

        trajectories = [
            p for p in sorted(actual_trial_dir.rglob("*trajectory*.json")) if p.is_file()
        ]
        rewards: dict[str, float] | None = None
        if result.verifier_result is not None and result.verifier_result.rewards is not None:
            rewards = {k: float(v) for k, v in result.verifier_result.rewards.items()}

        err: str | None = None
        if result.exception_info is not None:
            err = (
                f"{result.exception_info.exception_type}: {result.exception_info.exception_message}"
            )
        elif result.step_results and any(sr.exception_info for sr in result.step_results):
            failed_steps = [
                f"{sr.step_name}: {sr.exception_info.exception_message}"
                for sr in result.step_results
                if sr.exception_info is not None
            ]
            # Only fail if every step failed or if Harbor didn't satisfy quorum
            if failed_steps and result.exception_info is not None:
                err = "; ".join(failed_steps)

        events_file = actual_trial_dir / "events.jsonl"
        return SandboxOutcome(
            status="failed" if err else "succeeded",
            outputs=outputs,
            trajectory_paths=trajectories,
            transcript_path=transcript_path,
            events_path=events_file if events_file.is_file() else None,
            rewards=rewards,
            model_usage=usage_map,
            cost_usd=round(total_cost, 8),
            error=err,
        )


def _normalize_outputs(outputs: list[str | StepOutput] | None) -> list[StepOutput]:
    if not outputs:
        return []
    return [o if isinstance(o, StepOutput) else StepOutput(path=o, required=True) for o in outputs]


class Run:
    """Active Flotilla execution session recording every node into `run-manifest.json`."""

    def __init__(
        self,
        *,
        name: str,
        run_dir: Path | None = None,
        settings: FlotillaSettings | None = None,
        backend: SandboxBackend | None = None,
        default_env: EnvironmentSpec | None = None,
        environments: dict[str, EnvironmentSpec] | None = None,
        agents: dict[str, AgentSpec] | None = None,
        execution: ExecutionConfig | None = None,
        verify: bool | None = None,
        control_channel: ControlChannel | None = None,
        session_memory: SessionMemory | None = None,
    ) -> None:
        self.name = name
        self.settings = settings or FlotillaSettings()
        self.backend = backend or HarborSandboxBackend(self.settings)
        self.compiler = FlotillaCompiler(self.settings)
        self.default_env = default_env or EnvironmentSpec(
            docker_image=self.settings.default_image,
            provider=self.settings.default_environment,
        )
        self.environments: dict[str, EnvironmentSpec] = dict(environments or {})
        self.agents: dict[str, AgentSpec] = dict(agents or {})
        self.execution = execution or ExecutionConfig(
            max_parallel_steps=self.settings.execution.max_parallel_steps,
            max_parallel_setup=self.settings.execution.max_parallel_setup,
            n_concurrent_trials=self.settings.execution.n_concurrent_trials,
            per_provider_concurrency=self.settings.providers.as_map(),
            setup_stagger_ms=self.settings.execution.setup_stagger_ms,
            step_stagger_ms=self.settings.execution.step_stagger_ms,
            agent_tools_cache_dir=self.settings.execution.agent_tools_cache_dir,
            disable_verifier=self.settings.disable_verifier_by_default,
        )
        self.default_disable_verifier = (
            (not verify) if verify is not None else self.settings.disable_verifier_by_default
        )

        self.run_id = (
            f"{slugify(name)}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        )
        self.run_dir = (
            Path(run_dir) if run_dir is not None else (self.settings.jobs_dir / self.run_id)
        ).resolve()
        self._nodes: list[NodeRecord] = []
        self._node_lock = asyncio.Lock()
        self.control_channel = control_channel
        self.session_memory = session_memory
        self.event_log = EventLog(self.run_dir / "events.jsonl", run_id=self.run_id)
        self.manifest: RunManifest | None = None

    async def __aenter__(self) -> Run:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "inputs").mkdir(exist_ok=True)
        (self.run_dir / "outputs").mkdir(exist_ok=True)
        (self.run_dir / "trials").mkdir(exist_ok=True)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.save_manifest()

    def _trial_name(self, node_slug: str) -> str:
        """Globally unique Harbor trial name so concurrent runs never collide on Docker Compose."""
        return f"{self.run_id}__{node_slug}".lower().replace(".", "-")

    def _default_retry(self) -> StepRetryConfig:
        return StepRetryConfig(
            max_attempts=self.settings.execution.default_retry_attempts,
            backoff_sec=self.settings.execution.default_retry_backoff_sec,
        )

    def _default_board(self) -> BoardConfig:
        return BoardConfig(transport=self.settings.board_transport)

    def save_manifest(self) -> RunManifest:
        merged_usage, total_cost = merge_model_usage(*(n.model_usage for n in self._nodes))
        hard_failed = [n for n in self._nodes if n.status == "failed" and not n.quorum_tolerated]
        succeeded = [n for n in self._nodes if n.status == "succeeded"]
        if not hard_failed:
            status = "succeeded"
        elif succeeded:
            status = "partial"
        else:
            status = "failed"

        manifest = RunManifest(
            run_id=self.run_id,
            name=self.name,
            run_dir=str(self.run_dir),
            verifier_skipped=all(n.verifier_skipped for n in self._nodes)
            if self._nodes
            else self.default_disable_verifier,
            nodes=list(self._nodes),
            model_usage=merged_usage,
            total_cost_usd=total_cost,
            status=status,  # type: ignore[arg-type]
        )
        manifest.save(self.run_dir / "run-manifest.json")
        self.manifest = manifest
        return manifest

    def _resolve_env(
        self,
        env: EnvRef | None = None,
        *,
        agent_spec: AgentSpec | None = None,
        fallback: EnvironmentSpec | None = None,
        image: str | None = None,
        base_dir: Path | None = None,
    ) -> EnvironmentSpec:
        chosen_ref: EnvRef | None = env
        if chosen_ref is None and agent_spec is not None:
            chosen_ref = agent_spec.environment

        if isinstance(chosen_ref, EnvironmentSpec):
            spec = chosen_ref
        elif isinstance(chosen_ref, str):
            if chosen_ref not in self.environments:
                raise KeyError(
                    f"Unknown environment '{chosen_ref}'. "
                    f"Registered environments: {sorted(self.environments)}"
                )
            spec = self.environments[chosen_ref]
        else:
            spec = fallback or self.default_env

        if image is not None:
            spec = spec.model_copy(update={"docker_image": image})
        return spec.resolve_paths(base_dir)

    def _apply_peer_environments(
        self,
        base_env: EnvironmentSpec,
        peers: list[CollabParticipant],
        *,
        base_dir: Path | None = None,
    ) -> EnvironmentSpec:
        services: dict[str, ServiceSpec] = dict(base_env.services)
        any_custom = False
        for p in peers:
            svc = p.service or p.name
            _, _, peer_agent = self._resolve_agent(p.agent)
            peer_env_ref = (
                p.environment
                if p.environment is not None
                else (peer_agent.environment if peer_agent is not None else None)
            )
            if peer_env_ref is not None:
                peer_env = self._resolve_env(peer_env_ref, fallback=base_env, base_dir=base_dir)
                services[svc] = peer_env.to_service_spec()
                any_custom = True
        if not any_custom:
            return base_env
        return base_env.model_copy(update={"services": services})

    def _resolve_agent(
        self, agent: AgentRef | None
    ) -> tuple[HarborAgentConfig, str | None, AgentSpec | None]:
        if isinstance(agent, AgentSpec):
            return agent.to_harbor_agent_config(), None, agent
        if isinstance(agent, str):
            if agent not in self.agents:
                raise KeyError(f"Unknown agent '{agent}'. Registered agents: {sorted(self.agents)}")
            spec = self.agents[agent]
            return spec.to_harbor_agent_config(), agent, spec
        return (
            HarborAgentConfig(
                name=self.settings.default_harness,
                model_name=self.settings.default_model,
            ),
            None,
            None,
        )

    def _snapshot_inputs(
        self,
        node_slug: str,
        inputs: dict[str, Path | str | NodeResult] | None,
        *,
        target_node: str | None = None,
    ) -> tuple[dict[str, str], list[StepFile]]:
        if not inputs:
            return {}, []
        snap_root = self.run_dir / "inputs" / node_slug
        snap_root.mkdir(parents=True, exist_ok=True)
        staged_map: dict[str, str] = {}
        step_files: list[StepFile] = []

        for idx, (mount_as, value) in enumerate(inputs.items()):
            if isinstance(value, NodeResult):
                src = value.outputs_dir
                if target_node:
                    self.event_log.emit(
                        "artifact_handoff",
                        node=target_node,
                        actor=value.name,
                        target=target_node,
                        data={"artifact": "*", "mount_as": mount_as},
                    )
            elif isinstance(value, Path):
                src = value
            else:
                as_path = Path(value)
                if as_path.exists():
                    src = as_path
                else:
                    dst = snap_root / f"{idx:02d}_{Path(mount_as).name or 'input.txt'}"
                    dst.write_text(value, encoding="utf-8")
                    staged_map[mount_as] = str(dst)
                    step_files.append(StepFile(source=str(dst), mount_as=mount_as, read_only=True))
                    continue

            dst = snap_root / f"{idx:02d}_{src.name}"
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            staged_map[mount_as] = str(dst)
            step_files.append(StepFile(source=str(dst), mount_as=mount_as, read_only=True))

        return staged_map, step_files

    def _collect_node_outputs(
        self,
        node_slug: str,
        raw_outputs: dict[str, Path],
    ) -> tuple[Path, dict[str, str]]:
        """Copy collected trial outputs preserving relative structure and non-colliding aliases."""
        out_dir = self.run_dir / "outputs" / node_slug
        out_dir.mkdir(parents=True, exist_ok=True)
        recorded: dict[str, str] = {}
        basename_counts: dict[str, int] = {}

        for key, src in raw_outputs.items():
            if not src.exists():
                continue
            rel = Path(key)
            if rel.is_absolute() or ".." in rel.parts:
                rel = Path(src.name)
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            recorded[str(rel)] = str(dst)
            basename_counts[src.name] = basename_counts.get(src.name, 0) + 1

        # Add convenient basename alias ONLY when unambiguous
        for key, dst_str in list(recorded.items()):
            base = Path(key).name
            if basename_counts.get(base) == 1:
                recorded.setdefault(base, dst_str)

        return out_dir, recorded

    async def _record(self, rec: NodeRecord) -> None:
        async with self._node_lock:
            self._nodes.append(rec)
            self.save_manifest()

    async def _execute_compiled_node(
        self,
        *,
        name: str,
        kind: str,
        cfg: FlotillaTaskConfig,
        env_spec: EnvironmentSpec | None,
        agent_cfg: HarborAgentConfig,
        agent_name: str | None,
        disable_verifier: bool,
        prompt: str | None = None,
        staged_inputs: dict[str, str] | None = None,
        load_trajectory: str | None = None,
    ) -> NodeResult:
        """Shared compile -> execute -> collect -> record path for agent, dag, swarm, and pod nodes."""
        node_slug = slugify(name)
        t_name = self._trial_name(node_slug)
        provider = env_spec.provider if env_spec is not None else self.default_env.provider

        started_at = datetime.now(UTC)
        self.event_log.emit(
            "node_started",
            node=name,
            data={
                "kind": kind,
                "agent": agent_name,
                "harness": agent_cfg.name,
                "model": agent_cfg.model_name,
                "image": env_spec.docker_image if env_spec else cfg.environment.docker_image,
                "dynamic": any(s.board.dynamic for s in cfg.steps if s.mode in ("collab", "swarm")),
            },
        )
        with tempfile.TemporaryDirectory(prefix=f"flotilla_{node_slug}_") as tmp:
            task_dir = self.compiler.compile_task_config(
                cfg,
                Path(tmp) / node_slug,
                env_spec=env_spec,
            )
            tok = set_active_control_channel(self.control_channel)
            mem_tok = set_active_session_memory(self.session_memory)
            try:
                outcome = await self.backend.execute_trial(
                    task_dir=task_dir,
                    trial_dir=self.run_dir / "trials" / t_name,
                    trial_name=t_name,
                    agent_config=agent_cfg,
                    environment_provider=provider,
                    disable_verifier=disable_verifier,
                    load_trajectory=load_trajectory,
                )
            finally:
                reset_active_session_memory(mem_tok)
                reset_active_control_channel(tok)
        finished_at = datetime.now(UTC)
        if outcome.events_path is not None:
            self.event_log.merge_from(outcome.events_path, node=name)
        out_dir, recorded_outputs = self._collect_node_outputs(node_slug, outcome.outputs)

        safe_cfg = sanitize_task_config_secrets(cfg)
        recorded_env = _sanitize_env_spec(
            env_spec
            or EnvironmentSpec(
                docker_image=cfg.environment.docker_image,
                cpus=cfg.environment.cpus,
                memory_mb=cfg.environment.memory_mb,
                storage_mb=cfg.environment.storage_mb,
                gpus=cfg.environment.gpus,
                network_mode=cfg.environment.network_mode,
                allowed_hosts=cfg.environment.allowed_hosts,
                workdir=cfg.environment.workdir or "/workspace",
                env=dict(cfg.environment.env),
                provider=provider,
            )
        )

        rec = NodeRecord(
            name=name,
            kind=kind,  # type: ignore[arg-type]
            status="succeeded" if outcome.status == "succeeded" else "failed",
            started_at=started_at,
            finished_at=finished_at,
            prompt=prompt,
            task_toml=safe_cfg.model_dump_toml(),
            environment=recorded_env,
            agent_name=agent_name,
            harness=agent_cfg.name,
            model=agent_cfg.model_name,
            staged_inputs=dict(staged_inputs or {}),
            outputs=recorded_outputs,
            trajectory_paths=[str(p) for p in outcome.trajectory_paths],
            transcript_path=str(outcome.transcript_path) if outcome.transcript_path else None,
            verifier_skipped=disable_verifier,
            rewards=outcome.rewards,
            model_usage=outcome.model_usage,
            cost_usd=outcome.cost_usd,
            error=outcome.error,
        )
        await self._record(rec)
        self.event_log.emit(
            "node_finished",
            node=name,
            data={
                "kind": kind,
                "status": rec.status,
                "cost_usd": rec.cost_usd,
                "outputs": sorted(recorded_outputs.keys()),
                "rewards": rec.rewards,
                "error": rec.error,
            },
        )
        return NodeResult(record=rec, outputs_dir=out_dir)

    async def harbor_task(
        self,
        task_dir: Path | str,
        *,
        name: str | None = None,
        agent: AgentRef | None = None,
        environment_provider: str | None = None,
        verify: bool | None = None,
        load_trajectory: Path | str | None = None,
    ) -> NodeResult:
        """Run ANY standard Harbor task directory (single-step, multi-step, or Flotilla task.toml)."""
        tdir = Path(task_dir).resolve()
        if tdir.is_file() and tdir.name == "task.toml":
            tdir = tdir.parent
        node_name = name or tdir.name
        node_slug = slugify(node_name)
        t_name = self._trial_name(node_slug)
        agent_cfg, agent_name, agent_spec = self._resolve_agent(agent)
        disable_verifier = self.default_disable_verifier if verify is None else (not verify)
        provider = environment_provider or (self._resolve_env(agent_spec=agent_spec).provider)

        # Snapshot task dir at run time so `promote` freezes what ACTUALLY ran.
        snap_dir = self.run_dir / "snapshots" / node_slug
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        shutil.copytree(tdir, snap_dir)

        started_at = datetime.now(UTC)
        self.event_log.emit(
            "node_started",
            node=node_name,
            data={
                "kind": "harbor_task",
                "agent": agent_name,
                "harness": agent_cfg.name,
                "model": agent_cfg.model_name,
                "provider": provider,
            },
        )
        tok = set_active_control_channel(self.control_channel)
        mem_tok = set_active_session_memory(self.session_memory)
        try:
            outcome = await self.backend.execute_trial(
                task_dir=snap_dir,
                trial_dir=self.run_dir / "trials" / t_name,
                trial_name=t_name,
                agent_config=agent_cfg,
                environment_provider=provider,
                disable_verifier=disable_verifier,
                load_trajectory=str(load_trajectory) if load_trajectory else None,
            )
        finally:
            reset_active_session_memory(mem_tok)
            reset_active_control_channel(tok)
        finished_at = datetime.now(UTC)
        if outcome.events_path is not None:
            self.event_log.merge_from(outcome.events_path, node=node_name)
        out_dir, recorded_outputs = self._collect_node_outputs(node_slug, outcome.outputs)

        task_toml_path = snap_dir / "task.toml"
        rec = NodeRecord(
            name=node_name,
            kind="harbor_task",
            status="succeeded" if outcome.status == "succeeded" else "failed",
            started_at=started_at,
            finished_at=finished_at,
            source_task_dir=str(tdir),
            snapshot_task_dir=str(snap_dir),
            task_toml=(
                task_toml_path.read_text(encoding="utf-8") if task_toml_path.is_file() else None
            ),
            environment=EnvironmentSpec(provider=provider),
            agent_name=agent_name,
            harness=agent_cfg.name,
            model=agent_cfg.model_name,
            outputs=recorded_outputs,
            trajectory_paths=[str(p) for p in outcome.trajectory_paths],
            transcript_path=str(outcome.transcript_path) if outcome.transcript_path else None,
            verifier_skipped=disable_verifier,
            rewards=outcome.rewards,
            model_usage=outcome.model_usage,
            cost_usd=outcome.cost_usd,
            error=outcome.error,
        )
        await self._record(rec)
        self.event_log.emit(
            "node_finished",
            node=node_name,
            data={
                "kind": "harbor_task",
                "status": rec.status,
                "cost_usd": rec.cost_usd,
                "outputs": sorted(recorded_outputs.keys()),
                "rewards": rec.rewards,
                "error": rec.error,
            },
        )
        return NodeResult(record=rec, outputs_dir=out_dir)

    async def dag(
        self,
        task_config: FlotillaTaskConfig | Path | str,
        *,
        name: str | None = None,
        agent: AgentRef | None = None,
        env: EnvRef | None = None,
        verify: bool | None = None,
    ) -> NodeResult:
        """Run a Flotilla `task.toml` DAG directly, preserving its own `[environment]` unless `env` is set."""
        if isinstance(task_config, (Path, str)):
            path = Path(task_config).resolve()
            if path.is_dir():
                return await self.harbor_task(path, name=name, agent=agent, verify=verify)
            cfg = FlotillaTaskConfig.from_toml_file(path)
            node_name = name or str(cfg.metadata.get("name", path.stem))
        else:
            cfg = task_config
            node_name = name or str(cfg.metadata.get("name", "dag"))

        eff_env = self._resolve_env(env) if env is not None else None
        agent_cfg, agent_name, _ = self._resolve_agent(agent)
        disable_verifier = self.default_disable_verifier if verify is None else (not verify)

        return await self._execute_compiled_node(
            name=node_name,
            kind="dag",
            cfg=cfg,
            env_spec=eff_env,
            agent_cfg=agent_cfg,
            agent_name=agent_name,
            disable_verifier=disable_verifier,
        )

    async def agent(
        self,
        name: str,
        *,
        prompt: str | None = None,
        steps: list[JobStep] | None = None,
        agent: AgentRef | None = None,
        env: EnvRef | None = None,
        inputs: dict[str, Path | str | NodeResult] | None = None,
        outputs: list[str | StepOutput] | None = None,
        retry: StepRetryConfig | None = None,
        verify: bool | None = None,
        load_trajectory: Path | str | None = None,
        timeout_sec: float | None = None,
    ) -> NodeResult:
        """Run one agent (or sequential shell/agent steps) in an isolated Harbor sandbox."""
        if prompt is None and not steps:
            raise ValueError(f"agent('{name}') requires either 'prompt' or 'steps'.")

        node_slug = slugify(name)
        agent_cfg, agent_name, agent_spec = self._resolve_agent(agent)
        eff_env = self._resolve_env(env, agent_spec=agent_spec)
        staged_map, step_files = self._snapshot_inputs(node_slug, inputs, target_node=name)
        out_specs = _normalize_outputs(outputs)
        step_retry = retry or self._default_retry()
        disable_verifier = self.default_disable_verifier if verify is None else (not verify)

        local_agents: dict[str, AgentSpec] = dict(self.agents)
        effective_agent_key: str | None = agent_name
        if agent_spec is not None and effective_agent_key is None:
            effective_agent_key = "_agent"
            local_agents[effective_agent_key] = agent_spec

        dag_steps: list[FlotillaStepConfig] = []
        if steps:
            prev_step_name: str | None = None
            last_agent_step: str | None = None
            for idx, js in enumerate(steps):
                sname = js.name or f"step_{idx}"
                is_first = idx == 0
                is_last = idx == len(steps) - 1
                if js.run is not None:
                    dag_steps.append(
                        FlotillaStepConfig(
                            name=sname,
                            mode="command",
                            service="main",
                            depends_on=[prev_step_name] if prev_step_name else [],
                            command=js.run,
                            cwd=js.cwd,
                            timeout_sec=js.timeout_sec or timeout_sec,
                            files=step_files if is_first else [],
                            outputs=out_specs if is_last else [],
                            retry=step_retry,
                        )
                    )
                else:
                    step_agent_name: str | None = effective_agent_key
                    step_agent_spec: AgentSpec | None = None
                    if isinstance(js.agent, str):
                        step_agent_name = js.agent
                    elif isinstance(js.agent, AgentSpec):
                        step_agent_name = None
                        step_agent_spec = js.agent

                    dag_steps.append(
                        FlotillaStepConfig(
                            name=sname,
                            mode="agent",
                            service="main",
                            agent_name=step_agent_name,
                            agent_spec=step_agent_spec,
                            depends_on=[prev_step_name] if prev_step_name else [],
                            resume_from=last_agent_step if js.resume else None,
                            prompt=js.prompt,
                            timeout_sec=js.timeout_sec or timeout_sec,
                            files=step_files if is_first else [],
                            outputs=out_specs if is_last else [],
                            retry=step_retry,
                        )
                    )
                    last_agent_step = sname
                prev_step_name = sname
        else:
            dag_steps.append(
                FlotillaStepConfig(
                    name=node_slug,
                    mode="agent",
                    service="main",
                    agent_name=effective_agent_key,
                    prompt=prompt,
                    files=step_files,
                    outputs=out_specs,
                    retry=step_retry,
                    timeout_sec=timeout_sec,
                )
            )

        cfg = FlotillaTaskConfig(
            metadata={"flotilla_node": name, "kind": "agent", "flotilla_engine": True},
            environment=TaskEnvironmentSection(
                docker_image=eff_env.docker_image,
                cpus=eff_env.cpus,
                memory_mb=eff_env.memory_mb,
                storage_mb=eff_env.storage_mb,
                workdir=eff_env.workdir,
                env=dict(eff_env.env),
            ),
            execution=self.execution,
            steps=dag_steps,
        )
        cfg = cfg.model_copy(update={"agents": _referenced_agents(cfg, local_agents)})

        return await self._execute_compiled_node(
            name=name,
            kind="agent",
            cfg=cfg,
            env_spec=eff_env,
            agent_cfg=agent_cfg,
            agent_name=agent_name,
            disable_verifier=disable_verifier,
            prompt=prompt,
            staged_inputs=staged_map,
            load_trajectory=str(load_trajectory) if load_trajectory else None,
        )

    async def swarm(
        self,
        name: str,
        *,
        peers: list[CollabParticipant],
        prompt: str | None = None,
        board: BoardConfig | None = None,
        dynamic: bool | None = None,
        allow_spawn: Literal["leader", "any", "none"] | None = None,
        allow_remove: Literal["leader", "any", "none"] | None = None,
        max_peers: int | None = None,
        blind_wave: bool = False,
        debate_prompt: str | None = None,
        env: EnvRef | None = None,
        inputs: dict[str, Path | str | NodeResult] | None = None,
        outputs: list[str | StepOutput] | None = None,
        retry: StepRetryConfig | None = None,
        timeout_sec: float | None = None,
        base_dir: Path | None = None,
    ) -> NodeResult:
        """Run N isolated peer containers talking freely over a scoped `CollabBridge` room."""
        node_slug = slugify(name)
        base_env = self._resolve_env(env, base_dir=base_dir)
        eff_env = self._apply_peer_environments(base_env, peers, base_dir=base_dir)
        staged_map, step_files = self._snapshot_inputs(node_slug, inputs, target_node=name)
        out_specs = _normalize_outputs(outputs)
        base_board = board or self._default_board()
        board_updates: dict[str, Any] = {"room_id": base_board.room_id or node_slug}
        if dynamic is not None:
            board_updates["dynamic"] = dynamic
        if allow_spawn is not None:
            board_updates["allow_spawn"] = allow_spawn
        if allow_remove is not None:
            board_updates["allow_remove"] = allow_remove
        if max_peers is not None:
            board_updates["max_peers"] = max_peers
        eff_board = base_board.model_copy(update=board_updates)
        step_retry = retry or self._default_retry()

        steps: list[FlotillaStepConfig] = []
        if blind_wave:
            blind_names: list[str] = []
            debate_inputs: list[StepInput] = []
            debate_peers: list[CollabParticipant] = []
            for p in peers:
                svc = p.service or p.name
                b_name = f"blind_{p.name}"
                out_file = f"/outputs/{b_name}.json"
                steps.append(
                    FlotillaStepConfig(
                        name=b_name,
                        mode="agent",
                        service=svc,
                        agent_name=p.agent if isinstance(p.agent, str) else None,
                        agent_spec=p.agent if isinstance(p.agent, AgentSpec) else None,
                        agent_override=p.agent_override,
                        prompt=(
                            f"{prompt or ''}\n\n{p.prompt or ''}\n"
                            f"Work independently first and write your findings to `{out_file}`."
                        ).strip(),
                        files=step_files,
                        outputs=[StepOutput(path=out_file, name=f"{b_name}.json", required=True)],
                        retry=step_retry,
                        timeout_sec=timeout_sec,
                    )
                )
                blind_names.append(b_name)
                debate_inputs.append(
                    StepInput(
                        from_step=b_name,
                        path=f"{b_name}.json",
                        mount_as=f"/inputs/{b_name}.json",
                        read_only=True,
                    )
                )
                debate_peers.append(
                    p.model_copy(
                        update={
                            "service": svc,
                            "resume_from": b_name,
                            "prompt": debate_prompt
                            or "Compare read-only peer outputs under `/inputs/`, debate via `collab`, and produce the final output.",
                        }
                    )
                )

            steps.append(
                FlotillaStepConfig(
                    name=node_slug,
                    mode="collab",
                    depends_on=blind_names,
                    inputs=debate_inputs,
                    participants=debate_peers,
                    board=eff_board,
                    outputs=out_specs,
                    retry=step_retry,
                    timeout_sec=timeout_sec,
                )
            )
        else:
            normalized_peers = [
                p.model_copy(
                    update={
                        "service": p.service or p.name,
                        "prompt": (
                            f"{prompt}\n\n{p.prompt}"
                            if (prompt and p.prompt)
                            else (p.prompt or prompt)
                        ),
                    }
                )
                for p in peers
            ]
            steps.append(
                FlotillaStepConfig(
                    name=node_slug,
                    mode="swarm",
                    prompt=prompt or f"Swarm room `{name}`.",
                    files=step_files,
                    participants=normalized_peers,
                    board=eff_board,
                    outputs=out_specs,
                    retry=step_retry,
                    timeout_sec=timeout_sec,
                )
            )

        cfg = FlotillaTaskConfig(
            metadata={"flotilla_node": name, "kind": "swarm", "flotilla_engine": True},
            environment=TaskEnvironmentSection(
                docker_image=eff_env.docker_image,
                cpus=eff_env.cpus,
                memory_mb=eff_env.memory_mb,
                storage_mb=eff_env.storage_mb,
                workdir=eff_env.workdir,
                env=dict(eff_env.env),
            ),
            execution=self.execution,
            steps=steps,
        )
        cfg = cfg.model_copy(update={"agents": _referenced_agents(cfg, self.agents)})

        default_agent_ref = peers[0].agent if peers else None
        agent_cfg, agent_name, _ = self._resolve_agent(default_agent_ref)

        return await self._execute_compiled_node(
            name=name,
            kind="swarm",
            cfg=cfg,
            env_spec=eff_env,
            agent_cfg=agent_cfg,
            agent_name=agent_name,
            disable_verifier=True,
            prompt=prompt,
            staged_inputs=staged_map,
        )

    async def map(
        self,
        name: str,
        items: list[dict[str, Any] | str],
        *,
        prompt: str | Callable[[Any], str] | None = None,
        steps: list[JobStep] | None = None,
        agent: AgentRef | None = None,
        env: EnvRef | None = None,
        inputs: dict[str, Path | str | NodeResult] | None = None,
        outputs: list[str | StepOutput] | None = None,
        concurrency: int | None = None,
        min_succeeded: int | None = None,
        retry: StepRetryConfig | None = None,
        timeout_sec: float | None = None,
    ) -> MapResult:
        """Fan-out N physically isolated Harbor sandboxes in parallel with concurrency & quorum."""
        conc = concurrency or self.execution.n_concurrent_trials
        sem = asyncio.Semaphore(conc)
        map_out_dir = self.run_dir / "outputs" / slugify(name)
        map_out_dir.mkdir(parents=True, exist_ok=True)

        async def _run_one(idx: int, item: dict[str, Any] | str) -> NodeResult:
            if isinstance(item, str):
                item_id = f"{idx:03d}"
                item_dict: dict[str, Any] = {"id": item_id, "item": item}
                item_prompt = prompt(item) if callable(prompt) else (prompt or item)
                item_agent: AgentRef | None = agent
                item_inputs = dict(inputs or {})
            else:
                item_id = str(item.get("id", f"{idx:03d}"))
                item_dict = item
                if callable(prompt):
                    item_prompt = prompt(item)
                elif prompt is not None:
                    item_prompt = render_matrix_template(prompt, item)
                elif steps:
                    item_prompt = None
                else:
                    item_prompt = str(item.get("prompt", f"Process item {item_id}"))
                item_agent = item.get("agent", agent)
                item_inputs = {**(inputs or {}), **item.get("inputs", {})}

            rendered_steps: list[JobStep] | None = None
            if steps:
                rendered_steps = [
                    s.model_copy(
                        update={
                            "run": render_matrix_template(s.run, item_dict) if s.run else None,
                            "prompt": (
                                render_matrix_template(s.prompt, item_dict) if s.prompt else None
                            ),
                        }
                    )
                    for s in steps
                ]

            node_name = f"{name}__{item_id}"
            async with sem:
                res = await self.agent(
                    node_name,
                    prompt=item_prompt,
                    steps=rendered_steps,
                    agent=item_agent,
                    env=env,
                    inputs=item_inputs,
                    outputs=outputs,
                    retry=retry,
                    timeout_sec=timeout_sec,
                )
            if res.ok:
                dst = map_out_dir / slugify(item_id)
                shutil.copytree(res.outputs_dir, dst, dirs_exist_ok=True)
            return res

        results = list(await asyncio.gather(*(_run_one(i, it) for i, it in enumerate(items))))
        map_res = MapResult(
            name=name,
            results=results,
            outputs_dir=map_out_dir,
            min_succeeded=min_succeeded if min_succeeded is not None else len(items),
        )
        # If the map met its quorum, mark failed children as quorum-tolerated so manifest stays green.
        if map_res.ok:
            for failed_child in map_res.failed:
                failed_child.record.quorum_tolerated = True
        return map_res

    async def pod_map(
        self,
        name: str,
        items: list[dict[str, Any]],
        *,
        peers: list[CollabParticipant],
        prompt: str,
        shards_per_pod: int = 1,
        blind_wave: bool = True,
        debate_prompt: str | None = None,
        board: BoardConfig | None = None,
        env: EnvRef | None = None,
        inputs: dict[str, Path | str | NodeResult] | None = None,
        concurrency: int | None = None,
        min_succeeded: int | None = None,
        retry: StepRetryConfig | None = None,
        base_dir: Path | None = None,
    ) -> MapResult:
        """Fan-out M warm multi-container pods batching `shards_per_pod` items each w/ `resume_from`."""
        eff_env = self._apply_peer_environments(
            self._resolve_env(env, base_dir=base_dir), peers, base_dir=base_dir
        )
        conc = concurrency or self.execution.n_concurrent_trials
        sem = asyncio.Semaphore(conc)
        map_out_dir = self.run_dir / "outputs" / slugify(name)
        map_out_dir.mkdir(parents=True, exist_ok=True)
        step_retry = retry or self._default_retry()
        base_board = board or self._default_board().model_copy(update={"stop_when": "leader_done"})

        batches = [items[i : i + shards_per_pod] for i in range(0, len(items), shards_per_pod)]

        async def _run_pod(pod_idx: int, batch: list[dict[str, Any]]) -> NodeResult:
            pod_name = f"{name}__pod-{pod_idx:03d}"
            pod_slug = slugify(pod_name)
            staged_map, step_files = self._snapshot_inputs(pod_slug, inputs)

            steps: list[FlotillaStepConfig] = []
            prev_for_svc: dict[str, str | None] = {(p.service or p.name): None for p in peers}

            for s_idx, item in enumerate(batch):
                item_id = slugify(str(item.get("id", f"item-{s_idx}")))
                prefix = f"s{s_idx}_{item_id}"
                rendered_prompt = render_matrix_template(prompt, item)

                blind_steps: list[tuple[str, str]] = []
                if blind_wave:
                    for p in peers:
                        svc = p.service or p.name
                        b_name = f"{prefix}__blind_{p.name}"
                        out_path = f"/outputs/{b_name}.json"
                        prev = prev_for_svc[svc]
                        steps.append(
                            FlotillaStepConfig(
                                name=b_name,
                                mode="agent",
                                service=svc,
                                agent_name=p.agent if isinstance(p.agent, str) else None,
                                agent_spec=p.agent if isinstance(p.agent, AgentSpec) else None,
                                depends_on=[prev] if prev else [],
                                resume_from=prev,
                                prompt=f"{rendered_prompt}\n\nWork independently and write `{out_path}`.",
                                files=step_files if s_idx == 0 else [],
                                outputs=[
                                    StepOutput(path=out_path, name=f"{b_name}.json", required=True)
                                ],
                                retry=step_retry,
                            )
                        )
                        blind_steps.append((b_name, svc))

                debate_name = f"{prefix}__collab"
                debate_inputs: list[StepInput] = []
                debate_peers: list[CollabParticipant] = []
                deps: list[str] = []
                for idx, p in enumerate(peers):
                    svc = p.service or p.name
                    if blind_steps:
                        b_name = blind_steps[idx][0]
                        deps.append(b_name)
                        resume_src: str | None = b_name
                        debate_inputs.append(
                            StepInput(
                                from_step=b_name,
                                path=f"{b_name}.json",
                                mount_as=f"/inputs/{prefix}/{p.name}.json",
                                read_only=True,
                            )
                        )
                    else:
                        resume_src = prev_for_svc[svc]
                        if resume_src:
                            deps.append(resume_src)
                    debate_peers.append(
                        p.model_copy(
                            update={
                                "service": svc,
                                "resume_from": resume_src,
                                "prompt": debate_prompt
                                or f"Reconcile shard `{item_id}` via `collab` and write `/outputs/{item_id}.json`.",
                            }
                        )
                    )

                steps.append(
                    FlotillaStepConfig(
                        name=debate_name,
                        mode="collab",
                        depends_on=list(dict.fromkeys(deps)),
                        inputs=debate_inputs,
                        files=[] if (blind_wave or s_idx > 0) else step_files,
                        participants=debate_peers,
                        board=base_board.model_copy(update={"room_id": f"{pod_slug}_{prefix}"}),
                        outputs=[
                            StepOutput(
                                path=f"/outputs/{item_id}.json",
                                name=f"{item_id}.json",
                                required=True,
                            )
                        ],
                        retry=step_retry,
                    )
                )
                for svc in prev_for_svc:
                    prev_for_svc[svc] = debate_name

            cfg = FlotillaTaskConfig(
                metadata={
                    "flotilla_node": pod_name,
                    "kind": "pod",
                    "pod_index": pod_idx,
                    "flotilla_engine": True,
                },
                environment=TaskEnvironmentSection(
                    docker_image=eff_env.docker_image,
                    cpus=eff_env.cpus,
                    memory_mb=eff_env.memory_mb,
                    storage_mb=eff_env.storage_mb,
                    workdir=eff_env.workdir,
                    env=dict(eff_env.env),
                ),
                execution=self.execution,
                steps=steps,
            )
            cfg = cfg.model_copy(update={"agents": _referenced_agents(cfg, self.agents)})

            default_agent_ref = peers[0].agent if peers else None
            agent_cfg, agent_name, _ = self._resolve_agent(default_agent_ref)

            async with sem:
                res = await self._execute_compiled_node(
                    name=pod_name,
                    kind="pod",
                    cfg=cfg,
                    env_spec=eff_env,
                    agent_cfg=agent_cfg,
                    agent_name=agent_name,
                    disable_verifier=True,
                    prompt=prompt,
                    staged_inputs=staged_map,
                )

            if res.ok:
                shutil.copytree(
                    res.outputs_dir, map_out_dir / f"pod-{pod_idx:03d}", dirs_exist_ok=True
                )
            return res

        results = list(await asyncio.gather(*(_run_pod(i, b) for i, b in enumerate(batches))))
        map_res = MapResult(
            name=name,
            results=results,
            outputs_dir=map_out_dir,
            min_succeeded=min_succeeded if min_succeeded is not None else len(batches),
        )
        if map_res.ok:
            for failed_child in map_res.failed:
                failed_child.record.quorum_tolerated = True
        return map_res

    async def _run_host_command(
        self,
        *,
        name: str,
        command: str,
        env_spec: EnvironmentSpec,
        upstream_dirs: dict[str, Path],
        timeout_sec: float,
    ) -> NodeResult:
        out_dir = self.run_dir / "outputs" / slugify(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        env_vars = dict(os.environ)
        env_vars["FLOTILLA_RUN_DIR"] = str(self.run_dir)
        env_vars["FLOTILLA_OUTPUT_DIR"] = str(out_dir)
        for up_id, up_dir in upstream_dirs.items():
            key = "".join(c if c.isalnum() else "_" for c in up_id).upper()
            env_vars[f"FLOTILLA_INPUT_{key}"] = str(up_dir)

        started_at = datetime.now(UTC)
        self.event_log.emit(
            "node_started",
            node=name,
            data={"kind": "host_command"},
        )
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.run_dir),
            env=env_vars,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            timed_out = False
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            stdout_b, stderr_b = b"", b""
            timed_out = True

        finished_at = datetime.now(UTC)
        ok = (not timed_out) and proc.returncode == 0
        collected = {p.name: str(p) for p in sorted(out_dir.rglob("*")) if p.is_file()}
        err: str | None = None
        if timed_out:
            err = f"Host command '{name}' timed out after {timeout_sec}s."
        elif not ok:
            err = (
                f"Exit code {proc.returncode}: "
                f"{(stderr_b or stdout_b).decode(errors='replace').strip()}"
            )

        rec = NodeRecord(
            name=name,
            kind="agent",
            status="succeeded" if ok else "failed",
            started_at=started_at,
            finished_at=finished_at,
            environment=_sanitize_env_spec(env_spec),
            outputs=collected,
            verifier_skipped=True,
            error=err,
            metadata={"mode": "host_command"},
        )
        await self._record(rec)
        self.event_log.emit(
            "node_finished",
            node=name,
            data={
                "kind": "host_command",
                "status": rec.status,
                "cost_usd": rec.cost_usd,
                "outputs": sorted(collected.keys()),
                "error": rec.error,
            },
        )
        return NodeResult(record=rec, outputs_dir=out_dir)

    async def workflow(
        self, wf: Workflow, *, base_dir: Path | None = None
    ) -> dict[str, NodeResult | MapResult]:
        """Execute a GitHub-Actions-style `Workflow` using an event-driven streaming DAG scheduler."""
        plan = wf.validate_workflow()
        self.agents.update(wf.agents)
        for env_name, env_spec in wf.environments.items():
            self.environments[env_name] = env_spec.resolve_paths(base_dir)
        wf_default_env = wf.environment.resolve_paths(base_dir)
        prev_default_env = self.default_env
        self.default_env = wf_default_env
        (self.run_dir / "workflow.yml").write_text(wf.model_dump_yaml(), encoding="utf-8")

        job_results: dict[str, NodeResult | MapResult] = {}
        succeeded: set[str] = set()
        tolerated_failed: set[str] = set()
        failed: set[str] = set()
        terminal: set[str] = set()
        pending: set[str] = set(plan.order)
        running: dict[str, asyncio.Task[NodeResult | MapResult]] = {}
        job_sem = asyncio.Semaphore(wf.execution.n_concurrent_trials)

        def _can_reach_join(jid: str) -> bool:
            job = wf.jobs[jid]
            if not job.needs:
                return True
            hard_failed = failed - tolerated_failed
            if job.join.mode == "all":
                return not any(d in hard_failed for d in job.needs)
            min_req = job.join.min_succeeded or len(job.needs)
            return sum(1 for d in job.needs if d not in hard_failed) >= min_req

        def _is_ready(jid: str) -> bool:
            job = wf.jobs[jid]
            if not job.needs:
                return True
            if not all(d in terminal for d in job.needs):
                return False
            effective_ok = succeeded | tolerated_failed
            if job.join.mode == "all":
                return all(d in effective_ok for d in job.needs)
            min_req = job.join.min_succeeded or len(job.needs)
            return sum(1 for d in job.needs if d in effective_ok) >= min_req

        def _resolve_job_inputs(jid: str, job: JobSpec) -> dict[str, Path | str | NodeResult]:
            resolved: dict[str, Path | str | NodeResult] = {}
            for mount_as, ref in job.inputs.items():
                if ref.startswith("file:"):
                    p = Path(ref.removeprefix("file:"))
                    if not p.is_absolute() and base_dir is not None:
                        p = (base_dir / p).resolve()
                    resolved[mount_as] = p
                    continue
                src_job, artifact = parse_input_ref(ref)
                up = job_results.get(src_job)
                tolerate_missing = (
                    (job.join.mode == "quorum" and job.join.allow_failed_inputs)
                    or (src_job in tolerated_failed)
                    or (src_job in wf.jobs and wf.jobs[src_job].on_error == "continue")
                )
                if up is None or not up.ok:
                    if tolerate_missing:
                        continue
                    raise FileNotFoundError(
                        f"Upstream job '{src_job}' failed or produced no outputs."
                    )
                if artifact == "*":
                    target_path: Path = up.outputs_dir
                elif isinstance(up, NodeResult):
                    try:
                        target_path = up.output(artifact)
                    except FileNotFoundError:
                        if tolerate_missing:
                            continue
                        raise
                else:
                    cand = up.outputs_dir / artifact
                    if not cand.exists():
                        matches = sorted(up.outputs_dir.rglob(artifact))
                        cand = matches[0] if matches else cand
                    if not cand.exists() and tolerate_missing:
                        continue
                    target_path = cand
                self.event_log.emit(
                    "artifact_handoff",
                    node=jid,
                    actor=src_job,
                    target=jid,
                    data={"artifact": artifact, "mount_as": mount_as},
                )
                resolved[mount_as] = target_path
            return resolved

        async def _execute_job_inner(jid: str, job: JobSpec) -> NodeResult | MapResult:
            _, _, job_agent_spec = self._resolve_agent(job.agent)
            eff_env = self._resolve_env(
                job.environment,
                agent_spec=job_agent_spec,
                fallback=wf_default_env,
                image=job.image,
                base_dir=base_dir,
            )
            job_inputs = _resolve_job_inputs(jid, job)
            job_outputs = job.normalized_outputs()
            combos = expand_matrix(job.matrix)

            # 1. Existing Harbor task (`uses:`), optionally across a matrix
            if job.uses is not None:
                if job.matrix:
                    conc = job.max_parallel or wf.execution.n_concurrent_trials
                    sem = asyncio.Semaphore(conc)
                    map_out = self.run_dir / "outputs" / slugify(jid)
                    map_out.mkdir(parents=True, exist_ok=True)

                    async def _run_uses_item(combo: dict[str, Any]) -> NodeResult:
                        cid = "-".join(str(v) for v in combo.values())
                        tpath = Path(render_matrix_template(str(job.uses), combo))
                        if not tpath.is_absolute() and base_dir is not None:
                            tpath = (base_dir / tpath).resolve()
                        async with sem:
                            res = await self.harbor_task(
                                tpath,
                                name=f"{jid}__{cid}",
                                agent=combo.get("agent", job.agent),
                                environment_provider=eff_env.provider,
                                verify=job.verify,
                            )
                        if res.ok:
                            shutil.copytree(
                                res.outputs_dir, map_out / slugify(cid), dirs_exist_ok=True
                            )
                        return res

                    items_res = list(await asyncio.gather(*(_run_uses_item(c) for c in combos)))
                    mres = MapResult(
                        name=jid,
                        results=items_res,
                        outputs_dir=map_out,
                        min_succeeded=job.min_succeeded
                        if job.min_succeeded is not None
                        else len(combos),
                    )
                    if mres.ok:
                        for child in mres.failed:
                            child.record.quorum_tolerated = True
                    return mres

                tpath = job.uses
                if not tpath.is_absolute() and base_dir is not None:
                    tpath = (base_dir / tpath).resolve()
                return await self.harbor_task(
                    tpath,
                    name=jid,
                    agent=job.agent,
                    environment_provider=eff_env.provider,
                    verify=job.verify,
                )

            # 2. Deterministic host command (`run:`), optionally across a matrix
            if job.run is not None:
                up_dirs = {k: v.outputs_dir for k, v in job_results.items()}
                if job.matrix:
                    conc = job.max_parallel or wf.execution.n_concurrent_trials
                    sem = asyncio.Semaphore(conc)
                    map_out = self.run_dir / "outputs" / slugify(jid)
                    map_out.mkdir(parents=True, exist_ok=True)

                    async def _run_cmd_item(combo: dict[str, Any]) -> NodeResult:
                        cid = "-".join(str(v) for v in combo.values())
                        rendered = render_matrix_template(job.run or "", combo)
                        async with sem:
                            res = await self._run_host_command(
                                name=f"{jid}__{cid}",
                                command=rendered,
                                env_spec=eff_env,
                                upstream_dirs=up_dirs,
                                timeout_sec=job.timeout_sec or 300.0,
                            )
                        if res.ok:
                            shutil.copytree(
                                res.outputs_dir, map_out / slugify(cid), dirs_exist_ok=True
                            )
                        return res

                    items_res = list(await asyncio.gather(*(_run_cmd_item(c) for c in combos)))
                    mres = MapResult(
                        name=jid,
                        results=items_res,
                        outputs_dir=map_out,
                        min_succeeded=job.min_succeeded
                        if job.min_succeeded is not None
                        else len(combos),
                    )
                    if mres.ok:
                        for child in mres.failed:
                            child.record.quorum_tolerated = True
                    return mres

                return await self._run_host_command(
                    name=jid,
                    command=job.run,
                    env_spec=eff_env,
                    upstream_dirs=up_dirs,
                    timeout_sec=job.timeout_sec or 300.0,
                )

            # 3. Swarm job (single room or matrix of warm pods)
            if job.swarm is not None:
                swarm_board = job.swarm.effective_board()
                if job.matrix:
                    items = [{**c, "id": "-".join(str(v) for v in c.values())} for c in combos]
                    return await self.pod_map(
                        jid,
                        items,
                        peers=job.swarm.peers,
                        prompt=job.swarm.prompt or f"Process matrix item for `{jid}`.",
                        shards_per_pod=job.shards_per_pod,
                        blind_wave=job.swarm.blind_wave,
                        debate_prompt=job.swarm.debate_prompt,
                        board=swarm_board,
                        env=eff_env,
                        inputs=job_inputs,
                        concurrency=job.max_parallel,
                        min_succeeded=job.min_succeeded,
                        retry=job.retry,
                        base_dir=base_dir,
                    )
                return await self.swarm(
                    jid,
                    peers=job.swarm.peers,
                    prompt=job.swarm.prompt,
                    board=swarm_board,
                    blind_wave=job.swarm.blind_wave,
                    debate_prompt=job.swarm.debate_prompt,
                    env=eff_env,
                    inputs=job_inputs,
                    outputs=job_outputs,
                    retry=job.retry,
                    timeout_sec=job.timeout_sec,
                    base_dir=base_dir,
                )

            # 4. Matrix fan-out over agent prompts OR sequential `steps`
            if job.matrix:
                prompt_tmpl = job.prompt
                if prompt_tmpl is None and job.prompt_file is not None:
                    pf = job.prompt_file
                    if not pf.is_absolute() and base_dir is not None:
                        pf = (base_dir / pf).resolve()
                    prompt_tmpl = pf.read_text(encoding="utf-8")
                items = [
                    {
                        **c,
                        "id": "-".join(str(v) for v in c.values()),
                        "agent": c.get("agent", job.agent),
                    }
                    for c in combos
                ]
                return await self.map(
                    jid,
                    items,
                    prompt=prompt_tmpl,
                    steps=job.steps or None,
                    agent=job.agent,
                    env=eff_env if (job.environment is not None or job.image is not None) else None,
                    inputs=job_inputs,
                    outputs=job_outputs,
                    concurrency=job.max_parallel,
                    min_succeeded=job.min_succeeded,
                    retry=job.retry,
                    timeout_sec=job.timeout_sec,
                )

            # 5. Single sandbox job (prompt or sequential `steps`)
            prompt_text = job.prompt
            if prompt_text is None and job.prompt_file is not None:
                pf = job.prompt_file
                if not pf.is_absolute() and base_dir is not None:
                    pf = (base_dir / pf).resolve()
                prompt_text = pf.read_text(encoding="utf-8")
            return await self.agent(
                jid,
                prompt=prompt_text,
                steps=job.steps or None,
                agent=job.agent,
                env=eff_env,
                inputs=job_inputs,
                outputs=job_outputs,
                retry=job.retry,
                verify=job.verify,
                timeout_sec=job.timeout_sec,
            )

        def _mark_tolerated(res: NodeResult | MapResult) -> None:
            if isinstance(res, NodeResult):
                res.record.quorum_tolerated = True
            else:
                for child in res.failed:
                    child.record.quorum_tolerated = True

        async def _execute_job_safe(jid: str, job: JobSpec) -> NodeResult | MapResult:
            started_at = datetime.now(UTC)
            async with job_sem:
                try:
                    res = await _execute_job_inner(jid, job)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    now = datetime.now(UTC)
                    rec = NodeRecord(
                        name=jid,
                        kind="agent",
                        status="failed",
                        started_at=started_at,
                        finished_at=now,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    await self._record(rec)
                    res = NodeResult(
                        record=rec, outputs_dir=self.run_dir / "outputs" / slugify(jid)
                    )

                if not res.ok and job.on_error == "fallback" and job.fallback_agent is not None:
                    _mark_tolerated(res)
                    self.save_manifest()
                    fb_job = job.model_copy(
                        update={"agent": job.fallback_agent, "on_error": "fail"}
                    )
                    try:
                        res = await _execute_job_inner(jid, fb_job)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        now = datetime.now(UTC)
                        rec = NodeRecord(
                            name=jid,
                            kind="agent",
                            status="failed",
                            started_at=started_at,
                            finished_at=now,
                            error=f"Fallback failed ({type(exc).__name__}): {exc}",
                        )
                        await self._record(rec)
                        res = NodeResult(
                            record=rec, outputs_dir=self.run_dir / "outputs" / slugify(jid)
                        )

                if not res.ok and job.on_error == "continue":
                    _mark_tolerated(res)
                    self.save_manifest()
                return res

        try:
            while pending or running:
                # 1. Propagate unrunnable jobs and record them as skipped for `flotilla inspect`
                changed = True
                while changed:
                    changed = False
                    for jid in list(pending):
                        if not _can_reach_join(jid):
                            pending.remove(jid)
                            failed.add(jid)
                            terminal.add(jid)
                            now = datetime.now(UTC)
                            await self._record(
                                NodeRecord(
                                    name=jid,
                                    kind="agent",
                                    status="skipped",
                                    started_at=now,
                                    finished_at=now,
                                    error="Skipped because upstream dependencies did not satisfy join policy.",
                                )
                            )
                            changed = True

                # 2. Launch every ready job immediately (streaming — no wave-barrier stall!)
                for jid in plan.order:
                    if jid in pending and _is_ready(jid):
                        pending.remove(jid)
                        running[jid] = asyncio.create_task(_execute_job_safe(jid, wf.jobs[jid]))

                if not running:
                    break

                done_tasks, _ = await asyncio.wait(
                    running.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for jid, task in list(running.items()):
                    if task not in done_tasks:
                        continue
                    del running[jid]
                    terminal.add(jid)
                    res = task.result()
                    job_results[jid] = res
                    if res.ok:
                        succeeded.add(jid)
                        if wf.jobs[jid].join.mode == "quorum":
                            for dep in wf.jobs[jid].needs:
                                if dep in failed and dep in job_results:
                                    _mark_tolerated(job_results[dep])
                                    tolerated_failed.add(dep)
                            self.save_manifest()
                    else:
                        failed.add(jid)
                        if wf.jobs[jid].on_error == "continue":
                            tolerated_failed.add(jid)
        finally:
            self.default_env = prev_default_env

        return job_results


class Flotilla:
    """Entry point for running Harbor tasks, agent DAGs, pure swarms, and workflows."""

    @staticmethod
    def run(
        name: str,
        *,
        run_dir: Path | None = None,
        settings: FlotillaSettings | None = None,
        backend: SandboxBackend | None = None,
        env: EnvironmentSpec | None = None,
        environments: dict[str, EnvironmentSpec] | None = None,
        agents: dict[str, AgentSpec] | None = None,
        execution: ExecutionConfig | None = None,
        verify: bool | None = None,
        control_channel: ControlChannel | None = None,
        session_memory: SessionMemory | None = None,
    ) -> Run:
        return Run(
            name=name,
            run_dir=run_dir,
            settings=settings,
            backend=backend,
            default_env=env,
            environments=environments,
            agents=agents,
            execution=execution,
            verify=verify,
            control_channel=control_channel,
            session_memory=session_memory,
        )
