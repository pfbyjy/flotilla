"""Inner-plane DAG & Pure Swarm runtime for Harbor sandboxes (`harbor>=0.27.0`).

Executes any validated `FlotillaTaskConfig` inside a Harbor `BaseEnvironment`, providing:
- Selective per-service harness setup bounded by `max_parallel_setup` + stagger
- Strict host-staged read-only `inputs`, per-step `files`, and private `outputs` (+ JSON Schema)
- Per-step / per-participant heterogeneous agents with explicit `ServiceEnvironment` env forwarding
- Post-run `/logs/agent` sync + `populate_context_post_run` + ATIF `load_model_usage_from_trajectory`
- Real `agent.resume()` dispatch when `resume_from` is set on a resume-capable harness
- Collab/Swarm stop enforcement: cancels still-running peers once `board.stop_when` triggers
- Step-level retries (`StepRetryConfig`), quorum joins (`StepJoinConfig`), and quorum-aware cancellation
- Safe Harbor `0.27.0` `MultiStepTrial` integration using `self.paths.trial_dir` and real verification
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shlex
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import jsonschema
from harbor.agents.base import BaseAgent
from harbor.agents.factory import AgentFactory
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import VerifierEnvironmentMode
from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from harbor.models.trial.paths import EnvironmentPaths
from harbor.models.trial.result import ExceptionInfo, StepResult, TimingInfo
from harbor.trial.trial import load_model_usage_from_trajectory, resolve_task_verifier_mode

from flotilla.agents.shell_agent import (
    AgentRuntimeContext,
    reset_active_agent_context,
    set_active_agent_context,
)
from flotilla.bridges.collab import CollabBridge, ControlRequest
from flotilla.control import (
    ControlChannel,
    SessionMemory,
    get_active_control_channel,
    get_active_session_memory,
)
from flotilla.events import EventLog
from flotilla.models.agents import AgentOverride, AgentRef, AgentSpec, infer_provider
from flotilla.models.dag import (
    CollabParticipant,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    PoolConfig,
    StepDagPlan,
    StepOutput,
    StepRetryConfig,
)
from flotilla.models.run import ModelUsageRecord
from flotilla.runtime.modal_sandbox import (
    ElasticModalPeerEnv,
    can_spawn_elastic_modal,
    create_elastic_modal_peer_env,
)
from flotilla.runtime.service_env import ServiceEnvironment
from flotilla.runtime.usage import aggregate_step_usage
from flotilla.services.forum import ForumStore
from flotilla.settings import FlotillaSettings

logger = logging.getLogger(__name__)

AgentBuilder = Callable[[HarborAgentConfig, Path], BaseAgent]


def _agent_extra_env(agent: BaseAgent) -> dict[str, str]:
    return dict(getattr(agent, "extra_env", None) or {})


def _default_agent_builder(config: HarborAgentConfig, logs_dir: Path) -> BaseAgent:
    logs_dir.mkdir(parents=True, exist_ok=True)
    return AgentFactory.create_agent_from_config(config, logs_dir=logs_dir)


class OutputValidationError(RuntimeError):
    """Raised when a required step output is missing or fails JSON Schema validation."""


class CommandStepError(RuntimeError):
    """Raised when a `mode='command'` step exits with a non-zero return code."""


@dataclass
class DagRunResult:
    """Structured result of running an inner `FlotillaTaskConfig` DAG or pure swarm."""

    step_results: list[StepResult] = field(default_factory=list)
    aggregated_context: AgentContext = field(default_factory=AgentContext)
    model_usage: dict[str, ModelUsageRecord] = field(default_factory=dict)
    collected_outputs: dict[str, dict[str, Path]] = field(default_factory=dict)
    transcripts: dict[str, Path] = field(default_factory=dict)
    failed_steps: dict[str, str] = field(default_factory=dict)
    skipped_steps: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed_steps


class PoolManager:
    """Async lease manager for named service pools with sticky `resume_from` affinity."""

    def __init__(self, pools: dict[str, PoolConfig]) -> None:
        self._pools = pools
        self._available: dict[str, list[str]] = {
            name: list(cfg.services) for name, cfg in pools.items()
        }
        self._cond: dict[str, asyncio.Condition] = {name: asyncio.Condition() for name in pools}
        self._step_service: dict[str, str] = {}

    def record_step_service(self, step_name: str, service: str) -> None:
        self._step_service[step_name] = service

    @contextlib.asynccontextmanager
    async def lease(
        self,
        pool_name: str,
        *,
        prefer_from_step: str | None = None,
        timeout_sec: float | None = None,
    ):
        cond = self._cond[pool_name]
        preferred = self._step_service.get(prefer_from_step) if prefer_from_step else None
        loop = asyncio.get_running_loop()
        deadline = (loop.time() + timeout_sec) if timeout_sec is not None else None

        async with cond:
            while True:
                avail = self._available[pool_name]
                if preferred and preferred in avail:
                    avail.remove(preferred)
                    chosen = preferred
                    break
                if not preferred and avail:
                    chosen = avail.pop(0)
                    break
                if deadline is not None:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting to lease a service from pool '{pool_name}'."
                        )
                    await asyncio.wait_for(cond.wait(), timeout=remaining)
                else:
                    await cond.wait()
        try:
            yield chosen
        finally:
            async with cond:
                self._available[pool_name].append(chosen)
                cond.notify_all()


class FlotillaDagRunner:
    """Executes a validated `FlotillaTaskConfig` inside a Harbor `BaseEnvironment`."""

    def __init__(
        self,
        *,
        config: FlotillaTaskConfig,
        task_dir: Path,
        base_env: BaseEnvironment,
        run_dir: Path,
        default_agent_config: HarborAgentConfig | None = None,
        settings: FlotillaSettings | None = None,
        agent_builder: AgentBuilder = _default_agent_builder,
        control_channel: ControlChannel | None = None,
        session_memory: SessionMemory | None = None,
    ) -> None:
        self.config = config
        self.plan: StepDagPlan = config.plan()
        self.task_dir = Path(task_dir)
        self.base_env = base_env
        self.run_dir = Path(run_dir)
        self.settings = settings or FlotillaSettings()
        self.default_agent_config = default_agent_config or HarborAgentConfig(
            name=self.settings.default_harness,
            model_name=self.settings.default_model,
        )
        self._agent_builder = agent_builder
        self._control_channel = control_channel or get_active_control_channel()
        self._session_memory = session_memory or get_active_session_memory()

        self._service_envs: dict[str, ServiceEnvironment] = {
            svc: ServiceEnvironment(base_env, svc) for svc in self.plan.all_services
        }
        self._pools = PoolManager(config.pools)
        self._installed_agents: set[tuple[str, str]] = set()
        self._setup_lock = asyncio.Lock()
        self._setup_pair_locks: dict[tuple[str, str], asyncio.Lock] = {}

        self._artifacts_root = self.run_dir / "step_artifacts"
        self._logs_root = self.run_dir / "step_logs"
        self._event_log = EventLog(self.run_dir / "events.jsonl")
        self._collected_outputs: dict[str, dict[str, Path]] = {}
        self._transcripts: dict[str, Path] = {}
        self._step_results: dict[str, StepResult] = {}
        self._step_models: dict[str, str] = {}
        self._resume_parents: dict[str, str] = {}
        self._cumulative_resume_steps: set[str] = set()
        self._succeeded: set[str] = set()
        self._failed: dict[str, str] = {}
        self._skipped: list[str] = []

        max_steps = (
            config.execution.max_parallel_steps or self.settings.execution.max_parallel_steps
        )
        self._step_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_steps) if max_steps else None
        )
        provider_caps = {
            **self.settings.providers.as_map(),
            **config.execution.per_provider_concurrency,
        }
        self._provider_sems: dict[str, asyncio.Semaphore] = {
            provider: asyncio.Semaphore(cap) for provider, cap in provider_caps.items()
        }

    def _service_env(self, service: str | None) -> ServiceEnvironment:
        name = service or "main"
        if name not in self._service_envs:
            self._service_envs[name] = ServiceEnvironment(self.base_env, name)
        return self._service_envs[name]

    def resolve_agent_config(
        self,
        *,
        agent_ref: AgentRef | None,
        override: AgentOverride | None = None,
        resume: bool = False,
    ) -> tuple[HarborAgentConfig, AgentSpec | None]:
        spec: AgentSpec | None = None
        if isinstance(agent_ref, AgentSpec):
            spec = agent_ref
        elif isinstance(agent_ref, str):
            spec = self.config.agents.get(agent_ref)

        if spec is not None:
            cfg = spec.to_harbor_agent_config(
                override=override,
                fallback=self.default_agent_config,
            )
        else:
            base_spec = AgentSpec.from_harbor_agent_config(self.default_agent_config)
            cfg = base_spec.to_harbor_agent_config(
                override=override,
                fallback=self.default_agent_config,
            )
        if resume:
            cfg = cfg.model_copy(update={"resume_trajectory": True})
        return cfg, spec

    def _resolve_prompt(
        self,
        *,
        step: FlotillaStepConfig,
        participant: CollabParticipant | None = None,
    ) -> str:
        if participant is not None:
            if participant.prompt is not None:
                return participant.prompt
            if participant.prompt_file is not None:
                p = self.task_dir / "steps" / step.name / participant.prompt_file
                if not p.is_file():
                    p = self.task_dir / participant.prompt_file
                return p.read_text(encoding="utf-8")
            default_p = self.task_dir / "steps" / step.name / f"{participant.name}.md"
            if default_p.is_file():
                return default_p.read_text(encoding="utf-8")

        if step.prompt is not None:
            return step.prompt
        if step.prompt_file is not None:
            p = self.task_dir / step.prompt_file
            return p.read_text(encoding="utf-8")
        step_instr = self.task_dir / "steps" / step.name / "instruction.md"
        if step_instr.is_file():
            return step_instr.read_text(encoding="utf-8")
        root_instr = self.task_dir / "instruction.md"
        if root_instr.is_file():
            return root_instr.read_text(encoding="utf-8")
        raise FileNotFoundError(
            f"No instruction prompt found for step '{step.name}' "
            f"(checked inline prompt, prompt_file, steps/{step.name}/instruction.md)."
        )

    async def _prepare_sidecar(self, svc_env: ServiceEnvironment) -> None:
        """Give a sidecar what Harbor prepares on `main`: a known user and `/logs/agent`."""
        if self.config.agent.user is None:
            await svc_env.resolve_service_user()
        logs_dir = shlex.quote(str(EnvironmentPaths.agent_dir))
        res = await svc_env.exec(f"mkdir -p {logs_dir} && chmod 777 {logs_dir}", user="root")
        if res.return_code != 0:
            raise RuntimeError(
                f"Could not create {EnvironmentPaths.agent_dir} on service '{svc_env.service}': "
                f"{(res.stderr or res.stdout or '').strip()}"
            )

    async def _ensure_harness_installed(
        self,
        *,
        service: str,
        agent_ref: AgentRef | None,
        override: AgentOverride | None = None,
    ) -> None:
        """Install the requested agent harness on `service` once (safe for dynamic runtime spawn)."""
        agent_cfg, _ = self.resolve_agent_config(agent_ref=agent_ref, override=override)
        agent_id = agent_cfg.import_path or agent_cfg.name or "default"
        pair_key = (service, agent_id)
        async with self._setup_lock:
            if pair_key in self._installed_agents:
                return
            pair_lock = self._setup_pair_locks.setdefault(pair_key, asyncio.Lock())

        async with pair_lock:
            async with self._setup_lock:
                if pair_key in self._installed_agents:
                    return
            svc_env = self._service_env(service)
            if not svc_env.is_main:
                await self._prepare_sidecar(svc_env)
            cache_dir = self.config.execution.agent_tools_cache_dir
            if cache_dir:
                exists, _ = await svc_env.path_exists(f"{cache_dir.rstrip('/')}/{agent_id}")
                if exists:
                    async with self._setup_lock:
                        self._installed_agents.add(pair_key)
                    return
            logs_dir = self._logs_root / "_setup" / service / agent_id.replace(":", "_")
            agent = self._agent_builder(agent_cfg, logs_dir)
            with (
                svc_env.with_default_user(self.config.agent.user),
                svc_env.scoped_exec_env({**agent_cfg.env, **_agent_extra_env(agent)}),
                svc_env.agent_shell(),
            ):
                await agent.setup(svc_env)  # type: ignore[arg-type]
            async with self._setup_lock:
                self._installed_agents.add(pair_key)

    async def prepare(self) -> None:
        """Selectively install only the agent harnesses needed by each service container."""
        setup_sem = asyncio.Semaphore(self.config.execution.max_parallel_setup)
        stagger_sec = self.config.execution.setup_stagger_ms / 1000.0

        pairs: list[tuple[str, AgentRef | None]] = []
        seen_keys: set[tuple[str, str]] = set()
        for service, agent_keys in self.plan.service_agents.items():
            for key in sorted(agent_keys):
                if key == "__default__":
                    ref: AgentRef | None = None
                elif key.startswith("__inline__:"):
                    harness = key.removeprefix("__inline__:")
                    ref = (
                        AgentSpec(import_path=harness)
                        if ":" in harness
                        else AgentSpec(harness=harness)
                    )
                else:
                    ref = key
                agent_cfg, _ = self.resolve_agent_config(agent_ref=ref)
                agent_id = agent_cfg.import_path or agent_cfg.name or "default"
                pair_key = (service, agent_id)
                if pair_key not in seen_keys:
                    seen_keys.add(pair_key)
                    pairs.append((service, ref))

        sidecars = sorted({svc for svc, _ in pairs if not self._service_env(svc).is_main})
        await asyncio.gather(*(self._service_env(svc).wait_ready() for svc in sidecars))

        async def _install_one(idx: int, service: str, ref: AgentRef | None) -> None:
            if stagger_sec > 0 and idx > 0:
                await asyncio.sleep(stagger_sec * idx)
            async with setup_sem:
                await self._ensure_harness_installed(service=service, agent_ref=ref)

        await asyncio.gather(*(_install_one(i, svc, ref) for i, (svc, ref) in enumerate(pairs)))

    async def _stage_inputs_and_files(
        self,
        step: FlotillaStepConfig,
        target_envs: list[ServiceEnvironment],
    ) -> None:
        for inp in step.inputs:
            producer_outputs = self._collected_outputs.get(inp.from_step, {})
            host_path = producer_outputs.get(inp.path)
            if host_path is None:
                host_path = producer_outputs.get(Path(inp.path).name)
            if host_path is None or not host_path.exists():
                if not inp.required or (
                    step.join.mode == "quorum"
                    and step.join.allow_failed_inputs
                    and inp.from_step in self._failed
                ):
                    continue
                raise FileNotFoundError(
                    f"Step '{step.name}' expected input '{inp.path}' from ancestor "
                    f"'{inp.from_step}', but it was not produced."
                )
            for env in target_envs:
                if host_path.is_dir():
                    await env.upload_dir(host_path, inp.mount_as)
                else:
                    await env.upload_file(host_path, inp.mount_as)
                if inp.read_only:
                    await env.set_read_only(inp.mount_as)
            self._event_log.emit(
                "artifact_handoff",
                node=step.name,
                actor=inp.from_step,
                target=step.name,
                data={"artifact": inp.path, "mount_as": inp.mount_as},
            )

        for sf in step.files:
            for env in target_envs:
                if sf.content is not None:
                    await env.upload_bytes(sf.content.encode("utf-8"), sf.mount_as)
                elif sf.source is not None:
                    src = Path(sf.source)
                    if not src.is_absolute():
                        src = self.task_dir / src
                    if not src.exists():
                        raise FileNotFoundError(
                            f"Step '{step.name}' StepFile source '{src}' does not exist."
                        )
                    if src.is_dir():
                        await env.upload_dir(src, sf.mount_as)
                    else:
                        await env.upload_file(src, sf.mount_as)
                if sf.read_only:
                    await env.set_read_only(sf.mount_as)

    async def _collect_outputs(
        self,
        step: FlotillaStepConfig,
        source_envs: list[ServiceEnvironment],
    ) -> dict[str, Path]:
        out_dir = self._artifacts_root / step.name
        out_dir.mkdir(parents=True, exist_ok=True)
        collected: dict[str, Path] = {}

        for out in step.outputs:
            found_env: ServiceEnvironment | None = None
            is_dir = False
            for env in source_envs:
                exists, env_is_dir = await env.path_exists(out.path)
                if exists:
                    found_env = env
                    is_dir = env_is_dir
                    break

            if found_env is None:
                if out.required:
                    raise OutputValidationError(
                        f"Step '{step.name}' did not produce required output '{out.path}'."
                    )
                continue

            host_dest = out_dir / out.logical_name
            if is_dir:
                await found_env.download_dir(out.path, host_dest)
            else:
                await found_env.download_file(out.path, host_dest)
                if out.json_schema is not None:
                    self._validate_output_json_schema(step.name, out, host_dest)

            collected[out.logical_name] = host_dest
            collected[out.path] = host_dest

        self._collected_outputs[step.name] = collected
        return collected

    @staticmethod
    def _validate_output_json_schema(
        step_name: str,
        output: StepOutput,
        host_path: Path,
    ) -> None:
        try:
            payload = json.loads(host_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise OutputValidationError(
                f"Step '{step_name}' output '{output.path}' is not valid JSON: {exc}"
            ) from exc
        try:
            jsonschema.validate(instance=payload, schema=output.json_schema)  # type: ignore[arg-type]
        except jsonschema.ValidationError as exc:
            raise OutputValidationError(
                f"Step '{step_name}' output '{output.path}' failed JSON Schema check: {exc.message}"
            ) from exc

    def _should_retry(self, retry: StepRetryConfig, attempt: int, exc: BaseException) -> bool:
        if attempt >= retry.max_attempts:
            return False
        if not retry.retry_on:
            return True
        exc_names = {cls.__name__ for cls in type(exc).__mro__}
        return bool(exc_names.intersection(retry.retry_on))

    @staticmethod
    def _compute_backoff(retry: StepRetryConfig, attempt: int, exc: BaseException) -> float:
        retry_after = getattr(exc, "retry_after_seconds", None)
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            return min(float(retry_after), retry.max_backoff_sec)
        delay = retry.backoff_sec * (retry.backoff_multiplier ** (attempt - 1))
        return min(delay, retry.max_backoff_sec)

    @contextlib.asynccontextmanager
    async def _acquire_provider_slot(self, provider: str):
        sem = self._provider_sems.get(provider)
        if sem is None:
            yield
            return
        async with sem:
            yield

    async def _sync_step_agent_logs_and_context(
        self,
        *,
        agent: BaseAgent,
        svc_env: ServiceEnvironment,
        logs_dir: Path,
        ctx: AgentContext,
    ) -> None:
        """Download `/logs/agent` from the step container and populate `AgentContext` + ATIF usage."""
        remote_agent_logs = str(EnvironmentPaths.agent_dir)
        try:
            exists, is_dir = await svc_env.path_exists(remote_agent_logs)
            if exists and is_dir:
                await svc_env.download_dir(remote_agent_logs, logs_dir)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Skipping log download from %s:%s (%s)", svc_env.service, remote_agent_logs, exc
            )

        if ctx.is_empty() and hasattr(agent, "populate_context_post_run"):
            try:
                agent.populate_context_post_run(ctx)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "populate_context_post_run failed for %s: %s", type(agent).__name__, exc
                )

        if ctx.model_usage is None:
            traj_path = logs_dir / "trajectory.json"
            if traj_path.is_file():
                try:
                    ctx.model_usage = load_model_usage_from_trajectory(traj_path)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("load_model_usage_from_trajectory failed: %s", exc)

    async def _run_agent_once(
        self,
        *,
        step_name: str,
        instruction: str,
        svc_env: ServiceEnvironment,
        agent_ref: AgentRef | None,
        override: AgentOverride | None,
        resume_from: str | None,
        extra_env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        ctx: AgentContext | None = None,
        rt_ctx: AgentRuntimeContext | None = None,
    ) -> tuple[AgentContext, str]:
        agent_cfg, spec = self.resolve_agent_config(
            agent_ref=agent_ref,
            override=override,
            resume=resume_from is not None,
        )
        provider = (
            spec.provider
            if spec is not None
            else infer_provider(agent_cfg.model_name, agent_cfg.name)
        )
        logs_dir = self._logs_root / step_name
        logs_dir.mkdir(parents=True, exist_ok=True)
        agent = self._agent_builder(agent_cfg, logs_dir)
        ctx = ctx if ctx is not None else AgentContext()

        merged_env = {**agent_cfg.env, **_agent_extra_env(agent), **(extra_env or {})}
        model_label = agent_cfg.model_name or agent_cfg.name or "default"

        use_resume = bool(
            resume_from is not None
            and getattr(agent, "SUPPORTS_RESUME", False)
            and hasattr(agent, "resume")
        )

        effective_rt = rt_ctx or AgentRuntimeContext(
            event_log=self._event_log,
            node_name=step_name,
        )
        rt_token = set_active_agent_context(effective_rt)
        try:
            async with self._acquire_provider_slot(provider):
                with (
                    svc_env.with_default_user(self.config.agent.user),
                    svc_env.scoped_exec_env(merged_env),
                    svc_env.agent_shell(),
                ):
                    coro = (
                        agent.resume(instruction, svc_env, ctx)  # type: ignore[arg-type]
                        if use_resume
                        else agent.run(instruction, svc_env, ctx)  # type: ignore[arg-type]
                    )
                    if timeout_sec is not None:
                        await asyncio.wait_for(coro, timeout=timeout_sec)
                    else:
                        await coro
        finally:
            reset_active_agent_context(rt_token)

        await self._sync_step_agent_logs_and_context(
            agent=agent,
            svc_env=svc_env,
            logs_dir=logs_dir,
            ctx=ctx,
        )
        if use_resume and resume_from is not None:
            self._cumulative_resume_steps.add(step_name)
        return ctx, model_label

    async def _execute_agent_step(self, step: FlotillaStepConfig) -> AgentContext:
        async def _run_on_service(service_name: str) -> AgentContext:
            svc_env = self._service_env(service_name)
            if step.pool is not None and step.resume_from is None:
                await svc_env.clean_paths(self.config.pools[step.pool].reset_paths)
            await self._stage_inputs_and_files(step, [svc_env])
            instruction = self._resolve_prompt(step=step)
            ctx, model_label = await self._run_agent_once(
                step_name=step.name,
                instruction=instruction,
                svc_env=svc_env,
                agent_ref=step.effective_agent_ref,
                override=step.agent_override,
                resume_from=step.resume_from,
                timeout_sec=step.retry.attempt_timeout_sec or step.timeout_sec,
            )
            await self._collect_outputs(step, [svc_env])
            self._pools.record_step_service(step.name, service_name)
            self._step_models[step.name] = model_label
            if step.resume_from:
                self._resume_parents[step.name] = step.resume_from
            return ctx

        if step.pool is not None:
            async with self._pools.lease(step.pool, prefer_from_step=step.resume_from) as svc:
                return await _run_on_service(svc)
        return await _run_on_service(step.service or "main")

    async def _execute_command_step(self, step: FlotillaStepConfig) -> AgentContext:
        assert step.command is not None

        async def _run_on_service(service_name: str) -> AgentContext:
            svc_env = self._service_env(service_name)
            await self._stage_inputs_and_files(step, [svc_env])
            res = await svc_env.exec(
                step.command,  # type: ignore[arg-type]
                cwd=step.cwd,
                timeout_sec=int(step.timeout_sec) if step.timeout_sec else None,
            )
            if res.return_code != 0:
                raise CommandStepError(
                    f"Command step '{step.name}' failed with exit code {res.return_code}: "
                    f"{(res.stderr or res.stdout or '').strip()}"
                )
            await self._collect_outputs(step, [svc_env])
            self._pools.record_step_service(step.name, service_name)
            return AgentContext(
                metadata={
                    "mode": "command",
                    "return_code": res.return_code,
                    "stdout": (res.stdout or "")[:4000],
                }
            )

        if step.pool is not None:
            async with self._pools.lease(step.pool) as svc:
                return await _run_on_service(svc)
        return await _run_on_service(step.service or "main")

    async def _execute_collab_or_swarm_step(self, step: FlotillaStepConfig) -> AgentContext:
        """Execute a `mode='collab'` or `mode='swarm'` step with optional dynamic spawn/remove."""
        async with contextlib.AsyncExitStack() as stack:
            all_participants: dict[str, CollabParticipant] = {p.name: p for p in step.participants}
            participant_envs: dict[str, ServiceEnvironment] = {}
            initial_services: set[str] = set()
            for p in step.participants:
                if p.pool is not None:
                    svc = await stack.enter_async_context(
                        self._pools.lease(p.pool, prefer_from_step=p.resume_from)
                    )
                    svc_env = self._service_env(svc)
                    if p.resume_from is None:
                        await svc_env.clean_paths(self.config.pools[p.pool].reset_paths)
                else:
                    svc_env = self._service_env(p.service or p.name)
                participant_envs[p.name] = svc_env
                initial_services.add(svc_env.service)

            unique_envs = list({env.service: env for env in participant_envs.values()}.values())
            await self._stage_inputs_and_files(step, unique_envs)

            standby_queue: list[str] = [
                svc for svc in step.board.standby_services if svc not in initial_services
            ]
            peer_stacks: dict[str, contextlib.AsyncExitStack] = {}
            peer_services: dict[str, str] = {
                name: env.service for name, env in participant_envs.items()
            }
            elastic_envs: dict[str, ElasticModalPeerEnv] = {}
            pending_spawns: set[str] = set()
            elastic_counter = 0
            spawned_peers: list[str] = []

            async def _cleanup_remaining_elastic() -> None:
                if elastic_envs:
                    envs_to_close = list(elastic_envs.values())
                    elastic_envs.clear()
                    await asyncio.gather(
                        *(el.terminate() for el in envs_to_close),
                        return_exceptions=True,
                    )

            stack.push_async_callback(_cleanup_remaining_elastic)

            participant_contexts: dict[str, AgentContext] = {}
            participant_models: dict[str, str] = {}
            participant_errors: dict[str, Exception] = {}
            p_tasks: dict[str, asyncio.Task[None]] = {}
            roster_changed = asyncio.Event()
            membership_lock = asyncio.Lock()

            async def _harvest_and_release_elastic(peer_name: str) -> None:
                el = elastic_envs.pop(peer_name, None)
                if el is None:
                    return
                with contextlib.suppress(Exception):
                    exists, is_dir = await el.path_exists("/outputs")
                    if exists and is_dir:
                        dest = self._artifacts_root / step.name / "peers" / peer_name
                        await el.download_dir("/outputs", dest)
                await el.terminate()

            mem = self._session_memory
            forum_root = (
                mem.forum_dir
                if (mem is not None and mem.forum_dir is not None)
                else (self._artifacts_root / step.name / "system" / "forum")
            )
            forum_store = ForumStore(
                forum_root,
                event_log=self._event_log,
                node_name=step.name,
                room_id=step.board.room_id or step.name,
            )
            if mem is not None and mem.forum_dir is not None:
                forum_store.mark_prior_agents_paused()
            peer_lineage: dict[str, tuple[str | None, int]] = {
                p.name: (None, 0) for p in step.participants
            }

            async def _run_participant(p: CollabParticipant) -> None:
                svc_env = participant_envs[p.name]
                base_prompt = self._resolve_prompt(step=step, participant=p)
                live_ctx_block = ""
                if not p.leader:
                    live_lines: list[str] = []
                    active_siblings = [
                        ag
                        for ag in forum_store.list_agents()
                        if ag.username != p.name
                        and ag.status not in ("done", "removed", "failed", "paused")
                    ]
                    if active_siblings:
                        live_lines.append("## Active Swarm Peers Right Now")
                        for ag in active_siblings[:16]:
                            par_txt = f" (under @{ag.spawned_by})" if ag.spawned_by else ""
                            foc_txt = f": {ag.focus[:90]}" if ag.focus else ""
                            live_lines.append(f"- `@{ag.username}`{par_txt}{foc_txt}")
                    open_topics = forum_store.list_topics()
                    if open_topics:
                        live_lines.append("## Active Forum Threads (`forum_topics` / `forum_post`)")
                        for t in open_topics[-6:]:
                            live_lines.append(
                                f"- Topic #{t['id']}: {str(t.get('title') or '')[:90]} "
                                f"({t.get('posts_count', 0)} posts)"
                            )
                    if live_lines:
                        live_ctx_block = "\n\n" + "\n".join(live_lines) + "\n"
                full_prompt = base_prompt + live_ctx_block + bridge.prompt_preamble(p)
                p_ref = p.agent if p.agent is not None else step.effective_agent_ref
                p_override = p.agent_override or step.agent_override
                p_cfg, _ = self.resolve_agent_config(agent_ref=p_ref, override=p_override)
                p_ctx = AgentContext()
                participant_contexts[p.name] = p_ctx
                participant_models[p.name] = p_cfg.model_name or p_cfg.name or "default"
                parent_peer, peer_depth = peer_lineage.get(p.name, (None, 0))
                focus_summary = next(
                    (ln.strip() for ln in (p.prompt or "").splitlines() if ln.strip()),
                    "room leader / open-ended explorer" if p.leader else "specialist explorer",
                )[:180]
                forum_store.register_agent(
                    p.name,
                    model=p_cfg.model_name or p_cfg.name,
                    focus=focus_summary,
                    status="active",
                    spawned_by=parent_peer,
                    depth=peer_depth,
                )
                p_rt = AgentRuntimeContext(
                    event_log=self._event_log,
                    node_name=step.name,
                    room_id=bridge.room_id,
                    peer_name=p.name,
                    is_leader=p.leader,
                    spawned_by=parent_peer,
                    depth=peer_depth,
                    dynamic=step.board.dynamic,
                    can_spawn=(
                        step.board.allow_spawn == "any"
                        or (step.board.allow_spawn == "leader" and p.leader)
                    ),
                    can_remove=(
                        step.board.allow_remove == "any"
                        or (step.board.allow_remove == "leader" and p.leader)
                    ),
                    max_peers=step.board.max_peers,
                    agent_models=dict(bridge._agent_models),
                    forum=forum_store,
                    bridge=bridge,
                )
                try:
                    ctx, model_label = await self._run_agent_once(
                        step_name=f"{step.name}__{p.name}",
                        instruction=full_prompt,
                        svc_env=svc_env,
                        agent_ref=p_ref,
                        override=p_override,
                        resume_from=p.resume_from,
                        extra_env=bridge.env_for_participant(p.name),
                        timeout_sec=step.retry.attempt_timeout_sec or step.timeout_sec,
                        ctx=p_ctx,
                        rt_ctx=p_rt,
                    )
                    participant_contexts[p.name] = ctx
                    participant_models[p.name] = model_label
                    forum_store.register_agent(p.name, status="done")
                    await bridge.notify_peer_exited(p.name)
                except asyncio.CancelledError:
                    forum_store.register_agent(p.name, status="removed")
                    raise
                except Exception as exc:  # noqa: BLE001
                    participant_errors[p.name] = exc
                    forum_store.register_agent(p.name, status="failed")
                    with contextlib.suppress(Exception):
                        await bridge.notify_peer_exited(p.name, error=str(exc))
                finally:
                    if not p.leader and p.name in elastic_envs:
                        await _harvest_and_release_elastic(p.name)

            async def _handle_spawn(req: ControlRequest) -> None:
                nonlocal elastic_counter
                leased_stack: contextlib.AsyncExitStack | None = None
                use_elastic = False
                svc: str = ""
                async with membership_lock:
                    running_names = {
                        p.name
                        for p in bridge.active_participants
                        if p.name not in bridge.done_peers
                    }
                    all_known = {p.name for p in bridge.active_participants} | pending_spawns
                    if not req.peer or req.peer in all_known:
                        raise ValueError(
                            f"Peer '{req.peer}' is empty or already exists in this swarm "
                            "(use a new unique peer name)."
                        )
                    if len(running_names) + len(pending_spawns) >= step.board.max_peers:
                        raise RuntimeError(
                            f"Swarm is at max_peers={step.board.max_peers} active sandboxes; "
                            "wait for peers to finish or remove a peer before spawning another."
                        )
                    if req.agent is not None and req.agent not in self.config.agents:
                        raise ValueError(
                            f"Unknown agent '{req.agent}'. "
                            f"Available agents: {sorted(self.config.agents)}"
                        )

                    has_leader = any(p.leader for p in bridge.active_participants)
                    # Validate peer slug & fields before provisioning any sandbox.
                    candidate_peer = CollabParticipant(
                        name=req.peer,
                        service="__pending__",
                        agent=req.agent,
                        prompt=req.prompt
                        or (
                            f"You were spawned into swarm '{step.name}' by "
                            f"'{req.requested_by}'. Read `collab history` and collaborate."
                        ),
                        leader=False,
                        on_error="degrade_to_leader" if has_leader else "fail_step",
                    )

                    if standby_queue:
                        svc = standby_queue.pop(0)
                    elif step.board.standby_pool is not None:
                        leased_stack = contextlib.AsyncExitStack()
                        svc = await leased_stack.enter_async_context(
                            self._pools.lease(step.board.standby_pool, timeout_sec=10.0)
                        )
                    elif can_spawn_elastic_modal(self.base_env):
                        elastic_counter += 1
                        svc = f"elastic-{elastic_counter}-{candidate_peer.name}"
                        use_elastic = True
                    else:
                        raise RuntimeError(
                            "No standby container available; remove a peer or raise max_peers."
                        )
                    pending_spawns.add(candidate_peer.name)

                # Boot sandbox & stage inputs OUTSIDE `membership_lock` so batch spawns run in parallel!
                created_elastic: ElasticModalPeerEnv | None = None
                try:
                    if use_elastic:
                        created_elastic = await create_elastic_modal_peer_env(
                            self.base_env, service=svc
                        )
                        svc_env: ServiceEnvironment = created_elastic
                        self._service_envs[svc] = svc_env
                    else:
                        svc_env = self._service_env(svc)
                        reset_targets = ["/outputs"]
                        if step.board.transport == "host_relay":
                            reset_targets.append(bridge.container_room_dir)
                        await svc_env.clean_paths(reset_targets)

                    await self._stage_inputs_and_files(step, [svc_env])
                    await self._ensure_harness_installed(
                        service=svc,
                        agent_ref=(
                            req.agent if req.agent is not None else step.effective_agent_ref
                        ),
                        override=step.agent_override,
                    )
                    new_peer = candidate_peer.model_copy(update={"service": svc})
                    async with membership_lock:
                        pending_spawns.discard(candidate_peer.name)
                        parent_depth = peer_lineage.get(req.requested_by, (None, 0))[1]
                        peer_lineage[new_peer.name] = (req.requested_by, parent_depth + 1)
                        all_participants[new_peer.name] = new_peer
                        participant_envs[new_peer.name] = svc_env
                        peer_services[new_peer.name] = svc
                        if created_elastic is not None:
                            elastic_envs[new_peer.name] = created_elastic
                        if leased_stack is not None:
                            peer_stacks[new_peer.name] = leased_stack
                        spawned_peers.append(new_peer.name)

                        await bridge.add_peer(new_peer, svc_env, spawned_by=req.requested_by)
                        p_tasks[new_peer.name] = asyncio.create_task(_run_participant(new_peer))
                        roster_changed.set()
                except Exception:
                    async with membership_lock:
                        pending_spawns.discard(candidate_peer.name)
                    if created_elastic is not None:
                        await created_elastic.terminate()
                    elif leased_stack is not None:
                        await leased_stack.aclose()
                    elif svc and not use_elastic and svc not in standby_queue:
                        standby_queue.insert(0, svc)
                    raise

            async def _handle_remove(req: ControlRequest) -> None:
                async with membership_lock:
                    active_names = {p.name for p in bridge.active_participants}
                    if req.peer not in active_names:
                        raise ValueError(f"Peer '{req.peer}' is not currently active.")
                    if len(active_names) <= 1:
                        raise ValueError("Cannot remove the last active peer in the swarm.")

                    await bridge.remove_peer(
                        req.peer,
                        removed_by=req.requested_by,
                        reason=req.reason,
                    )
                    task = p_tasks.get(req.peer)
                    if task is not None and not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task

                    if req.peer in elastic_envs:
                        await elastic_envs.pop(req.peer).terminate()
                    else:
                        leased = peer_stacks.pop(req.peer, None)
                        if leased is not None:
                            await leased.aclose()
                        else:
                            recycled = peer_services.get(req.peer)
                            if recycled and recycled not in standby_queue:
                                standby_queue.append(recycled)
                    roster_changed.set()

            agent_models: dict[str, str] = {}
            for key in sorted(self.config.agents):
                resolved_cfg, _ = self.resolve_agent_config(agent_ref=key)
                if resolved_cfg.model_name:
                    agent_models[key] = resolved_cfg.model_name
            step_default_cfg, _ = self.resolve_agent_config(
                agent_ref=step.effective_agent_ref,
                override=step.agent_override,
            )

            bridge = CollabBridge(
                room_id=step.board.room_id or step.name,
                board=step.board,
                participants=step.participants,
                service_envs=participant_envs,
                event_log=self._event_log,
                node_name=step.name,
                on_spawn=_handle_spawn,
                on_remove=_handle_remove,
                control_channel=self._control_channel,
                agent_models=agent_models,
                default_model=step_default_cfg.model_name,
                initial_ledger=mem.initial_ledger if mem is not None else None,
                initial_shared_dir=mem.initial_shared_dir if mem is not None else None,
                initial_messages=mem.initial_messages if mem is not None else None,
                spend_cap_usd=mem.spend_cap_usd if mem is not None else None,
                prior_spend_usd=mem.prior_spend_usd if mem is not None else 0.0,
            )
            await bridge.setup()
            await bridge.start_relay()

            for p in step.participants:
                p_tasks[p.name] = asyncio.create_task(_run_participant(p))
            stop_waiter = asyncio.create_task(bridge.wait_until_stopped())

            try:
                while True:
                    roster_changed.clear()
                    pending_peers = [t for t in p_tasks.values() if not t.done()]
                    if not pending_peers:
                        break
                    roster_waiter = asyncio.create_task(roster_changed.wait())
                    done, _ = await asyncio.wait(
                        {stop_waiter, roster_waiter, *pending_peers},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not roster_waiter.done():
                        roster_waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await roster_waiter

                    if stop_waiter in done:
                        still_running = [t for t in p_tasks.values() if not t.done()]
                        if still_running:
                            _, still_pending = await asyncio.wait(still_running, timeout=0.5)
                            for task in still_pending:
                                task.cancel()
                            if still_pending:
                                await asyncio.gather(*still_pending, return_exceptions=True)
                        break

                if not stop_waiter.done():
                    stop_waiter.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stop_waiter
            except asyncio.CancelledError:
                for task in p_tasks.values():
                    task.cancel()
                stop_waiter.cancel()
                await asyncio.gather(*p_tasks.values(), stop_waiter, return_exceptions=True)
                raise
            finally:
                await bridge.stop_relay(reason="participants_finished")
                for leased in list(peer_stacks.values()):
                    await leased.aclose()
                peer_stacks.clear()

            transcript_path = self._artifacts_root / step.name / "room-transcript.json"
            transcript = bridge.export_transcript(transcript_path)
            self._transcripts[step.name] = transcript_path

            if participant_errors:
                fatal: list[tuple[str, Exception]] = []
                for p_name, err in participant_errors.items():
                    if p_name in bridge.removed_peers:
                        continue
                    p = all_participants.get(p_name)
                    if p is not None and p.on_error == "degrade_to_leader" and not p.leader:
                        logger.warning(
                            "Participant '%s' in step '%s' failed (%s); degrading to leader.",
                            p_name,
                            step.name,
                            err,
                        )
                        continue
                    fatal.append((p_name, err))
                if fatal:
                    first_name, first_err = fatal[0]
                    raise RuntimeError(
                        f"Participant '{first_name}' in {step.mode} step '{step.name}' failed: "
                        f"{first_err}"
                    ) from first_err

            try:
                all_used_envs = [
                    env
                    for env in {e.service: e for e in participant_envs.values()}.values()
                    if not getattr(env, "terminated", False)
                ]
                ordered_envs = sorted(
                    all_used_envs,
                    key=lambda e: (
                        0
                        if any(
                            p.leader and participant_envs[p.name].service == e.service
                            for p in all_participants.values()
                        )
                        else 1
                    ),
                )
                try:
                    await self._collect_outputs(step, ordered_envs)
                except OutputValidationError:
                    # Fallback: check outputs harvested from already-terminated elastic peers.
                    peers_dir = self._artifacts_root / step.name / "peers"
                    if peers_dir.is_dir():
                        step_out_dir = self._artifacts_root / step.name
                        collected_fallback = self._collected_outputs.setdefault(step.name, {})
                        for out in step.outputs:
                            if out.logical_name in collected_fallback:
                                continue
                            for cand in sorted(peers_dir.glob(f"*/{out.logical_name}")):
                                if cand.is_file():
                                    dest = step_out_dir / out.logical_name
                                    shutil.copy2(cand, dest)
                                    collected_fallback[out.logical_name] = dest
                                    collected_fallback[out.path] = dest
                                    break
                    missing = [
                        o.path
                        for o in step.outputs
                        if o.required
                        and o.logical_name not in self._collected_outputs.get(step.name, {})
                    ]
                    if missing:
                        raise
            finally:
                if elastic_envs:
                    await asyncio.gather(
                        *(el.terminate() for el in elastic_envs.values()),
                        return_exceptions=True,
                    )
                    elastic_envs.clear()

            sub_results = [
                StepResult(step_name=f"{step.name}__{name}", agent_result=ctx)
                for name, ctx in participant_contexts.items()
            ]
            combined_ctx, _ = aggregate_step_usage(
                sub_results,
                step_models={f"{step.name}__{k}": v for k, v in participant_models.items()},
            )
            combined_ctx.metadata = {
                "mode": step.mode,
                "room_id": transcript.room_id,
                "stop_reason": transcript.stop_reason,
                "message_count": len(transcript.messages),
                "participants": [p.name for p in all_participants.values()],
                "spawned_participants": spawned_peers,
                "removed_participants": dict(bridge.removed_peers),
                "degraded_participants": sorted(participant_errors.keys()),
            }
            return combined_ctx

    async def _execute_loop_step(self, step: FlotillaStepConfig) -> AgentContext:
        iteration_results: list[StepResult] = []
        sub_models: dict[str, str] = {}
        iterations_run = 0
        stop_reason = "max_iterations"

        for iteration in range(1, step.max_iterations + 1):
            iterations_run = iteration
            for sub in step.loop_steps:
                iter_step_name = f"{step.name}__iter{iteration}__{sub.name}"
                sub_clone = sub.model_copy(update={"name": iter_step_name})
                if sub_clone.mode == "agent":
                    svc_env = self._service_env(sub_clone.service or step.service or "main")
                    await self._stage_inputs_and_files(sub_clone, [svc_env])
                    prompt = self._resolve_prompt(step=sub)
                    ctx, model_label = await self._run_agent_once(
                        step_name=iter_step_name,
                        instruction=f"[Iteration {iteration}/{step.max_iterations}]\n\n{prompt}",
                        svc_env=svc_env,
                        agent_ref=sub_clone.effective_agent_ref or step.effective_agent_ref,
                        override=sub_clone.agent_override or step.agent_override,
                        resume_from=sub_clone.resume_from,
                        timeout_sec=sub_clone.timeout_sec or step.timeout_sec,
                    )
                    await self._collect_outputs(sub_clone, [svc_env])
                    iteration_results.append(StepResult(step_name=iter_step_name, agent_result=ctx))
                    sub_models[iter_step_name] = model_label
                elif sub_clone.mode == "command":
                    ctx = await self._execute_command_step(sub_clone)
                    iteration_results.append(StepResult(step_name=iter_step_name, agent_result=ctx))
                elif sub_clone.mode in ("collab", "swarm"):
                    ctx = await self._execute_collab_or_swarm_step(sub_clone)
                    iteration_results.append(StepResult(step_name=iter_step_name, agent_result=ctx))

            if step.stop_command:
                check_env = self._service_env(step.service or "main")
                check_res = await check_env.exec(step.stop_command, cwd=step.cwd)
                if check_res.return_code == step.stop_exit_code:
                    stop_reason = "stop_command"
                    break

        target_env = self._service_env(step.service or "main")
        await self._collect_outputs(step, [target_env])
        combined_ctx, _ = aggregate_step_usage(iteration_results, step_models=sub_models)
        combined_ctx.metadata = {
            "mode": "loop",
            "iterations": iterations_run,
            "stop_reason": stop_reason,
        }
        return combined_ctx

    async def _run_step_with_retries(self, step: FlotillaStepConfig) -> StepResult:
        started_at = datetime.now(UTC)
        attempt = 0

        while True:
            attempt += 1
            try:
                if step.mode == "agent":
                    ctx = await self._execute_agent_step(step)
                elif step.mode == "command":
                    ctx = await self._execute_command_step(step)
                elif step.mode in ("collab", "swarm"):
                    ctx = await self._execute_collab_or_swarm_step(step)
                elif step.mode == "loop":
                    ctx = await self._execute_loop_step(step)
                else:
                    raise ValueError(f"Unsupported step mode: {step.mode}")

                finished_at = datetime.now(UTC)
                return StepResult(
                    step_name=step.name,
                    agent_result=ctx,
                    agent_execution=TimingInfo(started_at=started_at, finished_at=finished_at),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if not self._should_retry(step.retry, attempt, exc):
                    finished_at = datetime.now(UTC)
                    return StepResult(
                        step_name=step.name,
                        exception_info=ExceptionInfo.from_exception(exc),
                        agent_execution=TimingInfo(started_at=started_at, finished_at=finished_at),
                    )

                delay = self._compute_backoff(step.retry, attempt, exc)
                logger.warning(
                    "Step '%s' attempt %d/%d failed (%s: %s); retrying in %.1fs.",
                    step.name,
                    attempt,
                    step.retry.max_attempts,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                if step.retry.reset_strategy == "clean_outputs" and step.outputs:
                    svc_env = self._service_env(step.service or "main")
                    await svc_env.clean_paths([o.path for o in step.outputs])
                if delay > 0:
                    await asyncio.sleep(delay)

    def _is_step_useful(self, step_name: str, unrunnable: set[str]) -> bool:
        desc = self.plan.descendants[step_name]
        if not desc:
            return True
        for d in desc:
            if d in unrunnable:
                continue
            if self.plan.can_reach_quorum(
                d,
                succeeded=self._succeeded,
                failed=set(self._failed.keys()) | unrunnable,
            ):
                return True
        return False

    async def run(self, *, run_prepare: bool = True) -> DagRunResult:
        if run_prepare:
            await self.prepare()

        pending: set[str] = set(self.plan.order)
        running: dict[str, asyncio.Task[StepResult]] = {}
        terminal: set[str] = set()
        unrunnable: set[str] = set()
        stagger_sec = self.config.execution.step_stagger_ms / 1000.0
        launch_counter = 0

        async def _launch(step_name: str, delay: float) -> StepResult:
            if delay > 0:
                await asyncio.sleep(delay)
            step = self.plan.steps_by_name[step_name]
            if self._step_sem is not None:
                async with self._step_sem:
                    return await self._run_step_with_retries(step)
            return await self._run_step_with_retries(step)

        while pending or running:
            changed = True
            while changed:
                changed = False
                for name in list(pending):
                    if not self.plan.can_reach_quorum(
                        name,
                        succeeded=self._succeeded,
                        failed=set(self._failed.keys()) | unrunnable,
                    ):
                        pending.remove(name)
                        unrunnable.add(name)
                        terminal.add(name)
                        self._skipped.append(name)
                        changed = True

            for r_name, task in list(running.items()):
                if not task.done() and not self._is_step_useful(r_name, unrunnable):
                    task.cancel()

            for name in list(self.plan.order):
                if name not in pending:
                    continue
                if self.plan.is_ready(
                    name,
                    succeeded=self._succeeded,
                    failed=set(self._failed.keys()) | unrunnable,
                    terminal=terminal,
                ):
                    pending.remove(name)
                    delay = stagger_sec * launch_counter if stagger_sec > 0 else 0.0
                    launch_counter += 1
                    running[name] = asyncio.create_task(_launch(name, delay))

            if not running:
                break

            done_tasks, _ = await asyncio.wait(
                running.values(),
                return_when=asyncio.FIRST_COMPLETED,
            )

            for r_name, task in list(running.items()):
                if task not in done_tasks:
                    continue
                del running[r_name]
                terminal.add(r_name)
                try:
                    res = task.result()
                except asyncio.CancelledError:
                    self._skipped.append(r_name)
                    unrunnable.add(r_name)
                    continue

                self._step_results[r_name] = res
                if res.exception_info is not None:
                    self._failed[r_name] = (
                        f"{res.exception_info.exception_type}: "
                        f"{res.exception_info.exception_message}"
                    )
                else:
                    self._succeeded.add(r_name)

        ordered_results = [
            self._step_results[name] for name in self.plan.order if name in self._step_results
        ]
        combined_ctx, per_model = aggregate_step_usage(
            ordered_results,
            step_models=self._step_models,
            resume_parents=self._resume_parents,
            cumulative_resume_steps=self._cumulative_resume_steps,
        )
        return DagRunResult(
            step_results=ordered_results,
            aggregated_context=combined_ctx,
            model_usage=per_model,
            collected_outputs=dict(self._collected_outputs),
            transcripts=dict(self._transcripts),
            failed_steps=dict(self._failed),
            skipped_steps=list(self._skipped),
        )


_RUNTIME_INSTALLED = False

_FLOTILLA_STEP_KEYS = frozenset(
    {
        "mode",
        "depends_on",
        "service",
        "pool",
        "agent_name",
        "agent_spec",
        "agent_override",
        "resume_from",
        "inputs",
        "files",
        "outputs",
        "retry",
        "join",
        "participants",
        "board",
        "loop_steps",
    }
)


def _raw_toml_uses_flotilla(raw: dict) -> bool:
    if raw.get("metadata", {}).get("flotilla_engine"):
        return True
    if raw.get("agents") or raw.get("pools") or raw.get("execution"):
        return True
    for step in raw.get("steps") or []:
        if isinstance(step, dict) and any(k in step for k in _FLOTILLA_STEP_KEYS):
            return True
    return False


def install_flotilla_runtime(settings: FlotillaSettings | None = None) -> None:
    """Patch Harbor's `MultiStepTrial` so Harbor executes Flotilla DAGs and pure swarms.

    Idempotent. Non-Flotilla stock Harbor multi-step tasks (including those with step names
    like `_setup` or spaces) bypass Flotilla completely and run through stock Harbor.
    """
    global _RUNTIME_INSTALLED
    if _RUNTIME_INSTALLED:
        return

    from harbor.trial.multi_step import MultiStepTrial

    orig_prepare = MultiStepTrial._prepare
    orig_run = MultiStepTrial._run
    active_settings = settings or FlotillaSettings()

    def _load_flotilla_config(trial: MultiStepTrial) -> FlotillaTaskConfig | None:
        cfg_path = trial.task.paths.config_path
        if not cfg_path.is_file():
            return None
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        if not _raw_toml_uses_flotilla(raw):
            return None
        parsed = FlotillaTaskConfig.model_validate(raw)
        return parsed if parsed.has_dag_features() else None

    async def _patched_prepare(self: MultiStepTrial) -> None:
        fcfg = _load_flotilla_config(self)
        if fcfg is None:
            await orig_prepare(self)
            return

        if getattr(self, "_task_trajectory_error", None) is not None:
            raise self._task_trajectory_error
        await self._setup_agent_environment()
        try:
            await self.agent_environment.run_healthcheck()
            if hasattr(self, "_upload_injected_skills"):
                await self._upload_injected_skills()
            runner = FlotillaDagRunner(
                config=fcfg,
                task_dir=self.task.task_dir,
                base_env=self.agent_environment,
                run_dir=self.paths.trial_dir,
                default_agent_config=self.config.agent,
                settings=active_settings,
                control_channel=get_active_control_channel(),
                session_memory=get_active_session_memory(),
            )
            await runner.prepare()
            self._flotilla_runner = runner  # type: ignore[attr-defined]
        finally:
            self._write_stream_handle()
        self.result.agent_info = self.agent.to_agent_info()

    async def _patched_run(self: MultiStepTrial) -> None:
        runner: FlotillaDagRunner | None = getattr(self, "_flotilla_runner", None)
        if runner is None:
            await orig_run(self)
            return

        dag_result = await runner.run(run_prepare=False)
        self.result.step_results = dag_result.step_results
        self.result.agent_result = dag_result.aggregated_context
        if not dag_result.ok:
            err_msg = "; ".join(f"{k}: {v}" for k, v in dag_result.failed_steps.items())
            self.result.exception_info = ExceptionInfo.from_exception(
                RuntimeError(f"Flotilla DAG failed: {err_msg}")
            )

        if not self.config.verifier.disable and self.task.paths.discovered_test_path is not None:
            # Mirror collected step outputs (which may have been written on sidecar peer containers)
            # and `events.jsonl` onto `main` so Harbor's verifier can grade them seamlessly.
            main_env = runner._service_env("main")
            for step in runner.config.steps:
                step_outs = dag_result.collected_outputs.get(step.name, {})
                for out_spec in step.outputs:
                    host_path = step_outs.get(out_spec.path) or step_outs.get(out_spec.logical_name)
                    if host_path is not None and host_path.exists():
                        with contextlib.suppress(Exception):
                            if host_path.is_dir():
                                await main_env.upload_dir(host_path, out_spec.path)
                            else:
                                await main_env.upload_file(host_path, out_spec.path)
            events_file = self.paths.trial_dir / "events.jsonl"
            if events_file.is_file():
                with contextlib.suppress(Exception):
                    await main_env.upload_file(events_file, "/logs/flotilla/events.jsonl")

            self.result.verifier = TimingInfo(started_at=self._now())
            mode = resolve_task_verifier_mode(self.task.config)
            user = self.task.config.verifier.user
            try:
                if mode == VerifierEnvironmentMode.SEPARATE:
                    self.result.verifier_result = await self._run_separate_verifier(
                        key="trial",
                        timeout_sec=self._verifier_timeout_sec,
                        artifacts_dir=self.paths.artifacts_dir,
                        user=user,
                    )
                else:
                    self.result.verifier_result = await self._run_shared_verifier(
                        timeout_sec=self._verifier_timeout_sec,
                        user=user,
                    )
            finally:
                self.result.verifier.finished_at = self._now()

        await self._stop_agent_environment()
        self.paths.cleanup_empty_mount_dirs()

    MultiStepTrial._prepare = _patched_prepare  # type: ignore[method-assign]
    MultiStepTrial._run = _patched_run  # type: ignore[method-assign]
    _RUNTIME_INSTALLED = True
