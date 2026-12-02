"""GitHub-Actions-style declarative workflow schema (`jobs:`, `needs:`, `matrix:`, `uses:`, `swarm:`)."""

from __future__ import annotations

import itertools
import re
import tomllib
from collections import deque
from pathlib import Path
from typing import Any, Literal

import tomli_w
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from flotilla.models.agents import AgentRef, AgentSpec
from flotilla.models.dag import (
    BoardConfig,
    CollabParticipant,
    DagCycleError,
    DagIsolationError,
    DagValidationError,
    ExecutionConfig,
    StepJoinConfig,
    StepOutput,
    StepRetryConfig,
    strip_none,
)
from flotilla.models.run import EnvironmentSpec, EnvRef, VerifierSpec

_MATRIX_VAR_RE = re.compile(r"\$\{\{\s*matrix\.([a-zA-Z0-9_-]+)\s*\}\}")


def render_matrix_template(text: str, values: dict[str, Any]) -> str:
    """Substitute `${{ matrix.<key> }}` placeholders inside prompts, commands, or paths."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise DagValidationError(
                f"Unknown matrix variable '${{{{ matrix.{key} }}}}' "
                f"(available: {sorted(values.keys())})."
            )
        return str(values[key])

    return _MATRIX_VAR_RE.sub(_replace, text)


def expand_matrix(matrix: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a GitHub-Actions-style matrix dict into the Cartesian product of combinations."""
    if not matrix:
        return [{}]
    keys = list(matrix.keys())
    lists = [matrix[k] for k in keys]
    if any(len(vals) == 0 for vals in lists):
        raise DagValidationError("Matrix axes cannot be empty lists.")
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*lists)]


class JobStep(BaseModel):
    """One sequential step inside a job's sandbox (either a shell `run` or an agent `prompt`)."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    run: str | None = Field(default=None, description="Shell command executed in the job sandbox.")
    prompt: str | None = Field(
        default=None, description="Agent prompt executed in the job sandbox."
    )
    agent: AgentRef | None = Field(
        default=None,
        description="Optional named agent from `agents:` or inline `AgentSpec` for this step.",
    )
    resume: bool = Field(
        default=False,
        description="Resume the previous agent session inside this job's sandbox.",
    )
    cwd: str | None = None
    timeout_sec: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_run_or_prompt(self) -> JobStep:
        if (self.run is None) == (self.prompt is None):
            raise ValueError("JobStep must specify exactly one of 'run' or 'prompt'.")
        return self


class JobSwarmConfig(BaseModel):
    """Pure peer swarm configuration embedded under `jobs.<id>.swarm`."""

    model_config = ConfigDict(extra="forbid")

    prompt: str | None = Field(default=None, description="Shared objective for all peers.")
    peers: list[CollabParticipant] = Field(min_length=1)
    board: BoardConfig = Field(default_factory=BoardConfig)
    dynamic: bool | None = Field(
        default=None,
        description="Shorthand for `board.dynamic` (enables runtime `collab spawn` / `collab remove`).",
    )
    allow_spawn: Literal["leader", "any", "none"] | None = Field(
        default=None,
        description="Shorthand for `board.allow_spawn`.",
    )
    allow_remove: Literal["leader", "any", "none"] | None = Field(
        default=None,
        description="Shorthand for `board.allow_remove`.",
    )
    max_peers: int | None = Field(
        default=None,
        ge=2,
        description="Shorthand for `board.max_peers`.",
    )
    blind_wave: bool = Field(
        default=False,
        description="If true, run each peer blind first before opening the collab room.",
    )
    debate_prompt: str | None = Field(
        default=None,
        description="Prompt used when opening the collab room after `blind_wave=True`.",
    )

    def effective_board(self) -> BoardConfig:
        updates: dict[str, Any] = {}
        if self.dynamic is not None:
            updates["dynamic"] = self.dynamic
        if self.allow_spawn is not None:
            updates["allow_spawn"] = self.allow_spawn
        if self.allow_remove is not None:
            updates["allow_remove"] = self.allow_remove
        if self.max_peers is not None:
            updates["max_peers"] = self.max_peers
        return self.board.model_copy(update=updates) if updates else self.board

    @model_validator(mode="after")
    def _validate_swarm_peers(self) -> JobSwarmConfig:
        eff = self.effective_board()
        min_peers = 1 if eff.dynamic else 2
        if len(self.peers) < min_peers:
            raise ValueError(
                f"Swarm requires at least {min_peers} peer(s) "
                "(set `dynamic: true` to start from a single seed peer)."
            )
        if eff.dynamic and eff.max_peers < len(self.peers):
            raise ValueError(
                f"Swarm max_peers={eff.max_peers} cannot be smaller than "
                f"initial peer count ({len(self.peers)})."
            )
        return self


class JobSpec(BaseModel):
    """One job in a GitHub-Actions-style Flotilla workflow (`jobs.<id>`)."""

    model_config = ConfigDict(extra="forbid")

    needs: list[str] = Field(default_factory=list)
    uses: Path | None = Field(
        default=None,
        description="Run an existing Harbor task directory (or Flotilla task.toml) directly.",
    )
    prompt: str | None = None
    prompt_file: Path | None = None
    run: str | None = Field(
        default=None,
        description="Single deterministic shell command on the host (0 LLM tokens).",
    )
    steps: list[JobStep] = Field(default_factory=list)
    swarm: JobSwarmConfig | None = None
    agent: AgentRef | None = Field(
        default=None,
        description="Named agent key from `agents:` or an inline `AgentSpec` (harness + model).",
    )
    image: str | None = Field(default=None)
    environment: EnvRef | None = Field(
        default=None,
        description="Named key in `environments:` or inline `EnvironmentSpec` for this job.",
    )
    matrix: dict[str, list[Any]] = Field(default_factory=dict)
    shards_per_pod: int = Field(default=1, ge=1)
    max_parallel: int | None = Field(default=None, ge=1)
    min_succeeded: int | None = Field(default=None, ge=1)
    inputs: dict[str, str] = Field(default_factory=dict)
    outputs: list[str | StepOutput] = Field(default_factory=list)
    retry: StepRetryConfig = Field(default_factory=StepRetryConfig)
    join: StepJoinConfig = Field(default_factory=StepJoinConfig)
    on_error: Literal["fail", "continue", "fallback"] = Field(
        default="fail",
        description=(
            "Single-node failure policy: 'fail' (default) fails the run and skips join=all "
            "descendants; 'continue' tolerates failure so downstream jobs can run without its "
            "outputs; 'fallback' re-runs the job on `fallback_agent`."
        ),
    )
    fallback_agent: AgentRef | None = Field(
        default=None,
        description="Backup named agent or inline AgentSpec used when `on_error: fallback`.",
    )
    verify: bool | None = None
    timeout_sec: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_job_body(self) -> JobSpec:
        modes = sum(
            bool(x)
            for x in (
                self.uses is not None,
                self.prompt is not None or self.prompt_file is not None,
                self.run is not None,
                bool(self.steps),
                self.swarm is not None,
            )
        )
        if modes == 0:
            raise ValueError(
                "JobSpec requires one of: 'uses', 'prompt'/'prompt_file', 'run', 'steps', or 'swarm'."
            )
        if modes > 1:
            raise ValueError(
                "JobSpec must set only one execution kind ('uses', 'prompt', 'run', 'steps', or 'swarm')."
            )
        if self.on_error == "fallback" and self.fallback_agent is None:
            raise ValueError("JobSpec with on_error='fallback' requires 'fallback_agent'.")
        return self

    def normalized_outputs(self) -> list[StepOutput]:
        return [
            item if isinstance(item, StepOutput) else StepOutput(path=item, required=True)
            for item in self.outputs
        ]


class WorkflowPlan(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    order: list[str]
    waves: list[list[str]]
    ancestors: dict[str, set[str]]


class Workflow(BaseModel):
    """GitHub-Actions-style multi-agent workflow (`workflow.yml`, `workflow.toml`, or Python)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    on: list[str] = Field(default_factory=lambda: ["manual"])
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    environments: dict[str, EnvironmentSpec] = Field(
        default_factory=dict,
        description="Named reusable environments referenced by jobs, agents, or swarm peers.",
    )
    agents: dict[str, AgentSpec] = Field(default_factory=dict)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    jobs: dict[str, JobSpec] = Field(min_length=1)
    verifier: VerifierSpec | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("on", mode="before")
    @classmethod
    def _coerce_on(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [v]
        return list(v)

    @classmethod
    def model_validate_yaml(cls, text: str) -> Workflow:
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise DagValidationError("Workflow YAML root must be a mapping.")
        # YAML 1.1 (PyYAML) parses bare `on:` as boolean True; normalize back to "on".
        if True in data and "on" not in data:
            data = {("on" if k is True else k): v for k, v in data.items()}
        return cls.model_validate(data)

    @classmethod
    def from_yaml_file(cls, path: Path | str) -> Workflow:
        return cls.model_validate_yaml(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def model_validate_toml(cls, text: str) -> Workflow:
        return cls.model_validate(tomllib.loads(text))

    @classmethod
    def from_toml_file(cls, path: Path | str) -> Workflow:
        return cls.model_validate_toml(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_file(cls, path: Path | str) -> Workflow:
        p = Path(path)
        if p.suffix.lower() in {".yml", ".yaml"}:
            return cls.from_yaml_file(p)
        return cls.from_toml_file(p)

    def model_dump_yaml(self) -> str:
        raw = strip_none(self.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
        ordered: dict[str, Any] = {"name": self.name}
        if "on" in raw:
            ordered["on"] = raw.pop("on")
        for key in (
            "description",
            "environment",
            "environments",
            "execution",
            "agents",
            "jobs",
            "verifier",
            "metadata",
        ):
            if key in raw:
                ordered[key] = raw.pop(key)
        ordered.update(raw)
        return yaml.safe_dump(ordered, sort_keys=False, width=100)

    def model_dump_toml(self) -> str:
        raw = self.model_dump(mode="json", exclude_none=True)
        return tomli_w.dumps(strip_none(raw))

    def validate_workflow(self) -> WorkflowPlan:
        return validate_workflow(self)


def parse_input_ref(ref: str) -> tuple[str, str]:
    if ":" in ref:
        job_id, artifact = ref.split(":", 1)
        return job_id.strip(), artifact.strip() or "*"
    return ref.strip(), "*"


def validate_workflow(wf: Workflow) -> WorkflowPlan:
    """Validate job DAG acyclicity, strict ancestor input isolation, agent refs, matrices, quorum."""
    in_degree: dict[str, int] = {}
    children: dict[str, list[str]] = {jid: [] for jid in wf.jobs}

    for agent_id, spec in wf.agents.items():
        if isinstance(spec.environment, str) and spec.environment not in wf.environments:
            raise DagValidationError(
                f"Agent '{agent_id}' references unknown environment '{spec.environment}'."
            )

    for jid, job in wf.jobs.items():
        if isinstance(job.environment, str) and job.environment not in wf.environments:
            raise DagValidationError(
                f"Job '{jid}' references unknown environment '{job.environment}'."
            )
        if isinstance(job.agent, str) and job.agent not in wf.agents:
            raise DagValidationError(f"Job '{jid}' references unknown agent '{job.agent}'.")
        if isinstance(job.fallback_agent, str) and job.fallback_agent not in wf.agents:
            raise DagValidationError(
                f"Job '{jid}' references unknown fallback_agent '{job.fallback_agent}'."
            )
        if (
            isinstance(job.agent, AgentSpec)
            and isinstance(job.agent.environment, str)
            and job.agent.environment not in wf.environments
        ):
            raise DagValidationError(
                f"Inline agent on job '{jid}' references unknown environment "
                f"'{job.agent.environment}'."
            )
        for step in job.steps:
            if isinstance(step.agent, str) and step.agent not in wf.agents:
                raise DagValidationError(
                    f"Step in job '{jid}' references unknown agent '{step.agent}'."
                )
        if job.swarm is not None:
            for p in job.swarm.peers:
                if isinstance(p.agent, str) and p.agent not in wf.agents:
                    raise DagValidationError(
                        f"Swarm peer '{p.name}' in job '{jid}' references unknown agent '{p.agent}'."
                    )
                if isinstance(p.environment, str) and p.environment not in wf.environments:
                    raise DagValidationError(
                        f"Swarm peer '{p.name}' in job '{jid}' references unknown environment "
                        f"'{p.environment}'."
                    )

        combos = expand_matrix(job.matrix)
        unit_count = (
            (len(combos) + job.shards_per_pod - 1) // job.shards_per_pod
            if (job.swarm is not None and job.matrix)
            else len(combos)
        )
        if job.min_succeeded is not None and job.min_succeeded > unit_count:
            raise DagValidationError(
                f"Job '{jid}' min_succeeded={job.min_succeeded} exceeds {unit_count} "
                f"{'pods' if (job.swarm is not None and job.matrix) else 'matrix items'}."
            )

        in_degree[jid] = len(job.needs)
        for dep in job.needs:
            if dep == jid:
                raise DagCycleError(f"Job '{jid}' cannot depend on itself.")
            if dep not in wf.jobs:
                raise DagValidationError(f"Job '{jid}' needs unknown job '{dep}'.")
            children[dep].append(jid)

        if job.join.mode == "quorum":
            if not job.needs:
                raise DagValidationError(f"Job '{jid}' uses join.mode='quorum' without needs.")
            assert job.join.min_succeeded is not None
            if job.join.min_succeeded > len(job.needs):
                raise DagValidationError(
                    f"Job '{jid}' join min_succeeded={job.join.min_succeeded} exceeds "
                    f"{len(job.needs)} needs."
                )

    ready = deque([jid for jid, deg in in_degree.items() if deg == 0])
    order: list[str] = []
    waves: list[list[str]] = []
    while ready:
        wave = list(ready)
        ready.clear()
        waves.append(wave)
        for jid in wave:
            order.append(jid)
            for child in children[jid]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    ready.append(child)

    if len(order) != len(wf.jobs):
        stuck = sorted(jid for jid, deg in in_degree.items() if deg > 0)
        raise DagCycleError(f"Cycle detected among workflow jobs: {', '.join(stuck)}.")

    ancestors: dict[str, set[str]] = {jid: set() for jid in order}
    for jid in order:
        anc: set[str] = set()
        for dep in wf.jobs[jid].needs:
            anc.add(dep)
            anc.update(ancestors[dep])
        ancestors[jid] = anc

    for jid in order:
        job = wf.jobs[jid]
        for mount_as, ref in job.inputs.items():
            if ref.startswith("file:"):
                continue
            src_job, _ = parse_input_ref(ref)
            if src_job not in wf.jobs:
                raise DagValidationError(
                    f"Job '{jid}' input '{mount_as}' references unknown job '{src_job}'."
                )
            if src_job not in ancestors[jid]:
                raise DagIsolationError(
                    f"Isolation violation in job '{jid}': input '{mount_as}' from '{src_job}' "
                    f"is not in transitive needs ({sorted(ancestors[jid])})."
                )

    return WorkflowPlan(order=order, waves=waves, ancestors=ancestors)
