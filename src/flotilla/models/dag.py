"""Pydantic v2 schema and static validator for Flotilla DAG and pure-swarm task.toml files."""

from __future__ import annotations

import re
import tomllib
from collections import deque
from pathlib import Path
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from flotilla.models.agents import AgentOverride, AgentRef, AgentSpec
from flotilla.models.run import EnvRef

_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def strip_none(value: Any) -> Any:
    """Recursively drop None values and normalize Path objects for TOML serialization."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_none(v) for v in value if v is not None]
    return value


class DagValidationError(ValueError):
    """Base error raised when a DAG or swarm specification is invalid."""


class DagCycleError(DagValidationError):
    """Raised when step dependencies contain a cycle."""


class DagIsolationError(DagValidationError):
    """Raised when a step tries to read inputs from a non-ancestor (e.g. a blind sibling)."""


class StepInput(BaseModel):
    """Declarative read-only (by default) artifact handoff from an ancestor step."""

    model_config = ConfigDict(extra="forbid")

    from_step: str = Field(description="Ancestor step name that produced the artifact.")
    path: str = Field(description="Artifact logical name or source path from the ancestor step.")
    mount_as: str = Field(description="Container path where the host stages this input.")
    read_only: bool = Field(
        default=True,
        description="Stage with chmod a-w so downstream steps cannot tamper with prior outputs.",
    )
    required: bool = Field(
        default=True,
        description="Set False when reading from optional/quorum dependencies.",
    )


class StepFile(BaseModel):
    """Host file or inline text staged specifically into one step's container before execution."""

    model_config = ConfigDict(extra="forbid")

    source: str | None = Field(
        default=None,
        description="Path relative to the task directory (or absolute host path) to upload.",
    )
    content: str | None = Field(
        default=None,
        description="Inline UTF-8 text content uploaded directly to mount_as.",
    )
    mount_as: str = Field(description="Destination path inside the step's container.")
    read_only: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_source_or_content(self) -> StepFile:
        if (self.source is None) == (self.content is None):
            raise ValueError("StepFile must specify exactly one of 'source' or 'content'.")
        return self


class StepOutput(BaseModel):
    """Private output contract extracted by the host after a step finishes."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Path inside the step's container to collect.")
    name: str | None = Field(
        default=None,
        description="Logical output key referenced by downstream StepInput.path (defaults to basename).",
    )
    required: bool = Field(
        default=True,
        description="Fail the step if this output is missing after execution.",
    )
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema checked against the output file when collected.",
    )

    @property
    def logical_name(self) -> str:
        return self.name or Path(self.path).name


DEFAULT_RETRY_EXCEPTIONS: list[str] = [
    "ApiRateLimitError",
    "ApiOverloadedError",
    "ApiConnectionClosedError",
    "ApiResponseStalledError",
    "NonZeroAgentExitCodeError",
    "TimeoutError",
]


class StepRetryConfig(BaseModel):
    """Per-step retry policy so one transient 429 never kills a multi-container swarm."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=1, ge=1)
    backoff_sec: float = Field(default=5.0, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    max_backoff_sec: float = Field(default=120.0, ge=0.0)
    retry_on: list[str] = Field(default_factory=lambda: list(DEFAULT_RETRY_EXCEPTIONS))
    reset_strategy: Literal["in_place", "clean_outputs"] = "clean_outputs"
    attempt_timeout_sec: float | None = Field(default=None, gt=0)


class StepJoinConfig(BaseModel):
    """Controls how a step waits on multiple upstream dependencies (all vs quorum)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["all", "quorum"] = "all"
    min_succeeded: int | None = Field(default=None, ge=1)
    allow_failed_inputs: bool = Field(
        default=True,
        description="When mode='quorum', skip inputs whose producer failed instead of raising.",
    )

    @model_validator(mode="after")
    def _validate_quorum(self) -> StepJoinConfig:
        if self.mode == "quorum" and self.min_succeeded is None:
            raise ValueError("StepJoinConfig with mode='quorum' requires 'min_succeeded'.")
        if self.mode == "all" and self.min_succeeded is not None:
            raise ValueError("StepJoinConfig 'min_succeeded' is only valid when mode='quorum'.")
        return self


class CollabParticipant(BaseModel):
    """One participant container/agent inside a `mode='collab'` or `mode='swarm'` room."""

    model_config = ConfigDict(extra="forbid")

    name: str
    service: str | None = Field(
        default=None,
        description="Compose service name; defaults to participant name in compiled swarms or 'main'.",
    )
    pool: str | None = None
    agent: AgentRef | None = Field(
        default=None,
        description="Named agent key from `agents.<name>` or an inline `AgentSpec`.",
    )
    environment: EnvRef | None = Field(
        default=None,
        description=(
            "Optional per-peer container environment (named key in `environments:` or inline "
            "`EnvironmentSpec`), allowing heterogeneous containers inside one swarm."
        ),
    )
    agent_override: AgentOverride | None = None
    resume_from: str | None = Field(
        default=None,
        description="Ancestor step on the same container whose native session this participant resumes.",
    )
    prompt: str | None = Field(default=None, description="Inline participant prompt.")
    prompt_file: str | None = Field(
        default=None,
        description="Path to participant instruction file relative to the step directory.",
    )
    leader: bool = Field(
        default=False,
        description="Designates the leader for stop_when='leader_done' or degrade_to_leader fallback.",
    )
    on_error: Literal["fail_step", "degrade_to_leader"] = "fail_step"

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not _SLUG_RE.match(v):
            raise ValueError(f"Invalid participant name '{v}'. Use [a-zA-Z0-9._-].")
        return v

    @model_validator(mode="after")
    def _validate_target(self) -> CollabParticipant:
        if self.service is not None and self.pool is not None:
            raise ValueError(f"Participant '{self.name}' cannot set both 'service' and 'pool'.")
        return self


class BoardConfig(BaseModel):
    """Scoped messaging room configuration for `mode='collab'` and pure `mode='swarm'` steps."""

    model_config = ConfigDict(extra="forbid")

    transport: Literal["host_relay", "shared_volume"] = Field(
        default="host_relay",
        description=(
            "'host_relay' relays messages across isolated containers via the host runtime "
            "(zero shared volumes); 'shared_volume' uses a room-scoped directory with flock."
        ),
    )
    room_id: str | None = Field(
        default=None,
        description="Unique room identifier (defaults to step name) preventing cross-pod leaks.",
    )
    mount_path: str = Field(default="/run/flotilla/board")
    cli_path: str = Field(default="/usr/local/bin/collab")
    max_rounds: int = Field(default=12, ge=1)
    quiescence_sec: float = Field(default=30.0, gt=0.0)
    poll_interval_sec: float = Field(default=0.5, gt=0.0)
    stop_when: Literal["leader_done", "all_done", "quiescence", "max_rounds"] = "all_done"
    inject_cli: bool = Field(default=True)
    allow_shared_service: bool = Field(default=False)
    # Dynamic swarm membership controls (agents adding/removing peers at runtime)
    dynamic: bool = Field(
        default=False,
        description="Enable runtime `collab spawn` and `collab remove` membership changes.",
    )
    allow_spawn: Literal["leader", "any", "none"] = Field(
        default="leader",
        description="Who may add peers via `collab spawn` when dynamic=True.",
    )
    allow_remove: Literal["leader", "any", "none"] = Field(
        default="leader",
        description="Who may remove peers via `collab remove` when dynamic=True.",
    )
    max_peers: int = Field(
        default=6,
        ge=2,
        description="Upper bound on simultaneous active peers in a dynamic swarm.",
    )
    standby_services: list[str] = Field(
        default_factory=list,
        description=(
            "Pre-provisioned standby container services used when spawning new peers. "
            "Auto-populated by the compiler when dynamic=True and standby_pool is omitted."
        ),
    )
    standby_pool: str | None = Field(
        default=None,
        description="Optional named `[pools.<name>]` from which dynamically spawned peers are leased.",
    )
    min_ledger_entries: int = Field(
        default=0,
        ge=0,
        description=(
            "Optional exploration floor: reject premature leader `collab done` until at least "
            "this many structured entries exist in the room's Research Ledger."
        ),
    )
    min_peers_spawned: int = Field(
        default=0,
        ge=0,
        description=(
            "Optional exploration floor: reject premature leader `collab done` until at least "
            "this many dynamic peers have been spawned to contribute."
        ),
    )
    spend_cap_usd: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Optional live USD spend cap for the swarm. Agents receive real-time spend updates "
            "and gracefully pause once the cap is reached."
        ),
    )


class PoolConfig(BaseModel):
    """Named pool of identical warm services leased dynamically to steps."""

    model_config = ConfigDict(extra="forbid")

    services: list[str] = Field(min_length=1)
    reset_paths: list[str] = Field(default_factory=list)


class ExecutionConfig(BaseModel):
    """Concurrency, stagger, setup-throttling, and verifier policy for a DAG or workflow."""

    model_config = ConfigDict(extra="forbid")

    max_parallel_steps: int | None = Field(default=None, ge=1)
    max_parallel_setup: int = Field(default=4, ge=1)
    n_concurrent_trials: int = Field(default=4, ge=1)
    per_provider_concurrency: dict[str, int] = Field(default_factory=dict)
    setup_stagger_ms: int = Field(default=0, ge=0)
    step_stagger_ms: int = Field(default=0, ge=0)
    agent_tools_cache_dir: str | None = None
    disable_verifier: bool = True

    @field_validator("per_provider_concurrency")
    @classmethod
    def _validate_provider_caps(cls, v: dict[str, int]) -> dict[str, int]:
        for provider, cap in v.items():
            if cap < 1:
                raise ValueError(f"Provider '{provider}' concurrency cap must be >= 1, got {cap}.")
        return v


class FlotillaStepConfig(BaseModel):
    """One node in a `task.toml` `[[steps]]` DAG (or pure peer swarm room).

    Note: Harbor's stock `StepConfig.agent` expects a table (`timeout_sec`, `user`), so in
    `task.toml` a step references a named `[agents.<name>]` via `agent_name = "..."` to stay
    100% compatible with stock `harbor.models.task.config.TaskConfig`.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    mode: Literal["agent", "collab", "swarm", "command", "loop"] = "agent"
    description: str | None = None
    service: str | None = None
    pool: str | None = None
    agent_name: str | None = Field(
        default=None,
        description="Key in `[agents.<name>]` selecting harness/model for this step.",
    )
    agent_spec: AgentSpec | None = Field(
        default=None,
        description="Optional inline `AgentSpec` (harness + model) for this step.",
    )
    agent_override: AgentOverride | None = None
    depends_on: list[str] = Field(default_factory=list)
    resume_from: str | None = None
    prompt: str | None = None
    prompt_file: str | None = None
    command: str | None = None
    cwd: str | None = None
    timeout_sec: float | None = Field(default=None, gt=0)
    skip_verifier: bool = True
    inputs: list[StepInput] = Field(default_factory=list)
    files: list[StepFile] = Field(default_factory=list)
    outputs: list[StepOutput] = Field(default_factory=list)
    retry: StepRetryConfig = Field(default_factory=StepRetryConfig)
    join: StepJoinConfig = Field(default_factory=StepJoinConfig)
    participants: list[CollabParticipant] = Field(default_factory=list)
    board: BoardConfig = Field(default_factory=BoardConfig)
    loop_steps: list[FlotillaStepConfig] = Field(default_factory=list)
    max_iterations: int = Field(default=3, ge=1)
    stop_command: str | None = None
    stop_exit_code: int = 0

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not _SLUG_RE.match(v):
            raise ValueError(f"Invalid step name '{v}'. Use [a-zA-Z0-9._-].")
        return v

    @model_validator(mode="after")
    def _validate_mode_fields(self) -> FlotillaStepConfig:
        if self.service is not None and self.pool is not None:
            raise ValueError(f"Step '{self.name}' cannot set both 'service' and 'pool'.")
        if self.agent_name is not None and self.agent_spec is not None:
            raise ValueError(
                f"Step '{self.name}' cannot set both 'agent_name' and inline 'agent_spec'."
            )
        if self.mode == "command" and not self.command:
            raise ValueError(f"Step '{self.name}' with mode='command' requires 'command'.")
        min_peers = 1 if self.board.dynamic else 2
        if self.mode in ("collab", "swarm") and len(self.participants) < min_peers:
            raise ValueError(
                f"Step '{self.name}' with mode='{self.mode}' requires at least {min_peers} "
                "participant(s)."
            )
        if self.mode == "loop" and not self.loop_steps:
            raise ValueError(
                f"Step '{self.name}' with mode='loop' requires non-empty 'loop_steps'."
            )
        return self

    @property
    def effective_agent_ref(self) -> AgentRef | None:
        return self.agent_spec if self.agent_spec is not None else self.agent_name


FlotillaStepConfig.model_rebuild()


class TaskEnvironmentSection(BaseModel):
    model_config = ConfigDict(extra="allow")

    docker_image: str | None = None
    cpus: int | float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int | None = None
    network_mode: str = "public"
    allowed_hosts: list[str] | None = None
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str | None = None


class TaskAgentSection(BaseModel):
    model_config = ConfigDict(extra="allow")

    timeout_sec: float = 600.0
    setup_timeout_sec: float | None = None
    user: str | int | None = None


class TaskVerifierSection(BaseModel):
    model_config = ConfigDict(extra="allow")

    timeout_sec: float = 600.0
    disable: bool = True


class FlotillaTaskConfig(BaseModel):
    """Harbor-compatible `task.toml` model extended with `[agents.*]`, `[pools.*]`, and DAG steps."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.4"
    metadata: dict[str, Any] = Field(default_factory=dict)
    environment: TaskEnvironmentSection = Field(default_factory=TaskEnvironmentSection)
    agent: TaskAgentSection = Field(default_factory=TaskAgentSection)
    verifier: TaskVerifierSection = Field(default_factory=TaskVerifierSection)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    agents: dict[str, AgentSpec] = Field(default_factory=dict)
    pools: dict[str, PoolConfig] = Field(default_factory=dict)
    steps: list[FlotillaStepConfig] = Field(default_factory=list)

    @classmethod
    def model_validate_toml(cls, text: str) -> FlotillaTaskConfig:
        return cls.model_validate(tomllib.loads(text))

    @classmethod
    def from_toml_file(cls, path: Path | str) -> FlotillaTaskConfig:
        return cls.model_validate_toml(Path(path).read_text(encoding="utf-8"))

    def model_dump_toml(self) -> str:
        raw = self.model_dump(mode="json", exclude_none=True)
        return tomli_w.dumps(strip_none(raw))

    def has_dag_features(self) -> bool:
        if self.metadata.get("flotilla_engine"):
            return True
        if self.agents or self.pools:
            return True
        if self.execution.max_parallel_steps is not None or self.execution.per_provider_concurrency:
            return True
        for step in self.steps:
            if (
                step.mode != "agent"
                or step.depends_on
                or step.service is not None
                or step.pool is not None
                or step.agent_name is not None
                or step.agent_spec is not None
                or step.agent_override is not None
                or step.resume_from is not None
                or step.inputs
                or step.files
                or step.outputs
                or step.retry.max_attempts > 1
                or step.join.mode != "all"
            ):
                return True
        return False

    def plan(self) -> StepDagPlan:
        return validate_step_dag(self)


class StepDagPlan(BaseModel):
    """Validated, topologically sorted execution plan for a `FlotillaTaskConfig`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    order: list[str]
    waves: list[list[str]]
    steps_by_name: dict[str, FlotillaStepConfig]
    ancestors: dict[str, set[str]]
    descendants: dict[str, set[str]]
    service_agents: dict[str, set[str]]
    all_services: set[str]

    def can_reach_quorum(
        self,
        step_name: str,
        *,
        succeeded: set[str],
        failed: set[str],
    ) -> bool:
        step = self.steps_by_name[step_name]
        deps = step.depends_on
        if not deps:
            return True
        if step.join.mode == "all":
            return not any(d in failed for d in deps)
        min_req = step.join.min_succeeded or len(deps)
        possible = sum(1 for d in deps if d not in failed)
        return possible >= min_req

    def is_ready(
        self,
        step_name: str,
        *,
        succeeded: set[str],
        failed: set[str],
        terminal: set[str],
    ) -> bool:
        step = self.steps_by_name[step_name]
        deps = step.depends_on
        if not deps:
            return True
        if not all(d in terminal for d in deps):
            return False
        if step.join.mode == "all":
            return all(d in succeeded for d in deps)
        min_req = step.join.min_succeeded or len(deps)
        return sum(1 for d in deps if d in succeeded) >= min_req


def _agent_install_token(ref: AgentRef | None) -> str:
    if ref is None:
        return "__default__"
    if isinstance(ref, AgentSpec):
        return f"__inline__:{ref.harness_key}"
    return ref


def _collect_service_agents(
    step: FlotillaStepConfig,
    pools: dict[str, PoolConfig],
    service_agents: dict[str, set[str]],
    all_services: set[str],
) -> None:
    def _record(service: str | None, pool: str | None, ref: AgentRef | None) -> None:
        key = _agent_install_token(ref)
        if pool is not None:
            for svc in pools[pool].services:
                all_services.add(svc)
                service_agents.setdefault(svc, set()).add(key)
        else:
            svc = service or "main"
            all_services.add(svc)
            service_agents.setdefault(svc, set()).add(key)

    if step.mode == "agent":
        _record(step.service, step.pool, step.effective_agent_ref)
    elif step.mode in ("collab", "swarm"):
        for participant in step.participants:
            _record(
                participant.service,
                participant.pool,
                participant.agent if participant.agent is not None else step.effective_agent_ref,
            )
        if step.board.dynamic:
            for standby in step.board.standby_services:
                all_services.add(standby)
            if step.board.standby_pool and step.board.standby_pool in pools:
                for standby in pools[step.board.standby_pool].services:
                    all_services.add(standby)
    elif step.mode == "command":
        if step.pool is not None:
            all_services.update(pools[step.pool].services)
        else:
            all_services.add(step.service or "main")
    elif step.mode == "loop":
        for sub in step.loop_steps:
            _collect_service_agents(sub, pools, service_agents, all_services)


def validate_step_dag(config: FlotillaTaskConfig) -> StepDagPlan:
    """Validate DAG acyclicity, isolation, agent refs, pools, resumes, and join policies."""
    steps_by_name: dict[str, FlotillaStepConfig] = {}
    for step in config.steps:
        if step.name in steps_by_name:
            raise DagValidationError(f"Duplicate step name '{step.name}'.")
        steps_by_name[step.name] = step

    for step in config.steps:
        for dep in step.depends_on:
            if dep == step.name:
                raise DagCycleError(f"Step '{step.name}' cannot depend on itself.")
            if dep not in steps_by_name:
                raise DagValidationError(f"Step '{step.name}' depends_on unknown step '{dep}'.")

        if step.agent_name is not None and step.agent_name not in config.agents:
            raise DagValidationError(
                f"Step '{step.name}' references unknown agent '{step.agent_name}'."
            )
        if step.pool is not None and step.pool not in config.pools:
            raise DagValidationError(f"Step '{step.name}' references unknown pool '{step.pool}'.")

        if step.join.mode == "quorum":
            if not step.depends_on:
                raise DagValidationError(
                    f"Step '{step.name}' uses join.mode='quorum' but has no depends_on."
                )
            assert step.join.min_succeeded is not None
            if step.join.min_succeeded > len(step.depends_on):
                raise DagValidationError(
                    f"Step '{step.name}' requires min_succeeded={step.join.min_succeeded} "
                    f"but only has {len(step.depends_on)} dependencies."
                )

        if step.mode in ("collab", "swarm"):
            seen_participants: set[str] = set()
            used_services: set[str] = set()
            pool_demand: dict[str, int] = {}
            for p in step.participants:
                if p.name in seen_participants:
                    raise DagValidationError(
                        f"Step '{step.name}' has duplicate participant '{p.name}'."
                    )
                seen_participants.add(p.name)
                if isinstance(p.agent, str) and p.agent not in config.agents:
                    raise DagValidationError(
                        f"Participant '{p.name}' in step '{step.name}' references "
                        f"unknown agent '{p.agent}'."
                    )
                if p.pool is not None:
                    if p.pool not in config.pools:
                        raise DagValidationError(
                            f"Participant '{p.name}' in step '{step.name}' references "
                            f"unknown pool '{p.pool}'."
                        )
                    pool_demand[p.pool] = pool_demand.get(p.pool, 0) + 1
                elif p.service is not None and not step.board.allow_shared_service:
                    if p.service in used_services:
                        raise DagValidationError(
                            f"Step '{step.name}' assigns multiple participants to service "
                            f"'{p.service}'. Use distinct services or set "
                            "board.allow_shared_service=true."
                        )
                    used_services.add(p.service)

            for pool_name, demand in pool_demand.items():
                available = len(config.pools[pool_name].services)
                if demand > available:
                    raise DagValidationError(
                        f"Pool deadlock in step '{step.name}': requires {demand} concurrent "
                        f"services from pool '{pool_name}', which only has {available}."
                    )
            if step.board.standby_pool is not None and step.board.standby_pool not in config.pools:
                raise DagValidationError(
                    f"Step '{step.name}' board.standby_pool references unknown pool "
                    f"'{step.board.standby_pool}'."
                )
            if step.board.dynamic and step.board.max_peers < len(step.participants):
                raise DagValidationError(
                    f"Step '{step.name}' board.max_peers={step.board.max_peers} is smaller than "
                    f"initial participant count ({len(step.participants)})."
                )

        if step.mode == "loop":
            for sub in step.loop_steps:
                if sub.agent_name is not None and sub.agent_name not in config.agents:
                    raise DagValidationError(
                        f"Loop sub-step '{sub.name}' in '{step.name}' references "
                        f"unknown agent '{sub.agent_name}'."
                    )
                if sub.pool is not None and sub.pool not in config.pools:
                    raise DagValidationError(
                        f"Loop sub-step '{sub.name}' in '{step.name}' references "
                        f"unknown pool '{sub.pool}'."
                    )

    in_degree: dict[str, int] = {s.name: len(s.depends_on) for s in config.steps}
    children: dict[str, list[str]] = {s.name: [] for s in config.steps}
    for step in config.steps:
        for dep in step.depends_on:
            children[dep].append(step.name)

    ready = deque([s.name for s in config.steps if in_degree[s.name] == 0])
    order: list[str] = []
    waves: list[list[str]] = []
    while ready:
        wave = list(ready)
        ready.clear()
        waves.append(wave)
        for name in wave:
            order.append(name)
            for child in children[name]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    ready.append(child)

    if len(order) != len(config.steps):
        stuck = sorted(name for name, deg in in_degree.items() if deg > 0)
        raise DagCycleError(f"Dependency cycle detected among steps: {', '.join(stuck)}.")

    ancestors: dict[str, set[str]] = {name: set() for name in order}
    for name in order:
        anc: set[str] = set()
        for dep in steps_by_name[name].depends_on:
            anc.add(dep)
            anc.update(ancestors[dep])
        ancestors[name] = anc

    descendants: dict[str, set[str]] = {name: set() for name in order}
    for name in reversed(order):
        desc: set[str] = set()
        for child in children[name]:
            desc.add(child)
            desc.update(descendants[child])
        descendants[name] = desc

    for name in order:
        step = steps_by_name[name]
        for inp in step.inputs:
            if inp.from_step not in steps_by_name:
                raise DagValidationError(
                    f"Step '{name}' input '{inp.mount_as}' references unknown step "
                    f"'{inp.from_step}'."
                )
            if inp.from_step not in ancestors[name]:
                raise DagIsolationError(
                    f"Isolation violation in step '{name}': input from '{inp.from_step}' "
                    f"is not in transitive depends_on ancestors ({sorted(ancestors[name])}). "
                    "Blind siblings cannot read each other's outputs."
                )
            producer = steps_by_name[inp.from_step]
            if producer.outputs:
                declared = {o.logical_name for o in producer.outputs} | {
                    o.path for o in producer.outputs
                }
                if inp.path not in declared:
                    raise DagValidationError(
                        f"Step '{name}' requests input '{inp.path}' from '{inp.from_step}', "
                        f"which declares outputs {sorted(declared)}."
                    )

        def _check_resume(
            step_name: str,
            target_label: str,
            resume_from: str | None,
            service: str | None,
            pool: str | None,
            agent_ref: AgentRef | None,
        ) -> None:
            if resume_from is None:
                return
            if resume_from not in steps_by_name:
                raise DagValidationError(
                    f"{target_label} resume_from references unknown step '{resume_from}'."
                )
            if resume_from not in ancestors[step_name]:
                raise DagIsolationError(
                    f"Isolation violation in {target_label}: resume_from='{resume_from}' "
                    f"must be an ancestor of '{step_name}'."
                )
            prev = steps_by_name[resume_from]
            spec = (
                agent_ref
                if isinstance(agent_ref, AgentSpec)
                else (config.agents.get(agent_ref) if isinstance(agent_ref, str) else None)
            )
            uses_load_traj = spec is not None and spec.load_trajectory is not None
            if not uses_load_traj:
                curr_svc = service or "main"
                if prev.mode in ("collab", "swarm"):
                    prev_services = {p.service or p.name for p in prev.participants}
                    prev_pools = {p.pool for p in prev.participants if p.pool is not None}
                else:
                    prev_services = {prev.service or "main"}
                    prev_pools = {prev.pool} if prev.pool is not None else set()
                same_pool = pool is not None and pool in prev_pools
                if not same_pool and curr_svc not in prev_services:
                    raise DagValidationError(
                        f"{target_label} sets resume_from='{resume_from}' across different "
                        f"services ({sorted(prev_services)} -> '{curr_svc}'). Run on the same "
                        "service or configure agent.load_trajectory."
                    )

        _check_resume(
            name,
            f"Step '{name}'",
            step.resume_from,
            step.service,
            step.pool,
            step.effective_agent_ref,
        )
        for p in step.participants:
            _check_resume(
                name,
                f"Participant '{p.name}' in step '{name}'",
                p.resume_from,
                p.service,
                p.pool,
                p.agent if p.agent is not None else step.effective_agent_ref,
            )

    service_agents: dict[str, set[str]] = {}
    all_services: set[str] = set()
    for name in order:
        _collect_service_agents(steps_by_name[name], config.pools, service_agents, all_services)
    if not all_services:
        all_services.add("main")

    return StepDagPlan(
        order=order,
        waves=waves,
        steps_by_name=steps_by_name,
        ancestors=ancestors,
        descendants=descendants,
        service_agents=service_agents,
        all_services=all_services,
    )
