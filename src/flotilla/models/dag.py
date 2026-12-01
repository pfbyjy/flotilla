"""Pydantic v2 schema and static validator for Flotilla DAG and pure-swarm task.toml files."""

from __future__ import annotations

import re
import tomllib
from collections import deque
from pathlib import Path
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from flotilla.models.roles import AgentOverride, RoleSpec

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
    """Host file or inline text staged specifically into one step's container before execution.

    Avoids baking check rubrics or step-only secrets into shared Docker images.
    """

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
    role: str | None = Field(
        default=None,
        description="Role key from [roles.<name>] enabling heterogeneous models per participant.",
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
    mount_path: str = Field(
        default="/run/flotilla/board",
        description="Room directory inside participant containers.",
    )
    cli_path: str = Field(
        default="/usr/local/bin/collab",
        description="Path where Flotilla injects the standalone collab CLI binary.",
    )
    max_rounds: int = Field(default=12, ge=1)
    quiescence_sec: float = Field(default=30.0, gt=0.0)
    poll_interval_sec: float = Field(default=0.5, gt=0.0)
    stop_when: Literal["leader_done", "all_done", "quiescence", "max_rounds"] = "all_done"
    inject_cli: bool = Field(
        default=True,
        description="Automatically inject the standalone collab CLI so Dockerfiles stay clean.",
    )
    allow_shared_service: bool = Field(
        default=False,
        description="Allow multiple participants to execute in the same container service.",
    )


class PoolConfig(BaseModel):
    """Named pool of identical warm services leased dynamically to steps."""

    model_config = ConfigDict(extra="forbid")

    services: list[str] = Field(min_length=1)
    reset_paths: list[str] = Field(
        default_factory=list,
        description="Paths wiped before a leased pool service is reused by a non-resuming step.",
    )


class ExecutionConfig(BaseModel):
    """Concurrency, stagger, setup-throttling, and verifier policy for a DAG or workflow."""

    model_config = ConfigDict(extra="forbid")

    max_parallel_steps: int | None = Field(
        default=None,
        ge=1,
        description="Max simultaneously executing DAG steps inside one trial.",
    )
    max_parallel_setup: int = Field(
        default=4,
        ge=1,
        description="Max concurrent per-container agent CLI installations during _prepare().",
    )
    n_concurrent_trials: int = Field(
        default=4,
        ge=1,
        description="Max concurrent sandboxes in outer-plane multi-sandbox jobs.",
    )
    per_provider_concurrency: dict[str, int] = Field(
        default_factory=dict,
        description="Per-provider caps, e.g. {'openai': 8, 'anthropic': 6, 'google': 6}.",
    )
    setup_stagger_ms: int = Field(default=0, ge=0)
    step_stagger_ms: int = Field(default=0, ge=0)
    agent_tools_cache_dir: str | None = Field(
        default=None,
        description="Optional container mount path containing pre-baked agent CLI binaries.",
    )
    disable_verifier: bool = Field(
        default=True,
        description="Skip verification by default to run Harbor as an execution environment.",
    )

    @field_validator("per_provider_concurrency")
    @classmethod
    def _validate_provider_caps(cls, v: dict[str, int]) -> dict[str, int]:
        for provider, cap in v.items():
            if cap < 1:
                raise ValueError(f"Provider '{provider}' concurrency cap must be >= 1, got {cap}.")
        return v


class FlotillaStepConfig(BaseModel):
    """One node in a `task.toml` `[[steps]]` DAG (or pure peer swarm room)."""

    model_config = ConfigDict(extra="ignore")

    name: str
    mode: Literal["agent", "collab", "swarm", "command", "loop"] = "agent"
    description: str | None = None
    service: str | None = None
    pool: str | None = None
    role: str | None = None
    agent_override: AgentOverride | None = None
    depends_on: list[str] = Field(default_factory=list)
    resume_from: str | None = None
    prompt: str | None = Field(
        default=None,
        description="Inline prompt text (enables prompts-only DAGs without separate files).",
    )
    prompt_file: str | None = None
    command: str | None = Field(
        default=None,
        description="Shell command executed when mode='command' (0 LLM tokens).",
    )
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
    loop_steps: list[FlotillaStepConfig] = Field(
        default_factory=list,
        description="Ordered sub-steps repeated when mode='loop' (keeps outer DAG acyclic).",
    )
    max_iterations: int = Field(default=3, ge=1)
    stop_command: str | None = Field(
        default=None,
        description="Optional command checked after each loop iteration; exit 0 stops the loop.",
    )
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
        if self.mode == "command" and not self.command:
            raise ValueError(f"Step '{self.name}' with mode='command' requires 'command'.")
        if self.mode in ("collab", "swarm") and len(self.participants) < 2:
            raise ValueError(
                f"Step '{self.name}' with mode='{self.mode}' requires at least 2 participants."
            )
        if self.mode == "loop" and not self.loop_steps:
            raise ValueError(
                f"Step '{self.name}' with mode='loop' requires non-empty 'loop_steps'."
            )
        return self


FlotillaStepConfig.model_rebuild()


class TaskEnvironmentSection(BaseModel):
    """Subset of Harbor `[environment]` parsed alongside Flotilla extensions in `task.toml`."""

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
    """Subset of Harbor `[agent]` parsed alongside Flotilla extensions in `task.toml`."""

    model_config = ConfigDict(extra="allow")

    timeout_sec: float = 600.0
    setup_timeout_sec: float | None = None
    user: str | int | None = None


class TaskVerifierSection(BaseModel):
    """Subset of Harbor `[verifier]` parsed alongside Flotilla extensions in `task.toml`."""

    model_config = ConfigDict(extra="allow")

    timeout_sec: float = 600.0
    disable: bool = True


class FlotillaTaskConfig(BaseModel):
    """Harbor-compatible `task.toml` model extended with Flotilla DAG, roles, pools, and swarm specs.

    Stock Harbor reads this exact `task.toml` cleanly because Harbor's `TaskConfig` ignores
    unknown top-level and per-step keys, while Flotilla validates every extension strictly.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.4"
    metadata: dict[str, Any] = Field(default_factory=dict)
    environment: TaskEnvironmentSection = Field(default_factory=TaskEnvironmentSection)
    agent: TaskAgentSection = Field(default_factory=TaskAgentSection)
    verifier: TaskVerifierSection = Field(default_factory=TaskVerifierSection)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    pools: dict[str, PoolConfig] = Field(default_factory=dict)
    steps: list[FlotillaStepConfig] = Field(default_factory=list)

    @classmethod
    def model_validate_toml(cls, text: str) -> FlotillaTaskConfig:
        data = tomllib.loads(text)
        return cls.model_validate(data)

    @classmethod
    def from_toml_file(cls, path: Path | str) -> FlotillaTaskConfig:
        return cls.model_validate_toml(Path(path).read_text(encoding="utf-8"))

    def model_dump_toml(self) -> str:
        raw = self.model_dump(mode="json", exclude_none=True)
        return tomli_w.dumps(strip_none(raw))

    def has_dag_features(self) -> bool:
        """True when this task uses any Flotilla DAG, isolation, role, or swarm primitive."""
        if self.roles or self.pools:
            return True
        if self.execution.max_parallel_steps is not None or self.execution.per_provider_concurrency:
            return True
        for step in self.steps:
            if (
                step.mode != "agent"
                or step.depends_on
                or step.service is not None
                or step.pool is not None
                or step.role is not None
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
    service_roles: dict[str, set[str]]
    all_services: set[str]

    def can_reach_quorum(
        self,
        step_name: str,
        *,
        succeeded: set[str],
        failed: set[str],
    ) -> bool:
        """Return True if `step_name` can still satisfy its join policy given current failures."""
        step = self.steps_by_name[step_name]
        deps = step.depends_on
        if not deps:
            return True
        if step.join.mode == "all":
            return not any(d in failed for d in deps)
        # Quorum mode: check if (remaining non-failed deps) >= min_succeeded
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
        """Return True once all upstream dependencies are terminal and join condition holds."""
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


def _collect_service_roles(
    step: FlotillaStepConfig,
    pools: dict[str, PoolConfig],
    service_roles: dict[str, set[str]],
    all_services: set[str],
) -> None:
    def _record(service: str | None, pool: str | None, role: str | None) -> None:
        role_key = role or "__default__"
        if pool is not None:
            for svc in pools[pool].services:
                all_services.add(svc)
                service_roles.setdefault(svc, set()).add(role_key)
        else:
            svc = service or "main"
            all_services.add(svc)
            service_roles.setdefault(svc, set()).add(role_key)

    if step.mode == "agent":
        _record(step.service, step.pool, step.role)
    elif step.mode in ("collab", "swarm"):
        for participant in step.participants:
            _record(participant.service, participant.pool, participant.role or step.role)
    elif step.mode == "command":
        svc = step.service or "main"
        if step.pool is not None:
            all_services.update(pools[step.pool].services)
        else:
            all_services.add(svc)
    elif step.mode == "loop":
        for sub in step.loop_steps:
            _collect_service_roles(sub, pools, service_roles, all_services)


def validate_step_dag(config: FlotillaTaskConfig) -> StepDagPlan:
    """Validate DAG acyclicity, isolation, roles, pools, resumes, and join policies."""
    steps_by_name: dict[str, FlotillaStepConfig] = {}
    for step in config.steps:
        if step.name in steps_by_name:
            raise DagValidationError(f"Duplicate step name '{step.name}'.")
        steps_by_name[step.name] = step

    # 1. Validate references (depends_on, roles, pools, participants, join)
    for step in config.steps:
        for dep in step.depends_on:
            if dep == step.name:
                raise DagCycleError(f"Step '{step.name}' cannot depend on itself.")
            if dep not in steps_by_name:
                raise DagValidationError(f"Step '{step.name}' depends_on unknown step '{dep}'.")

        if step.role is not None and step.role not in config.roles:
            raise DagValidationError(f"Step '{step.name}' references unknown role '{step.role}'.")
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
                if p.role is not None and p.role not in config.roles:
                    raise DagValidationError(
                        f"Participant '{p.name}' in step '{step.name}' references "
                        f"unknown role '{p.role}'."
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
                            f"board.allow_shared_service=true."
                        )
                    used_services.add(p.service)

            for pool_name, demand in pool_demand.items():
                available = len(config.pools[pool_name].services)
                if demand > available:
                    raise DagValidationError(
                        f"Pool deadlock in step '{step.name}': requires {demand} concurrent "
                        f"services from pool '{pool_name}', which only has {available}."
                    )

        if step.mode == "loop":
            for sub in step.loop_steps:
                if sub.role is not None and sub.role not in config.roles:
                    raise DagValidationError(
                        f"Loop sub-step '{sub.name}' in '{step.name}' references "
                        f"unknown role '{sub.role}'."
                    )
                if sub.pool is not None and sub.pool not in config.pools:
                    raise DagValidationError(
                        f"Loop sub-step '{sub.name}' in '{step.name}' references "
                        f"unknown pool '{sub.pool}'."
                    )

    # 2. Topological sort (Kahn's algorithm) + wave layering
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

    # 3. Transitive ancestors & descendants
    ancestors: dict[str, set[str]] = {name: set() for name in order}
    for name in order:
        step = steps_by_name[name]
        anc: set[str] = set()
        for dep in step.depends_on:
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

    # 4. Strict isolation checks (from_step MUST be a strict ancestor!) + resume_from checks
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
                    f"Blind siblings cannot read each other's outputs."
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
            role_name: str | None,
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
            role = config.roles.get(role_name) if role_name else None
            uses_load_traj = role is not None and role.load_trajectory is not None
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
                        f"service or configure role.load_trajectory."
                    )

        _check_resume(name, f"Step '{name}'", step.resume_from, step.service, step.pool, step.role)
        for p in step.participants:
            _check_resume(
                name,
                f"Participant '{p.name}' in step '{name}'",
                p.resume_from,
                p.service,
                p.pool,
                p.role or step.role,
            )

    # 5. Compute per-service agent/role installation map
    service_roles: dict[str, set[str]] = {}
    all_services: set[str] = set()
    for name in order:
        _collect_service_roles(steps_by_name[name], config.pools, service_roles, all_services)
    if not all_services:
        all_services.add("main")

    return StepDagPlan(
        order=order,
        waves=waves,
        steps_by_name=steps_by_name,
        ancestors=ancestors,
        descendants=descendants,
        service_roles=service_roles,
        all_services=all_services,
    )
