"""Outer-plane multi-sandbox workflow schemas and run manifests (Pydantic v2 + TOML)."""

from __future__ import annotations

import tomllib
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flotilla.models.dag import (
    BoardConfig,
    CollabParticipant,
    DagCycleError,
    DagIsolationError,
    DagValidationError,
    ExecutionConfig,
    FlotillaStepConfig,
    FlotillaTaskConfig,
    PoolConfig,
    StepJoinConfig,
    StepOutput,
    StepRetryConfig,
    strip_none,
)
from flotilla.models.roles import RoleSpec


class AssetMount(BaseModel):
    """Maps a host file or directory (assets/, rubrics, fixtures) into sandbox environments."""

    model_config = ConfigDict(extra="forbid")

    source: Path = Field(description="Local host file or directory to bundle into the task.")
    target: str = Field(description="Path inside container(s), e.g. '/workspace/assets'.")
    read_only: bool = True


class ServiceSpec(BaseModel):
    """Declarative container service inside a multi-container Harbor environment."""

    model_config = ConfigDict(extra="forbid")

    image: str | None = Field(
        default=None,
        description="Docker image (inherits EnvironmentSpec.docker_image if omitted).",
    )
    dockerfile: Path | None = Field(
        default=None,
        description="Optional service-specific Dockerfile.",
    )
    command: list[str] | str | None = None
    cpus: int | float | None = None
    memory_mb: int | None = None
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str | None = None


class EnvironmentSpec(BaseModel):
    """Environment specification supporting zero-Dockerfile prompts-only DAGs and custom Dockerfiles."""

    model_config = ConfigDict(extra="forbid")

    docker_image: str | None = Field(
        default="python:3.12-slim",
        description="Base image for prompts-only workflows (no Dockerfile required).",
    )
    dockerfile: Path | None = Field(
        default=None,
        description="Optional custom Dockerfile (copied into compiled environment/Dockerfile).",
    )
    context_dir: Path | None = Field(
        default=None,
        description="Optional build context directory copied into compiled environment/.",
    )
    compose_file: Path | None = Field(
        default=None,
        description="Optional pre-existing docker-compose.yaml.",
    )
    provider: str = Field(
        default="docker",
        description="Harbor environment type (docker, modal, daytona, podman, ...).",
    )
    cpus: int | float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int | None = None
    network_mode: str = "public"
    allowed_hosts: list[str] | None = None
    workdir: str = "/workspace"
    env: dict[str, str] = Field(default_factory=dict)
    assets: list[AssetMount] = Field(default_factory=list)
    services: dict[str, ServiceSpec] = Field(
        default_factory=dict,
        description="Optional multi-container service definitions compiled to docker-compose.yaml.",
    )


class VerifierSpec(BaseModel):
    """Optional verifier configuration. Omitted in production execution; attached for evals."""

    model_config = ConfigDict(extra="forbid")

    script: Path | None = Field(default=None, description="Path to a Harbor test.sh script.")
    inline_script: str | None = Field(
        default=None,
        description="Inline bash script written to tests/test.sh during compilation/promotion.",
    )
    required_artifacts: list[str] = Field(
        default_factory=list,
        description="Artifact paths that must exist for an auto-generated verifier to pass.",
    )
    json_schemas: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Mapping of artifact path -> JSON Schema checked by an auto-generated verifier.",
    )
    timeout_sec: float = Field(default=600.0, gt=0)
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_verifier_source(self) -> VerifierSpec:
        if self.script is not None and self.inline_script is not None:
            raise ValueError("VerifierSpec cannot set both 'script' and 'inline_script'.")
        return self


class StageInput(BaseModel):
    """Host-staged read-only handoff from an upstream outer stage into a downstream sandbox."""

    model_config = ConfigDict(extra="forbid")

    from_stage: str = Field(description="Ancestor outer stage name.")
    artifact: str = Field(
        default="*",
        description="Specific artifact filename/subpath or '*' to mount the entire stage output dir.",
    )
    mount_as: str = Field(
        description="Container path where upstream artifacts are mounted read-only.",
    )
    read_only: bool = True
    required: bool = True


class ShardItem(BaseModel):
    """One unit of work fanned out by a MapStage or batched by a PodMapStage."""

    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str | None = None
    prompt_file: Path | None = None
    role: str | None = None
    files: dict[str, str] = Field(
        default_factory=dict,
        description="Extra inline files {container_path: text_content} injected into this shard only.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class _BaseStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    inputs: list[StageInput] = Field(default_factory=list)
    outputs: list[StepOutput] = Field(default_factory=list)
    environment: EnvironmentSpec | None = Field(
        default=None,
        description="Optional per-stage environment override (inherits workflow environment).",
    )
    retry: StepRetryConfig = Field(default_factory=StepRetryConfig)
    join: StepJoinConfig = Field(default_factory=StepJoinConfig)


class TrialStage(_BaseStage):
    """Single Harbor sandbox stage (either one agent prompt or an inner `FlotillaTaskConfig` DAG)."""

    kind: Literal["trial"] = "trial"
    role: str | None = None
    prompt: str | None = None
    prompt_file: Path | None = None
    inner_steps: list[FlotillaStepConfig] = Field(default_factory=list)
    inner_pools: dict[str, PoolConfig] = Field(default_factory=dict)
    load_trajectory_from: str | None = Field(
        default=None,
        description="Optional ancestor stage name whose ATIF trajectory is loaded into this sandbox.",
    )

    @model_validator(mode="after")
    def _validate_content(self) -> TrialStage:
        if not self.inner_steps and self.prompt is None and self.prompt_file is None:
            raise ValueError(
                f"TrialStage '{self.name}' requires 'prompt', 'prompt_file', or 'inner_steps'."
            )
        return self


class MapStage(_BaseStage):
    """Fan-out N completely isolated Harbor sandboxes (blind wave, multi-model, or sharded map)."""

    kind: Literal["map"] = "map"
    items: list[ShardItem] = Field(min_length=1)
    default_role: str | None = None
    n_concurrent: int | None = Field(default=None, ge=1)
    min_succeeded: int | None = Field(
        default=None,
        ge=1,
        description="Stage-level quorum across mapped items (defaults to all items).",
    )

    @model_validator(mode="after")
    def _validate_min_succeeded(self) -> MapStage:
        if self.min_succeeded is not None and self.min_succeeded > len(self.items):
            raise ValueError(
                f"MapStage '{self.name}' min_succeeded={self.min_succeeded} exceeds "
                f"{len(self.items)} items."
            )
        return self


class PodMapStage(_BaseStage):
    """Fan-out M small multi-container pods (e.g. 2-container debate pods) with optional batching.

    Each pod runs an inner `FlotillaTaskConfig` DAG (e.g. blind check A || blind check B -> collab
    debate) and can optionally process `shards_per_pod` shards sequentially with `resume_from`
    to keep prompt caches warm and cut cold-container setup overhead.
    """

    kind: Literal["pod_map"] = "pod_map"
    items: list[ShardItem] = Field(min_length=1)
    shards_per_pod: int = Field(
        default=1,
        ge=1,
        description="Number of shards batched sequentially into one warm pod.",
    )
    participant_roles: list[str] = Field(
        min_length=2,
        description="Role names assigned to the peer containers inside each pod.",
    )
    blind_wave: bool = Field(
        default=True,
        description="Run isolated blind analysis steps before opening the pod's collab debate room.",
    )
    debate_prompt: str = Field(
        default=(
            "Review your partner's independent findings, challenge weak claims, and agree on "
            "a consolidated JSON report."
        ),
    )
    board: BoardConfig = Field(default_factory=BoardConfig)
    n_concurrent: int | None = Field(default=None, ge=1)
    min_succeeded: int | None = Field(default=None, ge=1)


class SwarmStage(_BaseStage):
    """Pure peer swarm: N containers talking freely over a scoped CollabBridge room (no DAG edges)."""

    kind: Literal["swarm"] = "swarm"
    participants: list[CollabParticipant] = Field(min_length=2)
    board: BoardConfig = Field(default_factory=BoardConfig)
    shared_prompt: str | None = Field(
        default=None,
        description="Default objective prepended to every peer's prompt.",
    )


class CommandStage(_BaseStage):
    """Deterministic host (or container) command step between sandboxes — zero LLM tokens."""

    kind: Literal["command"] = "command"
    command: str
    cwd: Path | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_sec: float = Field(default=300.0, gt=0)


class LoopStage(_BaseStage):
    """Bounded iterative loop across inner stages (e.g. critique-revise / red-team vs blue-team)."""

    kind: Literal["loop"] = "loop"
    stages: list[TrialStage | MapStage | SwarmStage | CommandStage] = Field(min_length=1)
    max_iterations: int = Field(default=3, ge=1)
    stop_command: str | None = Field(
        default=None,
        description="Host command executed after each iteration; exit 0 stops the loop early.",
    )
    carry_artifacts: bool = Field(
        default=True,
        description="Feed iteration k outputs into iteration k+1 as read-only inputs.",
    )


StageSpec = Annotated[
    TrialStage | MapStage | PodMapStage | SwarmStage | CommandStage | LoopStage,
    Field(discriminator="kind"),
]


class WorkflowSpec(BaseModel):
    """Top-level Flotilla multi-sandbox workflow specification (Pydantic v2 + TOML)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    stages: list[StageSpec] = Field(min_length=1)
    verifier: VerifierSpec | None = Field(
        default=None,
        description="None = production execution mode (verifier skipped). Attach via `flotilla promote` for evals.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def model_validate_toml(cls, text: str) -> WorkflowSpec:
        return cls.model_validate(tomllib.loads(text))

    @classmethod
    def from_toml_file(cls, path: Path | str) -> WorkflowSpec:
        return cls.model_validate_toml(Path(path).read_text(encoding="utf-8"))

    def model_dump_toml(self) -> str:
        raw = self.model_dump(mode="json", exclude_none=True)
        return tomli_w.dumps(strip_none(raw))

    def validate_workflow(self) -> WorkflowPlan:
        return validate_workflow(self)


class WorkflowPlan(BaseModel):
    """Validated topological plan for an outer-plane `WorkflowSpec`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    order: list[str]
    waves: list[list[str]]
    stages_by_name: dict[str, StageSpec]
    ancestors: dict[str, set[str]]


def _validate_stage_roles(stage: StageSpec, roles: dict[str, RoleSpec]) -> None:
    if isinstance(stage, TrialStage):
        if stage.role is not None and stage.role not in roles:
            raise DagValidationError(
                f"Stage '{stage.name}' references unknown role '{stage.role}'."
            )
        if stage.inner_steps:
            inner_cfg = FlotillaTaskConfig(
                roles=roles,
                pools=stage.inner_pools,
                steps=stage.inner_steps,
            )
            inner_cfg.plan()
    elif isinstance(stage, MapStage):
        if stage.default_role is not None and stage.default_role not in roles:
            raise DagValidationError(
                f"MapStage '{stage.name}' default_role '{stage.default_role}' not in roles."
            )
        for item in stage.items:
            if item.role is not None and item.role not in roles:
                raise DagValidationError(
                    f"MapStage '{stage.name}' item '{item.id}' references unknown role '{item.role}'."
                )
    elif isinstance(stage, PodMapStage):
        for role_name in stage.participant_roles:
            if role_name not in roles:
                raise DagValidationError(
                    f"PodMapStage '{stage.name}' references unknown role '{role_name}'."
                )
    elif isinstance(stage, SwarmStage):
        for p in stage.participants:
            if p.role is not None and p.role not in roles:
                raise DagValidationError(
                    f"SwarmStage '{stage.name}' participant '{p.name}' references unknown role '{p.role}'."
                )
    elif isinstance(stage, LoopStage):
        for sub in stage.stages:
            _validate_stage_roles(sub, roles)


def validate_workflow(spec: WorkflowSpec) -> WorkflowPlan:
    """Validate outer-stage DAG acyclicity, isolation, roles, and inner DAGs."""
    stages_by_name: dict[str, StageSpec] = {}
    for stage in spec.stages:
        if stage.name in stages_by_name:
            raise DagValidationError(f"Duplicate stage name '{stage.name}'.")
        stages_by_name[stage.name] = stage

    in_degree: dict[str, int] = {}
    children: dict[str, list[str]] = {s.name: [] for s in spec.stages}

    for stage in spec.stages:
        _validate_stage_roles(stage, spec.roles)
        in_degree[stage.name] = len(stage.depends_on)
        for dep in stage.depends_on:
            if dep == stage.name:
                raise DagCycleError(f"Stage '{stage.name}' cannot depend on itself.")
            if dep not in stages_by_name:
                raise DagValidationError(f"Stage '{stage.name}' depends_on unknown stage '{dep}'.")
            children[dep].append(stage.name)

        if stage.join.mode == "quorum":
            if not stage.depends_on:
                raise DagValidationError(
                    f"Stage '{stage.name}' uses join.mode='quorum' without depends_on."
                )
            assert stage.join.min_succeeded is not None
            if stage.join.min_succeeded > len(stage.depends_on):
                raise DagValidationError(
                    f"Stage '{stage.name}' min_succeeded={stage.join.min_succeeded} exceeds "
                    f"{len(stage.depends_on)} dependencies."
                )

    ready = deque([s.name for s in spec.stages if in_degree[s.name] == 0])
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

    if len(order) != len(spec.stages):
        stuck = sorted(name for name, deg in in_degree.items() if deg > 0)
        raise DagCycleError(f"Cycle detected among workflow stages: {', '.join(stuck)}.")

    ancestors: dict[str, set[str]] = {name: set() for name in order}
    for name in order:
        anc: set[str] = set()
        for dep in stages_by_name[name].depends_on:
            anc.add(dep)
            anc.update(ancestors[dep])
        ancestors[name] = anc

    for name in order:
        stage = stages_by_name[name]
        for inp in stage.inputs:
            if inp.from_stage not in stages_by_name:
                raise DagValidationError(
                    f"Stage '{name}' input references unknown stage '{inp.from_stage}'."
                )
            if inp.from_stage not in ancestors[name]:
                raise DagIsolationError(
                    f"Isolation violation in stage '{name}': input from '{inp.from_stage}' "
                    f"is not in transitive depends_on ancestors ({sorted(ancestors[name])})."
                )
        if (
            isinstance(stage, TrialStage)
            and stage.load_trajectory_from is not None
            and stage.load_trajectory_from not in ancestors[name]
        ):
            raise DagIsolationError(
                f"Isolation violation in stage '{name}': load_trajectory_from="
                f"'{stage.load_trajectory_from}' is not an ancestor stage."
            )

    return WorkflowPlan(
        order=order,
        waves=waves,
        stages_by_name=stages_by_name,
        ancestors=ancestors,
    )


class ModelUsageRecord(BaseModel):
    """Aggregated token and USD cost accounting for one model across steps/stages."""

    n_input_tokens: int = 0
    n_cache_tokens: int = 0
    n_output_tokens: int = 0
    cost_usd: float = 0.0


class StageRunRecord(BaseModel):
    """Provenance record for one executed stage inside a `WorkflowRunManifest`."""

    stage_name: str
    kind: str
    status: Literal["succeeded", "failed", "skipped"]
    started_at: datetime
    finished_at: datetime
    artifacts_dir: str | None = None
    collected_outputs: dict[str, str] = Field(default_factory=dict)
    trajectory_paths: list[str] = Field(default_factory=list)
    model_usage: dict[str, ModelUsageRecord] = Field(default_factory=dict)
    cost_usd: float = 0.0
    error: str | None = None
    sub_records: list[dict[str, Any]] = Field(default_factory=list)


class WorkflowRunManifest(BaseModel):
    """Frozen provenance manifest written after every production run (`run-manifest.json`).

    Consumed directly by `flotilla promote` to turn any production run into a Harbor eval task.
    """

    schema_version: Literal[1] = 1
    run_id: str
    workflow_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_dir: str
    compiled_dir: str
    verifier_skipped: bool = True
    spec: WorkflowSpec
    stages: dict[str, StageRunRecord] = Field(default_factory=dict)
    model_usage: dict[str, ModelUsageRecord] = Field(default_factory=dict)
    total_cost_usd: float = 0.0
    status: Literal["succeeded", "failed", "partial"] = "succeeded"

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> WorkflowRunManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
