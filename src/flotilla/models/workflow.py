"""GitHub-Actions-style declarative workflow schema (`[jobs.<id>]`, `needs`, `matrix`, `uses`, `swarm`).

One flat job graph replaces nested stage/step hierarchies:
- Each `[jobs.<id>]` runs in an isolated Harbor sandbox (or multi-container swarm/pod).
- `needs = [...]` defines the DAG; jobs run in parallel by default.
- `matrix = { key = [...] }` fans out a job across isolated sandboxes (map / fanout).
- `uses = "./path/to/harbor-task"` runs any regular Harbor task directory directly.
- `steps = [...]` runs sequential shell (`run`) or agent (`prompt`) steps inside one sandbox.
- `[jobs.<id>.swarm]` runs N peer containers talking freely over `CollabBridge`.
- `inputs = { "/inputs/x" = "upstream_job:artifact" }` stages upstream outputs read-only at runtime.
"""

from __future__ import annotations

import itertools
import re
import tomllib
from collections import deque
from pathlib import Path
from typing import Any

import tomli_w
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
from flotilla.models.roles import RoleSpec
from flotilla.models.run import EnvironmentSpec, VerifierSpec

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
    role: str | None = Field(default=None, description="Optional role override for this step.")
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
    """Pure peer swarm configuration embedded in `[jobs.<id>.swarm]`."""

    model_config = ConfigDict(extra="forbid")

    prompt: str | None = Field(default=None, description="Shared objective for all peers.")
    peers: list[CollabParticipant] = Field(min_length=2)
    board: BoardConfig = Field(default_factory=BoardConfig)
    blind_wave: bool = Field(
        default=False,
        description="If true, run each peer blind first before opening the collab room.",
    )
    debate_prompt: str | None = Field(
        default=None,
        description="Prompt used when opening the collab room after `blind_wave=True`.",
    )


class JobSpec(BaseModel):
    """One job in a GitHub-Actions-style Flotilla workflow (`[jobs.<id>]`)."""

    model_config = ConfigDict(extra="forbid")

    needs: list[str] = Field(
        default_factory=list,
        description="Upstream job IDs that must finish before this job runs.",
    )
    uses: Path | None = Field(
        default=None,
        description="Run an existing Harbor task directory (or Flotilla task.toml) directly.",
    )
    prompt: str | None = Field(default=None, description="Single agent prompt for this job.")
    prompt_file: Path | None = None
    run: str | None = Field(
        default=None,
        description="Single deterministic shell command on the host (0 LLM tokens).",
    )
    steps: list[JobStep] = Field(
        default_factory=list,
        description="Sequential steps inside this job's sandbox (mix shell `run` and agent `prompt`).",
    )
    swarm: JobSwarmConfig | None = Field(
        default=None,
        description="Run this job as a peer swarm of isolated containers talking via `collab`.",
    )
    role: str | None = Field(default=None, description="Role key from `[roles.<name>]`.")
    image: str | None = Field(
        default=None,
        description="Shorthand container image override for this job.",
    )
    environment: EnvironmentSpec | None = None
    matrix: dict[str, list[Any]] = Field(
        default_factory=dict,
        description="Fan-out axes (Cartesian product), e.g. `{ shard = ['a', 'b'] }`.",
    )
    shards_per_pod: int = Field(
        default=1,
        ge=1,
        description="When combining `matrix` + `swarm`, batch K matrix items per warm pod.",
    )
    max_parallel: int | None = Field(default=None, ge=1)
    min_succeeded: int | None = Field(
        default=None,
        ge=1,
        description="Matrix quorum: minimum matrix items that must succeed.",
    )
    inputs: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Read-only inputs staged at runtime: `{ '/inputs/map.md': 'scout:map.md' }` "
            "or `{ '/inputs/all': 'analyze:*' }`."
        ),
    )
    outputs: list[str | StepOutput] = Field(
        default_factory=list,
        description="Container paths collected after the job finishes (e.g. `['/outputs/out.json']`).",
    )
    retry: StepRetryConfig = Field(default_factory=StepRetryConfig)
    join: StepJoinConfig = Field(default_factory=StepJoinConfig)
    verify: bool | None = Field(
        default=None,
        description="Override verifier behavior for this job (None inherits workflow default).",
    )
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
        return self

    def normalized_outputs(self) -> list[StepOutput]:
        result: list[StepOutput] = []
        for item in self.outputs:
            if isinstance(item, StepOutput):
                result.append(item)
            else:
                result.append(StepOutput(path=item, required=True))
        return result


class WorkflowPlan(BaseModel):
    """Validated topological execution plan for a GitHub-Actions-style `Workflow`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    order: list[str]
    waves: list[list[str]]
    ancestors: dict[str, set[str]]


class Workflow(BaseModel):
    """GitHub-Actions-style multi-agent workflow (`workflow.toml` or typed Python)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    on: list[str] = Field(
        default_factory=lambda: ["manual"],
        description="Declarative trigger metadata (e.g. manual, schedule, webhook, pr).",
    )
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    jobs: dict[str, JobSpec] = Field(min_length=1)
    verifier: VerifierSpec | None = Field(
        default=None,
        description="None = production execution mode (verifier skipped). Attach for evals.",
    )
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
        """Load a Workflow from `.yml`/`.yaml` or `.toml`."""
        p = Path(path)
        if p.suffix.lower() in {".yml", ".yaml"}:
            return cls.from_yaml_file(p)
        return cls.from_toml_file(p)

    def model_dump_yaml(self) -> str:
        raw = strip_none(self.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
        # Always keep name + jobs visible even if defaults match
        ordered: dict[str, Any] = {"name": self.name}
        if "on" in raw:
            ordered["on"] = raw.pop("on")
        for key in (
            "description",
            "environment",
            "execution",
            "roles",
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
    """Parse `'job_id:artifact'` (or `'job_id'` -> `('job_id', '*')`)."""
    if ":" in ref:
        job_id, artifact = ref.split(":", 1)
        return job_id.strip(), artifact.strip() or "*"
    return ref.strip(), "*"


def validate_workflow(wf: Workflow) -> WorkflowPlan:
    """Validate job DAG acyclicity, strict ancestor input isolation, roles, matrices, and quorum."""
    in_degree: dict[str, int] = {}
    children: dict[str, list[str]] = {jid: [] for jid in wf.jobs}

    for jid, job in wf.jobs.items():
        if job.role is not None and job.role not in wf.roles:
            raise DagValidationError(f"Job '{jid}' references unknown role '{job.role}'.")
        for step in job.steps:
            if step.role is not None and step.role not in wf.roles:
                raise DagValidationError(
                    f"Step in job '{jid}' references unknown role '{step.role}'."
                )
        if job.swarm is not None:
            for p in job.swarm.peers:
                if p.role is not None and p.role not in wf.roles:
                    raise DagValidationError(
                        f"Swarm peer '{p.name}' in job '{jid}' references unknown role '{p.role}'."
                    )

        combos = expand_matrix(job.matrix)
        if job.min_succeeded is not None and job.min_succeeded > len(combos):
            raise DagValidationError(
                f"Job '{jid}' min_succeeded={job.min_succeeded} exceeds {len(combos)} matrix items."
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

    # Strict isolation: inputs MUST come from transitive `needs` ancestors (or be an existing local path)
    for jid in order:
        job = wf.jobs[jid]
        for mount_as, ref in job.inputs.items():
            # Allow explicit local paths prefixed with `file:`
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
