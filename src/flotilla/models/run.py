"""Core Pydantic models for environments, verifiers, and production run manifests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from harbor.models.environment_type import EnvironmentType
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelUsageRecord(BaseModel):
    """Aggregated token and USD cost accounting for one model."""

    n_input_tokens: int = 0
    n_cache_tokens: int = 0
    n_output_tokens: int = 0
    cost_usd: float = 0.0


class AssetMount(BaseModel):
    """Maps a host file or directory into sandbox containers."""

    model_config = ConfigDict(extra="forbid")

    source: Path = Field(description="Local host file or directory to mount/upload.")
    target: str = Field(
        description="Destination path inside container(s), e.g. '/workspace/assets'."
    )
    read_only: bool = True


class ServiceSpec(BaseModel):
    """Declarative container service for multi-container pods and pure swarms."""

    model_config = ConfigDict(extra="forbid")

    image: str | None = None
    dockerfile: Path | None = None
    command: list[str] | str | None = None
    cpus: int | float | None = None
    memory_mb: int | None = None
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str | None = None


class EnvironmentSpec(BaseModel):
    """Environment spec supporting zero-Dockerfile images, custom Dockerfiles, and assets."""

    model_config = ConfigDict(extra="forbid")

    docker_image: str | None = Field(
        default="python:3.12-slim",
        description="Base image for prompts-only runs (no Dockerfile required).",
    )
    dockerfile: Path | None = None
    inline_dockerfile: str | None = Field(
        default=None,
        description="Optional inline Dockerfile source compiled into `environment/Dockerfile` (cached by Modal/Docker).",
    )
    context_dir: Path | None = None
    compose_file: Path | None = None
    provider: str = Field(
        default="docker",
        description="Harbor environment backend (docker, modal, daytona, podman, ...).",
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
    services: dict[str, ServiceSpec] = Field(default_factory=dict)

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, v: str) -> str:
        valid = {e.value for e in EnvironmentType}
        if v not in valid:
            raise ValueError(
                f"Unknown Harbor environment provider '{v}'. Valid examples: docker, modal, daytona, podman."
            )
        return v

    def resolve_paths(self, base_dir: Path | None) -> EnvironmentSpec:
        """Resolve relative Dockerfile, context, compose, and asset paths against `base_dir`."""
        if base_dir is None:
            return self

        def _abs(p: Path | None) -> Path | None:
            if p is None or p.is_absolute():
                return p
            return (base_dir / p).resolve()

        resolved_assets = [
            a.model_copy(update={"source": _abs(a.source) or a.source}) for a in self.assets
        ]
        resolved_services = {
            k: v.model_copy(update={"dockerfile": _abs(v.dockerfile)})
            for k, v in self.services.items()
        }
        return self.model_copy(
            update={
                "dockerfile": _abs(self.dockerfile),
                "context_dir": _abs(self.context_dir),
                "compose_file": _abs(self.compose_file),
                "assets": resolved_assets,
                "services": resolved_services,
            }
        )

    def to_service_spec(self) -> ServiceSpec:
        """Convert this single-container EnvironmentSpec into a Compose ServiceSpec."""
        return ServiceSpec(
            image=None if self.dockerfile is not None else self.docker_image,
            dockerfile=self.dockerfile,
            cpus=self.cpus,
            memory_mb=self.memory_mb,
            env=dict(self.env),
            workdir=self.workdir,
        )


EnvRef = str | EnvironmentSpec


class VerifierSpec(BaseModel):
    """Optional verifier configuration. Omitted in prod execution; attached for evals."""

    model_config = ConfigDict(extra="forbid")

    script: Path | None = Field(default=None, description="Path to a Harbor test.sh script.")
    inline_script: str | None = Field(
        default=None,
        description="Inline bash script written to tests/test.sh during promotion/eval.",
    )
    required_artifacts: list[str] = Field(
        default_factory=list,
        description="Container artifact paths checked by an auto-generated verifier.",
    )
    json_schemas: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Mapping of container path -> JSON Schema checked by an auto-generated verifier.",
    )
    timeout_sec: float = Field(default=600.0, gt=0)
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_verifier_source(self) -> VerifierSpec:
        if self.script is not None and self.inline_script is not None:
            raise ValueError("VerifierSpec cannot set both 'script' and 'inline_script'.")
        return self


class NodeRecord(BaseModel):
    """Recorded provenance for one execution node (agent, swarm, map item, dag, or harbor_task).

    Stored inside `RunManifest` so `flotilla promote` can freeze ANY node into a Harbor eval task.
    """

    name: str
    kind: Literal["agent", "swarm", "dag", "harbor_task", "pod"]
    status: Literal["succeeded", "failed", "skipped"]
    quorum_tolerated: bool = Field(
        default=False,
        description="True when a failed child node belonged to a map/pod_map that still met quorum.",
    )
    started_at: datetime
    finished_at: datetime
    prompt: str | None = None
    source_task_dir: str | None = None
    snapshot_task_dir: str | None = None
    task_toml: str | None = None
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    agent_name: str | None = None
    harness: str | None = None
    model: str | None = None
    # Snapshotted runtime inputs: {container_mount_path: host_snapshot_path}
    staged_inputs: dict[str, str] = Field(default_factory=dict)
    # Collected outputs: {logical_name: host_output_path}
    outputs: dict[str, str] = Field(default_factory=dict)
    trajectory_paths: list[str] = Field(default_factory=list)
    transcript_path: str | None = None
    verifier_skipped: bool = True
    rewards: dict[str, float] | None = None
    model_usage: dict[str, ModelUsageRecord] = Field(default_factory=dict)
    cost_usd: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Frozen provenance manifest written automatically for every Flotilla run (`run-manifest.json`)."""

    schema_version: Literal[2] = 2
    run_id: str
    name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_dir: str
    verifier_skipped: bool = True
    nodes: list[NodeRecord] = Field(default_factory=list)
    model_usage: dict[str, ModelUsageRecord] = Field(default_factory=dict)
    total_cost_usd: float = 0.0
    status: Literal["succeeded", "failed", "partial"] = "succeeded"

    def get_node(self, name: str) -> NodeRecord:
        for node in reversed(self.nodes):
            if node.name == name:
                return node
        available = [n.name for n in self.nodes]
        raise KeyError(f"Node '{name}' not found in manifest. Available: {available}")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> RunManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
