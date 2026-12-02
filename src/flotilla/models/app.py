"""Deployable Swarm App schema (`app.yml`): clean separation between App Builder and App Consumer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flotilla.models.agents import AgentSpec
from flotilla.models.dag import DagValidationError, StepOutput, strip_none
from flotilla.models.run import EnvironmentSpec
from flotilla.models.workflow import JobSpec, JobSwarmConfig, Workflow


class AppSwarmConfig(JobSwarmConfig):
    """Top-level `swarm:` block for single-swarm apps without `workflow.jobs` boilerplate."""

    outputs: list[str | StepOutput] = Field(
        default_factory=list,
        description="Deliverable container paths exported from the swarm (e.g. '/outputs/answer.md').",
    )


_APP_VAR_RE = re.compile(r"\$\{\{\s*app\.([a-zA-Z0-9_.-]+)\s*\}\}")


class AppInputField(BaseModel):
    """Typed consumer-facing input parameter exposed in `GET /info` and the Consumer UI."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "number", "boolean", "json"] = "string"
    description: str = ""
    required: bool = False
    default: Any = None


def _render_app_template(text: str, *, message: str, inputs: dict[str, Any]) -> str:
    def _replace(match: re.Match[str]) -> str:
        expr = match.group(1)
        if expr == "message":
            return message
        if expr.startswith("inputs."):
            key = expr.removeprefix("inputs.")
            val = inputs.get(key, "")
            return json.dumps(val) if isinstance(val, (dict, list)) else str(val)
        return match.group(0)

    return _APP_VAR_RE.sub(_replace, text)


class SwarmApp(BaseModel):
    """A deployable swarm application separating consumer interface from internal workflow/swarm config."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    version: str = "0.1.0"
    mode: Literal["session", "task"] = Field(
        default="session",
        description=(
            "'session' supports multi-turn conversations (turn 1, follow-up turn 2, ...); "
            "'task' runs one invocation to completion (still streamable/steerable while running)."
        ),
    )
    idle_timeout_sec: int = Field(default=900, ge=30)
    welcome_message: str | None = Field(
        default=None,
        description="Optional greeting shown at the top of the Consumer Web UI.",
    )
    inputs: dict[str, AppInputField] = Field(
        default_factory=dict,
        description="Typed input parameters consumers may supply when starting a session.",
    )
    expose_internals: bool = Field(
        default=False,
        description=(
            "Keep false (default) so consumers only see clean status, app replies, and artifacts "
            "(builder internals live under /builder/*)."
        ),
    )
    workflow: Workflow | None = Field(
        default=None,
        description="Inline Flotilla Workflow (multi-job DAG) implementing this app.",
    )
    workflow_file: Path | None = Field(
        default=None,
        description="Relative path to a workflow.yml/.toml file implementing this app.",
    )
    swarm: AppSwarmConfig | None = Field(
        default=None,
        description="Top-level autonomous swarm configuration (no `workflow:`/`jobs:` boilerplate needed).",
    )
    environment: EnvironmentSpec = Field(
        default_factory=EnvironmentSpec,
        description="Default container environment when using top-level `swarm:`.",
    )
    agents: dict[str, AgentSpec] = Field(
        default_factory=dict,
        description="Named agent pool when using top-level `swarm:`.",
    )
    outputs: list[str | StepOutput] = Field(
        default_factory=list,
        description="Default exported outputs when using top-level `swarm:`.",
    )
    # Modal deployment configuration (used by `flotilla deploy`)
    modal_app_name: str | None = None
    modal_secret_names: list[str] = Field(default_factory=lambda: ["flotilla-secrets"])
    modal_volume_name: str = "flotilla-runs"
    modal_timeout_sec: int = Field(default=3600, ge=60)
    spend_cap_usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional default USD spend cap per session (adjustable live in the UI/API).",
    )

    def effective_spend_cap_usd(self) -> float | None:
        if self.spend_cap_usd is not None:
            return float(self.spend_cap_usd)
        if self.swarm is not None and self.swarm.board.spend_cap_usd is not None:
            return float(self.swarm.board.spend_cap_usd)
        return None

    @model_validator(mode="after")
    def _validate_workflow_source(self) -> SwarmApp:
        provided = sum(x is not None for x in (self.workflow, self.workflow_file, self.swarm))
        if provided != 1:
            raise ValueError(
                "SwarmApp must define exactly one of 'swarm', 'workflow', or 'workflow_file'."
            )
        return self

    def resolve_workflow(self, base_dir: Path | None = None) -> Workflow:
        """Return the validated internal `Workflow`, loading `workflow_file` or synthesizing from `swarm`."""
        if self.swarm is not None:
            merged_outputs = list(self.outputs) + list(self.swarm.outputs)
            job_swarm = JobSwarmConfig.model_validate(
                self.swarm.model_dump(exclude={"outputs"}, mode="python")
            )
            wf = Workflow(
                name=self.name,
                description=self.description,
                environment=self.environment,
                agents=self.agents,
                jobs={
                    "research": JobSpec(
                        swarm=job_swarm,
                        outputs=merged_outputs,
                    )
                },
            )
            wf.validate_workflow()
            return wf
        if self.workflow is not None:
            self.workflow.validate_workflow()
            return self.workflow
        assert self.workflow_file is not None
        wf_path = self.workflow_file
        if not wf_path.is_absolute() and base_dir is not None:
            wf_path = (base_dir / wf_path).resolve()
        wf = Workflow.from_file(wf_path)
        wf.validate_workflow()
        return wf

    def inlined(self, base_dir: Path | None = None) -> SwarmApp:
        """Return a self-contained copy with `workflow_file` materialized inline (for deploy)."""
        if self.swarm is not None:
            self.resolve_workflow(base_dir)
            return self
        wf = self.resolve_workflow(base_dir)
        return self.model_copy(update={"workflow": wf, "workflow_file": None})

    def public_info(self) -> dict[str, Any]:
        """Consumer-safe app descriptor (exposes ZERO internal agents, prompts, or containers)."""
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "mode": self.mode,
            "welcome_message": self.welcome_message,
            "inputs": {k: v.model_dump(mode="json") for k, v in self.inputs.items()},
        }

    def validate_consumer_inputs(self, raw_inputs: dict[str, Any] | None) -> dict[str, Any]:
        """Validate & apply defaults to consumer-supplied `inputs`."""
        provided = dict(raw_inputs or {})
        resolved: dict[str, Any] = {}
        for key, field in self.inputs.items():
            if key in provided and provided[key] is not None:
                val = provided[key]
            elif field.default is not None:
                val = field.default
            elif field.required:
                raise ValueError(f"Missing required app input '{key}'.")
            else:
                continue

            if field.type == "number" and not isinstance(val, (int, float)):
                try:
                    val = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Input '{key}' must be a number.") from exc
            elif field.type == "boolean" and not isinstance(val, bool):
                if isinstance(val, str):
                    val = val.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    val = bool(val)
            elif field.type == "json" and isinstance(val, str):
                try:
                    val = json.loads(val)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Input '{key}' must be valid JSON: {exc}") from exc
            resolved[key] = val

        # Preserve any extra inputs if the app did not declare a strict input schema.
        if not self.inputs:
            resolved.update(provided)
        return resolved

    def build_turn_workflow(
        self,
        *,
        message: str,
        consumer_inputs: dict[str, Any],
        history: list[dict[str, Any]],
        context_file: Path,
        prior_outputs_dir: Path | None = None,
        base_dir: Path | None = None,
        provider_override: str | None = None,
    ) -> Workflow:
        """Compile a turn-specific `Workflow` injecting the consumer's prompt, inputs, and history."""
        wf = self.resolve_workflow(base_dir)
        plan = wf.validate_workflow()
        entry_jobs = set(plan.waves[0]) if plan.waves else set()

        context_payload = {
            "app": self.name,
            "message": message,
            "inputs": consumer_inputs,
            "history": history,
        }
        context_file.parent.mkdir(parents=True, exist_ok=True)
        context_file.write_text(json.dumps(context_payload, indent=2), encoding="utf-8")

        history_block = ""
        if history:
            lines = ["## Prior Conversation Turns"]
            for h in history[-10:]:
                role = str(h.get("role", "user")).upper()
                lines.append(f"- **{role}**: {h.get('content', '')}")
            history_block = "\n".join(lines) + "\n\n"

        inputs_block = ""
        if consumer_inputs:
            inputs_block = (
                f"## App Inputs\n```json\n{json.dumps(consumer_inputs, indent=2)}\n```\n\n"
            )

        user_turn_block = (
            f"{history_block}{inputs_block}"
            f"## User Request\n{message}\n\n"
            'When ready to respond to the user, use `collab reply "<your response>"` '
            "(if in a swarm room) or write your final outputs to `/outputs/`.\n\n"
        )

        new_jobs = {}
        for jid, job in wf.jobs.items():
            updated_inputs = dict(job.inputs)
            if jid in entry_jobs:
                updated_inputs.setdefault("/inputs/app_context.json", f"file:{context_file}")
                if prior_outputs_dir is not None and prior_outputs_dir.is_dir():
                    updated_inputs.setdefault("/inputs/previous_turn", f"file:{prior_outputs_dir}")

            upd: dict[str, Any] = {"inputs": updated_inputs}

            def _apply_text(raw: str | None, *, is_entry: bool) -> str | None:
                if raw is None:
                    return None
                has_placeholder = bool(_APP_VAR_RE.search(raw))
                rendered = _render_app_template(raw, message=message, inputs=consumer_inputs)
                if is_entry and not has_placeholder:
                    return user_turn_block + rendered
                return rendered

            is_entry = jid in entry_jobs
            if job.prompt is not None:
                upd["prompt"] = _apply_text(job.prompt, is_entry=is_entry)
            if job.run is not None:
                upd["run"] = _render_app_template(job.run, message=message, inputs=consumer_inputs)
            if job.steps:
                upd["steps"] = [
                    s.model_copy(
                        update={
                            "prompt": _apply_text(s.prompt, is_entry=(is_entry and i == 0)),
                            "run": (
                                _render_app_template(s.run, message=message, inputs=consumer_inputs)
                                if s.run
                                else None
                            ),
                        }
                    )
                    for i, s in enumerate(job.steps)
                ]
            if job.swarm is not None:
                sw_prompt = _apply_text(
                    job.swarm.prompt or f"Handle the user request for `{self.name}`.",
                    is_entry=is_entry,
                )
                sw_peers = [
                    p.model_copy(
                        update={
                            "prompt": _render_app_template(
                                p.prompt, message=message, inputs=consumer_inputs
                            )
                            if p.prompt is not None
                            else None
                        }
                    )
                    for p in job.swarm.peers
                ]
                upd["swarm"] = job.swarm.model_copy(update={"prompt": sw_prompt, "peers": sw_peers})

            new_jobs[jid] = job.model_copy(update=upd)

        wf_updates: dict[str, Any] = {"jobs": new_jobs}
        if provider_override is not None:
            wf_updates["environment"] = wf.environment.model_copy(
                update={"provider": provider_override}
            )
            wf_updates["environments"] = {
                k: v.model_copy(update={"provider": provider_override})
                for k, v in wf.environments.items()
            }
        return wf.model_copy(update=wf_updates)

    @classmethod
    def model_validate_yaml(cls, text: str) -> SwarmApp:
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise DagValidationError("App YAML root must be a mapping.")
        if True in data and "on" not in data:
            data = {("on" if k is True else k): v for k, v in data.items()}
        # Convenience: allow loading a plain Workflow YAML directly as a SwarmApp!
        if "jobs" in data and "workflow" not in data and "workflow_file" not in data:
            wf = Workflow.model_validate(data)
            return cls(
                name=wf.name,
                description=wf.description,
                workflow=wf,
            )
        return cls.model_validate(data)

    @classmethod
    def from_file(cls, path: Path | str) -> tuple[SwarmApp, Path]:
        """Load an `app.yml` OR wrap a plain `workflow.yml`/`.toml` into a `SwarmApp`."""
        p = Path(path).resolve()
        if p.suffix.lower() in {".yml", ".yaml"}:
            app = cls.model_validate_yaml(p.read_text(encoding="utf-8"))
        else:
            wf = Workflow.from_file(p)
            app = cls(name=wf.name, description=wf.description, workflow=wf)
        return app, p.parent

    def model_dump_yaml(self) -> str:
        raw = strip_none(self.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
        return yaml.safe_dump(raw, sort_keys=False, default_flow_style=False)
