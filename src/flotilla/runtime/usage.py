"""Per-model token and USD cost aggregation across heterogeneous DAG steps.

Handles resumed-session prefix deduplication: when a downstream step resumes an
ancestor step's native session and the agent reports cumulative session totals,
subtract the ancestor's already-counted tokens so trial totals are never double-counted.
"""

from __future__ import annotations

from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.trial.result import StepResult

from flotilla.models.workflow import ModelUsageRecord


def aggregate_step_usage(
    step_results: list[StepResult],
    *,
    step_models: dict[str, str] | None = None,
    resume_parents: dict[str, str] | None = None,
    cumulative_resume_steps: set[str] | None = None,
) -> tuple[AgentContext, dict[str, ModelUsageRecord]]:
    """Aggregate per-step `AgentContext` into a combined `AgentContext` + per-model breakdown.

    Args:
        step_results: Completed step results in execution order.
        step_models: Optional mapping `step_name -> model_name` used when a step's
            `AgentContext` reports top-level tokens without a `model_usage` dict.
        resume_parents: Mapping `step_name -> resumed_ancestor_step_name`.
        cumulative_resume_steps: Step names whose `AgentContext` contains cumulative
            totals including `resume_parents[step_name]` (deduplicated via subtraction).
    """
    step_models = step_models or {}
    resume_parents = resume_parents or {}
    cumulative_resume_steps = cumulative_resume_steps or set()

    by_step: dict[str, AgentContext] = {
        sr.step_name: sr.agent_result for sr in step_results if sr.agent_result is not None
    }
    per_model: dict[str, ModelUsageRecord] = {}

    def _add(model: str, inp: int, cache: int, out: int, cost: float) -> None:
        rec = per_model.setdefault(model, ModelUsageRecord())
        rec.n_input_tokens += max(0, inp)
        rec.n_cache_tokens += max(0, cache)
        rec.n_output_tokens += max(0, out)
        rec.cost_usd = round(rec.cost_usd + max(0.0, cost), 8)

    for sr in step_results:
        ctx = sr.agent_result
        if ctx is None:
            continue

        parent_ctx: AgentContext | None = None
        if sr.step_name in cumulative_resume_steps:
            parent_name = resume_parents.get(sr.step_name)
            if parent_name:
                parent_ctx = by_step.get(parent_name)

        if ctx.model_usage:
            parent_usage = (parent_ctx.model_usage or {}) if parent_ctx else {}
            for model_name, usage in ctx.model_usage.items():
                p_usage = parent_usage.get(model_name)
                inp = usage.n_input_tokens - (p_usage.n_input_tokens if p_usage else 0)
                cache = usage.n_cache_tokens - (p_usage.n_cache_tokens if p_usage else 0)
                out = usage.n_output_tokens - (p_usage.n_output_tokens if p_usage else 0)
                cost = (usage.cost_usd or 0.0) - ((p_usage.cost_usd or 0.0) if p_usage else 0.0)
                _add(model_name, inp, cache, out, cost)
        else:
            model_name = step_models.get(sr.step_name, "unknown")
            inp = (ctx.n_input_tokens or 0) - (
                (parent_ctx.n_input_tokens or 0) if parent_ctx else 0
            )
            cache = (ctx.n_cache_tokens or 0) - (
                (parent_ctx.n_cache_tokens or 0) if parent_ctx else 0
            )
            out = (ctx.n_output_tokens or 0) - (
                (parent_ctx.n_output_tokens or 0) if parent_ctx else 0
            )
            cost = (ctx.cost_usd or 0.0) - ((parent_ctx.cost_usd or 0.0) if parent_ctx else 0.0)
            _add(model_name, inp, cache, out, cost)

    total_inp = sum(r.n_input_tokens for r in per_model.values())
    total_cache = sum(r.n_cache_tokens for r in per_model.values())
    total_out = sum(r.n_output_tokens for r in per_model.values())
    total_cost = round(sum(r.cost_usd for r in per_model.values()), 8)

    harbor_model_usage = {
        model: ModelUsage(
            n_input_tokens=rec.n_input_tokens,
            n_cache_tokens=rec.n_cache_tokens,
            n_output_tokens=rec.n_output_tokens,
            cost_usd=rec.cost_usd,
        )
        for model, rec in per_model.items()
    }

    combined = AgentContext(
        n_input_tokens=total_inp,
        n_cache_tokens=total_cache,
        n_output_tokens=total_out,
        cost_usd=total_cost,
        model_usage=harbor_model_usage or None,
    )
    return combined, per_model


def merge_model_usage(
    *maps: dict[str, ModelUsageRecord],
) -> tuple[dict[str, ModelUsageRecord], float]:
    """Merge multiple per-model usage dicts across outer stages."""
    merged: dict[str, ModelUsageRecord] = {}
    for m in maps:
        for model, rec in m.items():
            agg = merged.setdefault(model, ModelUsageRecord())
            agg.n_input_tokens += rec.n_input_tokens
            agg.n_cache_tokens += rec.n_cache_tokens
            agg.n_output_tokens += rec.n_output_tokens
            agg.cost_usd = round(agg.cost_usd + rec.cost_usd, 8)
    total_cost = round(sum(r.cost_usd for r in merged.values()), 8)
    return merged, total_cost
