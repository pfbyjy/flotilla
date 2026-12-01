"""Imperative Python async workflow on Harbor sandboxes.

Use normal Python (`if/else`, loops, dynamic fan-out) on top of Harbor sandboxes while
Flotilla automatically records inputs, outputs, costs, and trajectories into
`run-manifest.json` so any node can be promoted into a Harbor eval.

Run via CLI:
    flotilla run examples/python_run.py:main
"""

from __future__ import annotations

from flotilla import BoardConfig, Peer, RoleSpec, Run, loop, map_reduce

SOL = RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high")
SONNET = RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5")


async def main(r: Run) -> None:
    r.roles.update({"sol": SOL, "sonnet": SONNET})

    # 1. Single sandbox (prompts-only, zero Dockerfile)
    scout = await r.agent(
        "scout",
        prompt="Map the codebase entrypoints and write `/outputs/map.md`.",
        role="sonnet",
        outputs=["/outputs/map.md"],
    )

    # 2. Warm heterogeneous pod map-reduce (11 shards -> 4 warm 2-container pods)
    shards = [{"id": f"section-{i:02d}"} for i in range(1, 12)]
    _, reduced = await map_reduce(
        r,
        name="audit",
        items=shards,
        peers=[Peer(name="sol", role="sol", leader=True), Peer(name="sonnet", role="sonnet")],
        shards_per_pod=3,
        blind_wave=True,
        map_prompt="Read `/inputs/map.md` and audit `${{ matrix.id }}`.",
        reduce_role="sol",
        reduce_prompt="Audit all shard outputs under `/inputs/map` and write `/outputs/report.json`.",
        inputs={"/inputs/map.md": scout.output("map.md")},
        board=BoardConfig(transport="host_relay", stop_when="leader_done"),
        concurrency=4,
        min_succeeded=3,
    )

    # 3. Normal Python control flow & bounded refinement loop!
    async def refine(iteration: int, prev_feedback):
        inputs = {"/inputs/report.json": reduced.output("report.json")}
        if prev_feedback is not None:
            inputs["/inputs/feedback.json"] = prev_feedback.output("feedback.json")
        return await r.agent(
            f"verify_iter_{iteration}",
            prompt='Check `/inputs/report.json` and write `{"approved": bool}` to `/outputs/feedback.json`.',
            role="sonnet",
            inputs=inputs,
            outputs=["/outputs/feedback.json"],
        )

    await loop(
        refine,
        max_iterations=3,
        until=lambda res: res.ok and bool(res.json("feedback.json").get("approved")),
    )
