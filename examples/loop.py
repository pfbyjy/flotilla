"""Bounded iterative loop workflow with early stop condition.

Validate:
    flotilla validate examples/loop.py:workflow
"""

from flotilla import (
    EnvironmentSpec,
    ExecutionConfig,
    RoleSpec,
    StageInput,
    StepOutput,
    TrialStage,
    loop,
)

workflow = loop(
    name="iterative-refinement",
    roles={
        "writer": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "reviewer": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    },
    max_iterations=3,
    stop_command=(
        'python3 -c "import json, os, sys; '
        "p = os.path.join(os.environ['FLOTILLA_ITER_DIR'], 'review', 'review.json'); "
        "sys.exit(0 if json.loads(open(p).read()).get('approved') else 1)\""
    ),
    stages=[
        TrialStage(
            name="draft",
            role="writer",
            inputs=[
                StageInput(
                    from_stage="review",
                    artifact="*",
                    mount_as="/inputs/prior_review",
                    read_only=True,
                    required=False,
                )
            ],
            outputs=[StepOutput(path="/outputs/draft.md", required=True)],
            prompt=(
                "Produce or refine the implementation plan. If `/inputs/prior_review` exists, "
                "address every valid issue raised. Write to `/outputs/draft.md`."
            ),
        ),
        TrialStage(
            name="review",
            depends_on=["draft"],
            role="reviewer",
            inputs=[
                StageInput(
                    from_stage="draft",
                    artifact="*",
                    mount_as="/inputs/draft",
                    read_only=True,
                )
            ],
            outputs=[StepOutput(path="/outputs/review.json", required=True)],
            prompt=(
                "Audit `/inputs/draft/draft.md` for flaws, missing edge cases, and rollback risks. "
                'Write `{"approved": bool, "issues": [...]}` to `/outputs/review.json`.'
            ),
        ),
    ],
    environment=EnvironmentSpec(docker_image="python:3.12-slim"),
    execution=ExecutionConfig(disable_verifier=True),
)
