"""Bounded red-team vs blue-team critique-revise workflow.

Validate:
    flotilla validate examples/critique_revise.py:workflow
"""

from flotilla import EnvironmentSpec, ExecutionConfig, RoleSpec, critique_revise

workflow = critique_revise(
    name="red-blue-design-review",
    producer_prompt=(
        "Produce a concise, production-ready migration plan for splitting a monolithic "
        "Postgres table without downtime."
    ),
    critic_prompt=(
        "Act as an adversarial reliability engineer. Attack the migration plan for lock "
        "contention, dual-write drift, rollback traps, and missing metrics."
    ),
    roles={
        "blue": RoleSpec(agent="codex", model="openai/gpt-6.2-sol", reasoning_effort="high"),
        "red": RoleSpec(agent="claude-code", model="anthropic/claude-sonnet-5-5"),
    },
    producer_role="blue",
    critic_role="red",
    max_iterations=3,
    stop_command=(
        'python3 -c "import json, os, sys; '
        "p = os.path.join(os.environ['FLOTILLA_ITER_DIR'], 'critique', 'critique.json'); "
        "sys.exit(0 if json.loads(open(p).read()).get('approved') else 1)\""
    ),
    environment=EnvironmentSpec(docker_image="python:3.12-slim"),
    execution=ExecutionConfig(disable_verifier=True),
)
