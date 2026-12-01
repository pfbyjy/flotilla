"""General built-in workflow pattern builders."""

from flotilla.patterns.builders import (
    PATTERN_CATALOG,
    PatternInfo,
    fanout,
    loop,
    map_reduce,
    pipeline,
    sample_workflow_for_pattern,
    swarm,
)

__all__ = [
    "PATTERN_CATALOG",
    "PatternInfo",
    "fanout",
    "loop",
    "map_reduce",
    "pipeline",
    "sample_workflow_for_pattern",
    "swarm",
]
