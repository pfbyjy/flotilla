"""General workflow helpers and starter GitHub-Actions-style TOML templates."""

from flotilla.patterns.builders import (
    PATTERN_CATALOG,
    PatternInfo,
    fanout,
    loop,
    map_reduce,
    pipeline,
    sample_workflow_for_pattern,
)

__all__ = [
    "PATTERN_CATALOG",
    "PatternInfo",
    "fanout",
    "loop",
    "map_reduce",
    "pipeline",
    "sample_workflow_for_pattern",
]
