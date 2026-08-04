"""Intermediate result types for the orchestrator's H-V (hypothesis-
verification) loop. One dataclass per stage, plus a final container that the
writer (Phase 4) and Phase 3's verification diagnostic both consume.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlanResult:
    subgoals: list[str]  # schema-agnostic decomposition of what info the question needs
    raw_text: str = ""


@dataclass
class PruningResult:
    keep_tables: set[str]     # "keep pathway": obviously-relevant tables
    delete_tables: set[str]   # "delete pathway": obviously-irrelevant tables
    surviving_tables: set[str]  # (all_tables - delete_tables) | keep_tables


@dataclass
class TableHypothesis:
    table: str
    functional_role: str
    candidate_columns: list[str] = field(default_factory=list)
    profiling_queries: list[str] = field(default_factory=list)  # real SQL to verify this hypothesis


@dataclass
class ProfilingObservation:
    table: str
    query: str
    success: bool
    sample_rows: list = field(default_factory=list)
    error: str | None = None


@dataclass
class SchemaLinkingResult:
    db_id: str
    question: str
    plan: PlanResult
    pruning: PruningResult
    hypotheses: list[TableHypothesis]
    profiling: list[ProfilingObservation]
    final_schema: dict[str, list[str]]  # table -> confirmed columns, handed to the writer
    num_llm_calls: int = 0
    stage_trace: list[str] = field(default_factory=list)
