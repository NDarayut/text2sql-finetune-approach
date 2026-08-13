"""Common interface every DB execution adapter implements.

Kept deliberately small: the rest of the system (orchestrator profiling,
writer's EXPLORE loop, repair loop, eval harness) only ever needs to run SQL
and get rows back, plus a way to introspect what tables/columns exist for the
hallucination check in the repair loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionResult:
    success: bool
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    truncated: bool = False


class SQLExecutor:
    """Base class for per-benchmark execution adapters."""

    def execute(self, sql: str, db_id: str | None = None, row_limit: int | None = 1000) -> ExecutionResult:
        raise NotImplementedError

    def list_tables(self, db_id: str | None = None) -> list[str]:
        raise NotImplementedError

    def list_columns(self, table: str, db_id: str | None = None) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass
