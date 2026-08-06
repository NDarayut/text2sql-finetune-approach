"""SQLite execution adapter, used for BIRD and Spider 1.0.

Both benchmarks ship one .sqlite file per db_id. This adapter opens
connections lazily and caches them per db_id for the lifetime of a run, since
a single benchmark pass touches the same handful of databases repeatedly.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from src.execution.base import ExecutionResult, SQLExecutor


class SQLiteExecutor(SQLExecutor):
    # A model-generated query is arbitrary SQL, and "arbitrary" includes a
    # cartesian product over million-row tables. Without a wall clock those run
    # until the heat death of the benchmark: a full BIRD-dev run stalled at
    # 1,526/1,534 with five worker threads blocked inside sqlite3 forever.
    #
    # It has to be sqlite's own progress handler. signal.alarm only fires on the
    # main thread, and a thread-side timeout cannot interrupt a blocking call
    # into the sqlite C library -- the query must agree to be cancelled, which
    # is exactly what the progress handler is for.
    DEFAULT_TIMEOUT_SECONDS = 30.0

    def __init__(self, db_root: str | Path, db_path_template: str = "{db_id}/{db_id}.sqlite",
                 timeout_seconds: float | None = None):
        """
        db_root: directory containing one subfolder per db_id (BIRD/Spider layout).
        db_path_template: relative path pattern under db_root, formatted with db_id.
        """
        self.db_root = Path(db_root)
        self.db_path_template = db_path_template
        self._connections: dict[str, sqlite3.Connection] = {}
        self.timeout_seconds = (
            self.DEFAULT_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )

    def _connect(self, db_id: str) -> sqlite3.Connection:
        if db_id not in self._connections:
            db_path = self.db_root / self.db_path_template.format(db_id=db_id)
            if not db_path.exists():
                raise FileNotFoundError(f"SQLite db not found for db_id={db_id!r}: {db_path}")
            conn = sqlite3.connect(str(db_path))
            conn.execute("PRAGMA query_only = ON")  # exploratory/writer SQL must never mutate data
            self._connections[db_id] = conn
        return self._connections[db_id]

    def execute(self, sql: str, db_id: str | None = None, row_limit: int | None = 1000,
                timeout_seconds: float | None = None) -> ExecutionResult:
        if db_id is None:
            raise ValueError("SQLiteExecutor.execute requires db_id")
        conn = self._connect(db_id)

        budget = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + budget if budget else None

        def _abort_if_over_budget() -> int:
            # non-zero aborts the statement, surfacing as sqlite3.OperationalError
            return 1 if deadline is not None and time.monotonic() > deadline else 0

        if deadline is not None:
            # every N virtual-machine instructions; small enough to be responsive,
            # large enough that the callback is not itself the bottleneck
            conn.set_progress_handler(_abort_if_over_budget, 5_000)
        try:
            cursor = conn.execute(sql)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            if row_limit is not None:
                rows = cursor.fetchmany(row_limit + 1)
                truncated = len(rows) > row_limit
                rows = rows[:row_limit]
            else:
                rows = cursor.fetchall()
                truncated = False
            return ExecutionResult(success=True, rows=rows, columns=columns, truncated=truncated)
        except sqlite3.Error as e:
            if deadline is not None and time.monotonic() > deadline:
                return ExecutionResult(
                    success=False, error=f"query exceeded {budget:.0f}s timeout"
                )
            return ExecutionResult(success=False, error=str(e))
        finally:
            if deadline is not None:
                conn.set_progress_handler(None, 0)

    def list_tables(self, db_id: str | None = None) -> list[str]:
        result = self.execute("SELECT name FROM sqlite_master WHERE type='table'", db_id=db_id, row_limit=None)
        return [r[0] for r in result.rows] if result.success else []

    def list_columns(self, table: str, db_id: str | None = None) -> list[str]:
        result = self.execute(f"PRAGMA table_info('{table}')", db_id=db_id, row_limit=None)
        # PRAGMA table_info columns: cid, name, type, notnull, dflt_value, pk
        return [r[1] for r in result.rows] if result.success else []

    def close(self) -> None:
        for conn in self._connections.values():
            conn.close()
        self._connections.clear()
