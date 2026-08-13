"""Snowflake execution adapter, used for Spider 2.0-Snow.

Credentials are read from environment variables (see
scripts/setup_spider2_snow.md for how to populate data/spider2-snow/.env).
Unlike SQLite, Snowflake sessions are shared across db_id/schema switches via
`USE DATABASE` / `USE SCHEMA`, since each Spider 2.0-Snow task specifies which
database+schema it targets rather than shipping a separate file per task.
"""

from __future__ import annotations

import os

from src.execution.base import ExecutionResult, SQLExecutor

try:
    import snowflake.connector
except ImportError:  # allow the rest of the codebase to import without this optional dep installed
    snowflake = None  # type: ignore[assignment]


class SnowflakeExecutor(SQLExecutor):
    def __init__(self, env_path: str | None = None):
        if env_path:
            from dotenv import load_dotenv

            load_dotenv(env_path)

        if snowflake is None:
            raise ImportError("snowflake-connector-python is not installed; run `uv sync`")

        self._conn = snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            user=os.environ["SNOWFLAKE_USER"],
            password=os.environ["SNOWFLAKE_PASSWORD"],
            warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
            role=os.environ.get("SNOWFLAKE_ROLE"),
        )
        self._current_context: str | None = None

    def _use_context(self, db_id: str) -> None:
        # db_id for Spider 2.0-Snow is expected as "DATABASE.SCHEMA"
        if db_id != self._current_context:
            cursor = self._conn.cursor()
            database, _, schema = db_id.partition(".")
            cursor.execute(f"USE DATABASE {database}")
            if schema:
                cursor.execute(f"USE SCHEMA {schema}")
            self._current_context = db_id

    def execute(self, sql: str, db_id: str | None = None, row_limit: int | None = 1000) -> ExecutionResult:
        try:
            if db_id:
                self._use_context(db_id)
            cursor = self._conn.cursor()
            cursor.execute(sql)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            if row_limit is not None:
                rows = cursor.fetchmany(row_limit + 1)
                truncated = len(rows) > row_limit
                rows = rows[:row_limit]
            else:
                rows = cursor.fetchall()
                truncated = False
            return ExecutionResult(success=True, rows=rows, columns=columns, truncated=truncated)
        except Exception as e:  # snowflake.connector.errors.ProgrammingError, etc.
            return ExecutionResult(success=False, error=str(e))

    def list_tables(self, db_id: str | None = None) -> list[str]:
        result = self.execute("SHOW TABLES", db_id=db_id, row_limit=None)
        # SHOW TABLES columns include "name" at a fixed index depending on driver version;
        # safer to look it up by column name.
        if not result.success:
            return []
        name_idx = result.columns.index("name") if "name" in result.columns else 1
        return [r[name_idx] for r in result.rows]

    def list_columns(self, table: str, db_id: str | None = None) -> list[str]:
        result = self.execute(f"DESCRIBE TABLE {table}", db_id=db_id, row_limit=None)
        if not result.success:
            return []
        name_idx = result.columns.index("name") if "name" in result.columns else 0
        return [r[name_idx] for r in result.rows]

    def close(self) -> None:
        self._conn.close()
