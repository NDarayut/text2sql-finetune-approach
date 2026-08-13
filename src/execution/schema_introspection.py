"""Extracts a normalized schema description (tables, columns, types, FKs) from
an execution adapter. This is the shared representation consumed by the
offline indexing stage (Phase 2) and the orchestrator's schema-linking prompts
(Phase 3) -- both need the same view of "what does this database look like,"
regardless of whether the backing engine is SQLite or Snowflake.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.execution.base import SQLExecutor
from src.execution.bird_descriptions import load_bird_descriptions
from src.execution.sqlite_adapter import SQLiteExecutor


@dataclass
class ColumnInfo:
    name: str
    dtype: str
    is_primary_key: bool = False
    description: str | None = None      # from benchmark-provided column descriptions, if any
    value_description: str | None = None  # benchmark-provided description of the column's encoding/valid values
    sample_values: list = field(default_factory=list)


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # (col, ref_table, ref_col)


@dataclass
class DatabaseSchema:
    db_id: str
    tables: list[TableInfo] = field(default_factory=list)


def introspect_sqlite(executor: SQLiteExecutor, db_id: str, sample_rows: int = 3) -> DatabaseSchema:
    schema = DatabaseSchema(db_id=db_id)
    # empty for benchmarks that ship no description CSVs (e.g. Spider) -- see bird_descriptions
    descriptions = load_bird_descriptions(str(executor.db_root), db_id)
    for table_name in executor.list_tables(db_id=db_id):
        table = TableInfo(name=table_name)

        col_result = executor.execute(f"PRAGMA table_info('{table_name}')", db_id=db_id, row_limit=None)
        for row in col_result.rows:
            # cid, name, type, notnull, dflt_value, pk
            _, name, dtype, _notnull, _default, pk = row
            col_desc, val_desc = descriptions.get((table_name.lower(), name.lower()), ("", ""))
            table.columns.append(
                ColumnInfo(
                    name=name,
                    dtype=dtype or "unknown",
                    is_primary_key=bool(pk),
                    description=col_desc or None,
                    value_description=val_desc or None,
                )
            )

        fk_result = executor.execute(f"PRAGMA foreign_key_list('{table_name}')", db_id=db_id, row_limit=None)
        for row in fk_result.rows:
            # id, seq, table, from, to, on_update, on_delete, match
            _, _, ref_table, from_col, to_col, *_ = row
            table.foreign_keys.append((from_col, ref_table, to_col))

        if sample_rows > 0:
            sample = executor.execute(f"SELECT * FROM '{table_name}' LIMIT {sample_rows}", db_id=db_id)
            if sample.success:
                for col_idx, col in enumerate(table.columns):
                    col.sample_values = [row[col_idx] for row in sample.rows if col_idx < len(row)]

        schema.tables.append(table)
    return schema


def introspect(executor: SQLExecutor, db_id: str, sample_rows: int = 3) -> DatabaseSchema:
    if isinstance(executor, SQLiteExecutor):
        return introspect_sqlite(executor, db_id, sample_rows=sample_rows)
    raise NotImplementedError(
        f"Schema introspection not yet implemented for {type(executor).__name__}; "
        "Snowflake introspection (INFORMATION_SCHEMA-based) lands alongside Spider 2.0-Snow setup."
    )
