"""Lightweight SQL parsing helpers built on sqlglot.

Used in two places: (1) Phase 2's retrieval-quality verification (does the
schema index surface the columns the gold query actually references), and
(2) later, the repair loop's hallucination check (does the predicted SQL
reference a table/column that doesn't exist). Both need the same thing --
"what tables/columns does this SQL touch" -- so it lives here rather than
being duplicated.

This is intentionally approximate: unqualified column references in
multi-table queries are resolved best-effort against all tables in scope,
which can occasionally overcount. That's the right tradeoff for a recall-
oriented diagnostic (Phase 2) and a hallucination check (false positives here
just mean an extra, harmless verification step; false negatives would let a
real hallucination slip through).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp


def extract_referenced_tables_columns(sql: str, dialect: str = "sqlite") -> set[tuple[str, str]]:
    """Returns a set of (table_name, column_name) pairs referenced anywhere in
    the query (SELECT list, WHERE, JOIN ON, GROUP BY, ORDER BY, ...).
    table_name is "" for columns whose table can't be resolved from context
    (e.g. an unqualified column in a single-table query still resolves; in a
    multi-table query without alias info it's left unresolved).
    """
    try:
        tree = sqlglot.parse_one(sql, dialect=dialect)
    except Exception:
        return set()

    # alias/table name -> real table name, e.g. {"t1": "students", "students": "students"}
    alias_map: dict[str, str] = {}
    tables_in_scope: list[str] = []
    for table in tree.find_all(exp.Table):
        real_name = table.name
        tables_in_scope.append(real_name)
        alias_map[real_name.lower()] = real_name
        if table.alias:
            alias_map[table.alias.lower()] = real_name

    pairs: set[tuple[str, str]] = set()
    for col in tree.find_all(exp.Column):
        col_name = col.name
        table_ref = col.table
        if table_ref:
            resolved = alias_map.get(table_ref.lower(), table_ref)
            pairs.add((resolved, col_name))
        elif len(tables_in_scope) == 1:
            pairs.add((tables_in_scope[0], col_name))
        else:
            pairs.add(("", col_name))  # ambiguous; caller should treat "" as "any table"
    return pairs


def referenced_tables(sql: str, dialect: str = "sqlite") -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, dialect=dialect)
    except Exception:
        return set()
    return {t.name for t in tree.find_all(exp.Table)}
