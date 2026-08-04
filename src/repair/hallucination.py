"""Hallucination check + fix-suggestion, our substitute for Trino's
`EXPLAIN ... VALIDATE` (SQLite/Snowflake have no direct equivalent) and the
Enterprise paper's Researcher Agent pattern: validate -> search the
knowledge graph for the right replacement -> hand a recommendation to the
fixer. We don't have their knowledge graph, so "search" here means querying
the Phase 2 schema embedding index for the real column closest to the
invented name -- a direct, concrete stand-in that reuses infrastructure we
already have rather than skipping the search step entirely.
"""

from __future__ import annotations

import re

from src.execution.schema_introspection import DatabaseSchema
from src.execution.sql_analysis import extract_referenced_tables_columns
from src.schema_index.embedding_index import SchemaEmbeddingIndex


def find_hallucinations(sql: str, schema: DatabaseSchema) -> list[tuple[str, str]]:
    """Returns (table, column) pairs referenced in `sql` that don't exist in
    the real schema. table is "" when only the column name is hallucinated
    but couldn't be resolved to a specific table (see sql_analysis's own
    caveat about unqualified columns in multi-table queries)."""
    real_tables = {t.name.lower() for t in schema.tables}
    real_columns_by_table = {t.name.lower(): {c.name.lower() for c in t.columns} for t in schema.tables}
    all_real_columns = {c for cols in real_columns_by_table.values() for c in cols}

    referenced = extract_referenced_tables_columns(sql)
    bad: list[tuple[str, str]] = []
    for table, column in referenced:
        if column in ("", "*"):
            continue
        if table:
            if table.lower() not in real_tables:
                bad.append((table, column))
            elif column.lower() not in real_columns_by_table.get(table.lower(), set()):
                bad.append((table, column))
        elif column.lower() not in all_real_columns:
            bad.append(("", column))
    return bad


def fix_misquoted_identifiers(sql: str, schema: DatabaseSchema) -> tuple[str, list[str]]:
    """Fixes two mechanical writer mistakes found by inspecting Phase 4's
    baseline/full runs, both stemming from the same root cause: BIRD schemas
    often have column names containing spaces or parentheses (e.g.
    `Percent (%) Eligible Free (K-12)`), and the writer doesn't reliably
    backtick-quote them:

    1. Wrapped in single quotes instead -- SQLite string-literal syntax, not
       identifier-quoting syntax. The query then executes without error but
       silently computes something like MAX('Percent (%) Eligible Free
       (K-12)'), i.e. the max of a constant string, not the column.
    2. Left completely bare, e.g. `COUNT(School Name)` -- SQLite parses
       "School" as one identifier and then chokes on the stray "Name" token,
       an outright syntax error (query never even executes).

    Both are deterministically fixable: a string (quoted or bare) that
    exactly matches (case-insensitively) a real column name in the target
    schema is overwhelmingly more likely a misquoted identifier than a
    genuine filter value or coincidence, since real filter values matching a
    full column name verbatim are rare, and a bare multi-word phrase
    matching a real column name is not valid SQL syntax at all under any
    other reading. Fixed with regex substitution rather than parsing to an
    AST and reprinting, so the rest of the writer's SQL formatting/casing is
    left untouched.

    Returns (possibly-fixed sql, list of column names that were fixed)."""
    real_columns = sorted(
        {c.name for t in schema.tables for c in t.columns},
        key=len,
        reverse=True,  # longest-first so a shorter column name can't shadow-match inside a longer one
    )
    fixed_sql = sql
    fixed_columns: list[str] = []
    for column in real_columns:
        escaped = re.escape(column)
        # single-quoted (case 1), or bare and not already backtick-quoted (case 2, only
        # worth checking for multi-word names -- a bare single-word match is usually
        # already a valid identifier reference, not a bug)
        if " " in column or any(ch in column for ch in "()%-/"):
            pattern = re.compile(r"'" + escaped + r"'|(?<!`)" + escaped + r"(?!`)", re.IGNORECASE)
        else:
            pattern = re.compile(r"'" + escaped + r"'", re.IGNORECASE)
        if pattern.search(fixed_sql):
            fixed_sql = pattern.sub(f"`{column}`", fixed_sql)
            fixed_columns.append(column)
    return fixed_sql, fixed_columns


def _tokenize(name: str) -> set[str]:
    """Splits a column name into lowercase word tokens across snake_case,
    camelCase, and acronym-to-word boundaries, e.g. "SAT_Math_Score" ->
    {"sat","math","score"}, "AvgScrMath" -> {"avg","scr","math"}, "CDSCode"
    -> {"cds","code"} (the acronym-boundary rule -- upper followed by
    upper+lower, i.e. CDS|Code -- is what "CDSCode" needs; without it the
    whole string stays one token and never matches a bad column literally
    named "cds", which is exactly the miss that motivated adding this)."""
    parts = re.split(r"[^a-zA-Z0-9]+", name)
    tokens = []
    for p in parts:
        p = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", p)  # acronym -> word, e.g. CDSCode -> CDS Code
        p = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", p)  # lower/digit -> upper, e.g. avgScr -> avg Scr
        tokens.extend(p.split())
    return {t.lower() for t in tokens if t}


def _best_in_scope_match(
    bad_column: str, final_schema: dict[str, list[str]], hallucinated_table: str = ""
) -> str | None:
    """Token-overlap match against columns the writer is already allowed to
    use (final_schema), found by inspecting a real failure: the orchestrator
    had correctly included the right column (AvgScrMath) in final_schema,
    the writer hallucinated a plausible-sounding alternative (SAT_Math_Score)
    instead of using it, and the *embedding-index* search then suggested
    AvgScrRead/enroll12/CDSCode as "fixes" -- none of them right, because it
    searched the whole database rather than the columns actually on offer.
    A hallucinated name is usually a paraphrase of a real in-scope column
    (different abbreviation, same underlying words), so checking in-scope
    columns first, with a plain word-overlap heuristic, catches exactly this
    case; the embedding index (searches the full schema, not just what's
    in-scope) is kept as a fallback for when nothing in-scope is close.

    hallucinated_table, when known (e.g. `schools.cds` -> "schools"), breaks
    ties in favor of a same-table column: `schools.cds` and `satscores.cds`
    can tie on raw token overlap (both literally contain "cds"), but the
    writer almost certainly meant a column on the table it already named."""
    bad_tokens = _tokenize(bad_column)
    if not bad_tokens:
        return None
    best_ref, best_score = None, (0, False)
    for table, columns in final_schema.items():
        for column in columns:
            overlap = len(bad_tokens & _tokenize(column))
            if overlap == 0:
                continue
            score = (overlap, table == hallucinated_table)
            if score > best_score:
                best_ref, best_score = f"{table}.{column}", score
    return best_ref


def suggest_fix(embedding_index: SchemaEmbeddingIndex, db_id: str, bad_column: str, top_k: int = 3) -> list[str]:
    """Queries the schema embedding index for the real columns most similar
    to a hallucinated name -- the "search for the right replacement" step.
    Used as a fallback once _best_in_scope_match finds nothing, since this
    searches the whole database rather than just what's already in scope."""
    candidates = embedding_index.retrieve(bad_column, db_id=db_id, top_k=top_k)
    return [f"{c['table']}.{c['column']}" for c in candidates]


def build_repair_hint(
    sql: str,
    schema: DatabaseSchema,
    embedding_index: SchemaEmbeddingIndex | None,
    final_schema: dict[str, list[str]] | None = None,
) -> str | None:
    """Returns a feedback string for the writer's REFINE step, or None if no
    hallucination was found. final_schema, when given, is checked first for a
    fix suggestion (see _best_in_scope_match) before falling back to the
    embedding index's unrestricted search."""
    hallucinations = find_hallucinations(sql, schema)
    if not hallucinations:
        return None
    parts = []
    for table, column in hallucinations:
        ref = f"{table}.{column}" if table else column
        in_scope_match = _best_in_scope_match(column, final_schema, table) if final_schema else None
        if in_scope_match:
            parts.append(f"`{ref}` does not exist in the schema. Use `{in_scope_match}` instead.")
            continue
        parts.append(f"`{ref}` does not exist in the schema.")
        if embedding_index is not None:
            suggestions = suggest_fix(embedding_index, schema.db_id, column)
            if suggestions:
                parts[-1] += f" Did you mean one of: {', '.join(suggestions)}?"
    return " ".join(parts)
