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
from src.execution.sql_analysis import extract_referenced_tables_columns, referenced_tables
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


def _singular(token: str) -> str:
    """Crude depluralisation for identifier matching only. `student_club`'s real
    table is `member` and the writer emits `members`; plural forms dominate
    BIRD-train's 69 databases, so a model fine-tuned on them reaches for the
    plural even when the schema in front of it says otherwise. Guards against
    mangling words that merely end in s ("address", "status")."""
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _key(name: str) -> frozenset[str]:
    """Order-insensitive, plural-insensitive token key for identifier matching."""
    return frozenset(_singular(t) for t in _tokenize(name))


def resolve_table(bad_table: str, schema: DatabaseSchema) -> str | None:
    """Real table whose token key matches a hallucinated table name, or None if
    no match or an ambiguous one. `_best_in_scope_match` only ever resolved
    columns, so a hallucinated *table* was left entirely to the model to fix --
    and the model demonstrably doesn't."""
    if not bad_table:
        return None
    target = _key(bad_table)
    if not target:
        return None
    matches = {t.name for t in schema.tables if _key(t.name) == target}
    return matches.pop() if len(matches) == 1 else None


def resolve_column(bad_column: str, table: str | None, schema: DatabaseSchema) -> str | None:
    """Real column matching a hallucinated name by token key. Restricted to the
    named table when one is known, else the whole schema, and only returned when
    unambiguous -- a wrong rewrite is worse than no rewrite, since it converts a
    loud failure into a silently incorrect answer."""
    target = _key(bad_column)
    if not target:
        return None
    candidates = schema.tables
    if table:
        candidates = [t for t in schema.tables if t.name.lower() == table.lower()] or schema.tables
    matches = {c.name for t in candidates for c in t.columns if _key(c.name) == target}
    return matches.pop() if len(matches) == 1 else None


def fix_backticked_literals(sql: str, schema: DatabaseSchema) -> tuple[str, list[str]]:
    """Rewrites `X` -> 'X' where X is backtick-quoted, compared with =/LIKE/IN,
    and matches no real column.

    The mirror image of fix_misquoted_identifiers' case 1: that one handles a
    column name wrongly wrapped in single quotes (making it a string literal);
    this handles a string literal wrongly wrapped in backticks (making it an
    identifier). Observed post-SFT as ``WHERE T2.Diagnosis = `RA` ``, which
    fails with "no such column: RA". Safe because a backticked token that
    matches no column reachable from this query cannot be a valid identifier
    reference -- there is no other correct reading.

    The in-scope restriction is load-bearing, not defensive: `RA` *is* a real
    column of `Laboratory` in thrombosis_prediction, while the query joins only
    Patient and Examination. Checking the whole database protects an identifier
    that cannot resolve here and leaves the query broken, so the candidate set
    is the columns of the tables this query actually references."""
    referenced_tables = {t.lower() for t, _ in extract_referenced_tables_columns(sql) if t}
    in_scope = [
        t for t in schema.tables
        if not referenced_tables or t.name.lower() in referenced_tables
    ] or schema.tables
    real_columns = {c.name.lower() for t in in_scope for c in t.columns}
    fixes: list[str] = []

    def replace(match: re.Match) -> str:
        value = match.group(2)
        if value.lower() in real_columns:
            return match.group(0)
        fixes.append(value)
        return f"{match.group(1)}'{value}'"

    fixed = re.sub(r"(=|<>|!=|\bLIKE\b|\bIN\b)\s*`([^`]+)`", replace, sql, flags=re.IGNORECASE)
    return fixed, fixes


def autofix_hallucinations(
    sql: str, schema: DatabaseSchema, final_schema: dict[str, list[str]] | None = None
) -> tuple[str, list[str]]:
    """Rewrites hallucinated table/column references to their unambiguous real
    counterparts, instead of describing them to the model and hoping.

    Rationale for departing from APEX-SQL here: its REFINE step hands the writer
    a description of the error and asks for a corrected query. Measured on this
    stack that path converts at 0% -- 15 questions entered a retry post-SFT and
    none came out correct, and `repeated_prior_sql` fired 14 times, i.e. the
    model re-emits the same wrong query even when shown it and told not to. Every
    intervention that has worked in this project replaced a model judgement with
    a deterministic mechanism; this is that same move applied to identifier
    repair.

    Only unambiguous matches are applied (see resolve_table/resolve_column). A
    hallucination with no confident match is left alone for build_repair_hint,
    so the model still gets its chance on the genuinely uncertain cases.
    """
    fixed, fixes = fix_backticked_literals(sql, schema)
    fixes = [f"literal:{f}" for f in fixes]

    # Table-only pass, before the pair loop below.
    #
    # find_hallucinations works from extract_referenced_tables_columns, which
    # yields (table, column) *pairs* -- so a hallucinated table that names no
    # column is invisible to it. `SELECT * FROM members` produced an empty
    # reference set and sailed through unrepaired even though resolve_table
    # maps members -> member confidently. Running this first also means the
    # pair loop sees corrected table names when it resolves columns.
    real_tables = {t.name.lower() for t in schema.tables}
    for table in referenced_tables(fixed):
        if table.lower() in real_tables:
            continue
        real_table = resolve_table(table, schema)
        if real_table and real_table.lower() != table.lower():
            fixed = re.sub(rf"(?<![`\w.]){re.escape(table)}(?![`\w])", real_table, fixed)
            fixes.append(f"{table}->{real_table}")

    for table, column in find_hallucinations(fixed, schema):
        real_table = resolve_table(table, schema) if table else None
        if real_table and real_table.lower() != table.lower():
            fixed = re.sub(rf"(?<![`\w.]){re.escape(table)}(?![`\w])", real_table, fixed)
            fixes.append(f"{table}->{real_table}")
            table = real_table

        real_column = resolve_column(column, table, schema)
        if real_column and real_column.lower() != column.lower():
            fixed = re.sub(rf"(?<![`\w.]){re.escape(column)}(?![`\w])", real_column, fixed)
            fixes.append(f"{column}->{real_column}")

    return fixed, fixes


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
