"""CREATE TABLE schema rendering and <think>/<answer> generation prompt, i.e.
the input format CSC-SQL (arXiv:2505.13271) and OmniSQL use on this exact
backbone (Qwen2.5-Coder-7B-Instruct).

This exists to replicate a published baseline before layering our own
machinery back on. Two deliberate departures from src/writer/prompts.py, both
of which are plausible causes of the ~21-point gap between our 40.9% and the
paper's 62.18% SC@8 on the same weights:

1. DDL instead of a bullet list. `prompts.format_schema` renders
   `- schools(CDSCode, District, ...)` and discards the dtype, primary key,
   foreign key and sample values that `introspect` already collected. Qwen2.5
   *Coder* is pretrained on real SQL, so CREATE TABLE is in-distribution and a
   bullet list is not -- and FOREIGN KEY lines state the join paths outright,
   which is the failure mode we built PK/FK injection to patch downstream.

2. Reasoning instead of JSON mode. Our generation call forces
   `{"sql": ...}` under response_format=json_object, which suppresses
   chain-of-thought entirely; the paper's outputs derive the query over several
   paragraphs first. Constrained decoding may also cost quality on its own.

Neither claim is established -- that is what the replication run measures.
"""

from __future__ import annotations

import re

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema

MAX_COMMENT_CHARS = 200
DISTINCT_SCAN_LIMIT = 50_000


def collect_distinct_values(
    executor: SQLExecutor,
    schema: DatabaseSchema,
    max_values: int = 3,
    scan_limit: int = DISTINCT_SCAN_LIMIT,
) -> dict[tuple[str, str], list]:
    """Representative values per column, for the DDL comments.

    Distinct values rather than `introspect`'s first-N-rows, because the point
    of showing values is to reveal a categorical column's encoding -- that
    `Virtual` takes 'F'/'V' and not 'Yes'/'No' -- and the first three rows of a
    sorted table routinely show the same value three times.

    The bounded subquery is load-bearing: `SELECT DISTINCT col FROM table` is a
    full scan, which is what stalled the SFT corpus build on BIRD-train's 4.9GB
    tables. Capping the scan makes this instant at a negligible cost in
    representativeness.
    """
    values: dict[tuple[str, str], list] = {}
    for table in schema.tables:
        for col in table.columns:
            query = (
                f'SELECT DISTINCT "{col.name}" FROM '
                f'(SELECT "{col.name}" FROM "{table.name}" LIMIT {scan_limit}) '
                f'WHERE "{col.name}" IS NOT NULL LIMIT {max_values}'
            )
            result = executor.execute(query, db_id=schema.db_id)
            if result.success:
                values[(table.name.lower(), col.name.lower())] = [row[0] for row in result.rows]
    return values


def _comment(col, distinct: list | None) -> str:
    """Column description, value encoding, and example values -- the three
    comment fields the paper's schema representation carries."""
    parts = []
    if col.description and col.description.strip().lower() != col.name.strip().lower():
        parts.append(" ".join(col.description.split()))
    if col.value_description:
        parts.append("values: " + " ".join(col.value_description.split()))
    if distinct:
        rendered = ", ".join(repr(v) for v in distinct)
        parts.append(f"examples: {rendered}")
    if not parts:
        return ""
    text = "; ".join(parts)
    return " -- " + text[:MAX_COMMENT_CHARS]


def format_schema_ddl(
    schema: DatabaseSchema,
    final_schema: dict[str, list[str]] | None = None,
    distinct_values: dict[tuple[str, str], list] | None = None,
) -> str:
    """Renders CREATE TABLE statements. final_schema restricts which
    tables/columns appear (None = the whole database, which is what the
    replication baseline uses); foreign keys are emitted only when both ends
    survive that restriction, so the DDL never references a dropped table."""
    kept: dict[str, set[str]] | None = None
    if final_schema is not None:
        kept = {t.lower(): {c.lower() for c in cols} for t, cols in final_schema.items()}

    blocks = []
    for table in schema.tables:
        if kept is not None and table.name.lower() not in kept:
            continue
        cols = [
            c for c in table.columns
            if kept is None or c.name.lower() in kept[table.name.lower()]
        ]
        if not cols:
            continue

        lines = []
        for col in cols:
            pk = " PRIMARY KEY" if col.is_primary_key else ""
            comment = _comment(col, (distinct_values or {}).get((table.name.lower(), col.name.lower())))
            lines.append(f"  \"{col.name}\" {col.dtype}{pk},{comment}")

        for from_col, ref_table, ref_col in table.foreign_keys:
            if kept is not None:
                if ref_table.lower() not in kept:
                    continue
                if from_col.lower() not in kept[table.name.lower()]:
                    continue
                # ref_col is None when the FK targets the referenced table's PK
                # implicitly (SQLite allows omitting it); the table check suffices.
                if ref_col is not None and ref_col.lower() not in kept[ref_table.lower()]:
                    continue
            lines.append(f'  FOREIGN KEY ("{from_col}") REFERENCES "{ref_table}"("{ref_col}"),')

        body = "\n".join(lines).rstrip(",")
        # strip the trailing comma of the last line without eating a comment
        body = re.sub(r",(\s*(?:--[^\n]*)?)$", r"\1", body)
        blocks.append(f'CREATE TABLE "{table.name}" (\n{body}\n);')
    return "\n\n".join(blocks)


DDL_SYSTEM_PROMPT = (
    "You are an expert SQLite data analyst. Given a database schema and a "
    "question, you reason step by step and then write one correct SQLite query."
)


def ddl_sql_prompt(question: str, evidence: str | None, ddl: str,
                   value_hints: str = "") -> list[dict]:
    """The paper's generation format: free-form reasoning inside <think>, the
    final query alone inside <answer>. No JSON, no response_format.

    value_hints (schema_index.value_index.render_value_hints) is appended after
    the schema when given; empty leaves the prompt byte-identical to before."""
    evidence_line = f"\nHint: {evidence}" if evidence else ""
    hints_block = f"\n\n{value_hints}" if value_hints else ""
    user = f"""Database schema:

{ddl}{hints_block}

Question: {question}{evidence_line}

Think through the problem step by step inside <think> </think> tags: identify \
the tables and columns you need, the join path between them, and the filters \
and aggregation the question asks for. Then give the final SQLite query, and \
nothing else, inside <answer> </answer> tags.

<think>"""
    return [
        {"role": "system", "content": DDL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:sql)?(.*?)```", re.DOTALL | re.IGNORECASE)
_SELECT_RE = re.compile(r"\b(WITH|SELECT)\b.*", re.DOTALL | re.IGNORECASE)


def parse_think_answer(text: str) -> str:
    """Pulls the SQL out of a <think>/<answer> completion.

    Falls back through a code fence and then a bare SELECT/WITH, because a 7B
    drops the closing tag often enough that strict parsing would score
    formatting failures as SQL failures and understate the baseline we are
    trying to reproduce.
    """
    match = _ANSWER_RE.search(text)
    candidate = match.group(1) if match else text
    if "<answer>" in candidate.lower() and not match:
        candidate = candidate.lower().split("<answer>", 1)[1]

    fence = _FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1)

    select = _SELECT_RE.search(candidate)
    if not select:
        return ""
    sql = select.group(0).strip()
    # a trailing </answer> survives when the fallback path was taken
    sql = re.split(r"</answer>|</think>", sql, flags=re.IGNORECASE)[0].strip()
    return sql.rstrip(";").strip()
