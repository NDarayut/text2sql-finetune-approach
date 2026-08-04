"""Prompt templates for the writer's EXPLORE/REFINE/SQL/CONFIRM loop
(APEX-SQL) plus the hallucination-repair fix step (Enterprise paper's
validate -> search -> fix pattern, see src/repair/hallucination.py)."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an expert SQLite query writer. You only reference tables and "
    "columns that are explicitly given to you. You always respond with "
    "valid JSON only, no prose outside the JSON."
)


MAX_VALUE_DOC_CHARS = 220


def format_schema(
    final_schema: dict[str, list[str]], value_docs: dict[tuple[str, str], str] | None = None
) -> str:
    """Renders the in-scope schema, annotating columns whose *encoding* the
    benchmark documents (BIRD's value_description; see bird_descriptions).

    Only value docs are inlined, not full column prose: the writer's observed
    failure mode is inventing filter literals for categorical columns -- e.g.
    emitting `Virtual = 'Yes'` where BIRD documents "F = Exclusively Virtual"
    -- which is precisely what a value doc answers, whereas column prose would
    multiply prompt length for a problem the column name usually covers.
    """
    lines = []
    for table, cols in final_schema.items():
        lines.append(f"- {table}({', '.join(cols)})")
        for col in cols:
            doc = (value_docs or {}).get((table.lower(), col.lower()))
            if doc:
                flattened = " ".join(doc.split())
                lines.append(f"    {col} values: {flattened[:MAX_VALUE_DOC_CHARS]}")
    return "\n".join(lines)


def explore_prompt(
    question: str,
    evidence: str | None,
    final_schema: dict[str, list[str]],
    value_docs: dict[tuple[str, str], str] | None = None,
) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    user = f"""Question: {question}{evidence_line}

Relevant schema:
{format_schema(final_schema, value_docs)}

Before writing the final SQL query, decide if you need to inspect any real
data first to disambiguate something (e.g. the exact spelling/casing of a
filter value, whether a column is nullable, what a categorical column's
distinct values look like). If so, propose up to 2 simple exploratory SQL
queries (e.g. SELECT DISTINCT col FROM table LIMIT 10). If you're already
confident, propose zero queries.

Respond as JSON: {{"queries": ["SELECT ...", ...]}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def sql_generation_prompt(
    question: str,
    evidence: str | None,
    final_schema: dict[str, list[str]],
    guidance_tips: list[str],
    exploration_summary: str,
    feedback: str | None,
    value_docs: dict[tuple[str, str], str] | None = None,
) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    tips_text = "\n".join(f"- {t}" for t in guidance_tips)
    feedback_block = f"\n\nYour previous attempt had a problem: {feedback}\nFix it in this attempt." if feedback else ""

    user = f"""Question: {question}{evidence_line}

Schema (only use these tables/columns):
{format_schema(final_schema, value_docs)}

Relevant SQL writing tips:
{tips_text}

{exploration_summary}
{feedback_block}

Write a single SQLite SELECT query that answers the question.

Respond as JSON: {{"sql": "SELECT ..."}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def confirm_prompt(
    question: str, evidence: str | None, sql: str, columns: list[str], sample_rows: list
) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    user = f"""Question: {question}{evidence_line}

SQL executed: {sql}

Result columns: {columns}
Sample result rows (up to 5): {sample_rows}

Does this result actually answer the question -- right columns, right
granularity, right filters applied? Be strict: an empty result set, an
obviously wrong column being returned, or a count/aggregate that doesn't
match what was asked should NOT be confirmed.

Respond as JSON: {{"confirmed": true/false, "issue": "explanation if not confirmed, else empty string"}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
