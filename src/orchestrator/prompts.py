"""Prompt templates for the orchestrator's H-V (hypothesis-verification)
loop, adapted from APEX-SQL's schema-linking stage (Logical Planning ->
Dual-Pathway Pruning -> Semantic Linking -> Parallel Data Profiling ->
Global Synthesis) for a 7B general-purpose backbone. All stages that produce
structured output are asked for a single JSON object/array and parsed via
src.llm.client.parse_json_response.
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a careful database schema-linking assistant. You never invent "
    "table or column names that were not given to you. You always respond "
    "with valid JSON only, no prose outside the JSON."
)


def format_schema_brief(tables: dict[str, list[str]]) -> str:
    """tables: {table_name: [column_name, ...]}. No sample values/types --
    kept brief so the full schema fits comfortably for a 7B model."""
    lines = []
    for table, columns in tables.items():
        lines.append(f"- {table}({', '.join(columns)})")
    return "\n".join(lines)


def logical_planning_prompt(question: str, evidence: str | None) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    user = f"""Question: {question}{evidence_line}

Without looking at any database schema, decompose this question into the
distinct pieces of information a SQL query would need to retrieve or compute
(e.g. entities involved, filters/conditions, aggregations, groupings, sort
order). List each as a short phrase.

Respond as JSON: {{"subgoals": ["...", "..."]}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def dual_pathway_pruning_prompt(
    question: str, evidence: str | None, plan_subgoals: list[str], tables: dict[str, list[str]], pathway: str
) -> list[dict]:
    """pathway is "keep" or "delete". Two independent calls (per APEX-SQL's
    dual-pathway design) rather than one call doing both, so each pass stays
    single-purpose and errs in only one direction."""
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    subgoals_text = "\n".join(f"- {s}" for s in plan_subgoals)
    schema_text = format_schema_brief(tables)

    if pathway == "keep":
        instruction = (
            "List every table that is OBVIOUSLY relevant -- clearly needed to "
            "answer this question. Be conservative: only list a table here if "
            "you are confident it is needed. It is fine (and expected) for this "
            "list to be incomplete; a separate pass handles borderline cases."
        )
        key = "keep_tables"
    else:
        instruction = (
            "List every table that is OBVIOUSLY irrelevant -- has nothing to do "
            "with this question at all. Be conservative: only list a table here "
            "if you are confident it can be safely ignored. When in doubt, do "
            "NOT list it (a false exclusion is worse than an unnecessary table)."
        )
        key = "delete_tables"

    user = f"""Question: {question}{evidence_line}

What the query needs to compute:
{subgoals_text}

Database tables (name(columns)):
{schema_text}

{instruction}

Respond as JSON: {{"{key}": ["table_name", "..."]}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def semantic_linking_prompt(
    question: str,
    evidence: str | None,
    tables: dict[str, list[str]],
    embedding_hints: list[str],
) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    schema_text = format_schema_brief(tables)
    hints_text = (
        "\nColumns an embedding-similarity search rated most relevant to this "
        f"question (a hint, not ground truth -- it can miss real gold columns): {', '.join(embedding_hints)}"
        if embedding_hints
        else ""
    )

    user = f"""Question: {question}{evidence_line}

Surviving candidate tables (name(columns)):
{schema_text}
{hints_text}

For EACH table above, hypothesize its functional role in answering this
question, which of its columns are actually needed, and propose 1-2 simple
exploratory SQL queries (e.g. SELECT DISTINCT col FROM table LIMIT 5, or
SELECT MIN(col), MAX(col) FROM table) that would let you verify your
hypothesis against real data in that table (e.g. confirm a column's value
format, or that a filter value actually occurs). Only reference tables and
columns listed above -- never invent names.

Respond as JSON:
{{"hypotheses": [
  {{"table": "...", "functional_role": "...", "candidate_columns": ["..."], "profiling_queries": ["SELECT ..."]}}
]}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def global_synthesis_prompt(
    question: str,
    evidence: str | None,
    hypotheses_summary: str,
    profiling_summary: str,
) -> list[dict]:
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    user = f"""Question: {question}{evidence_line}

Table hypotheses from schema analysis:
{hypotheses_summary}

Real data observed by profiling queries (verifies or refutes the hypotheses above):
{profiling_summary}

Using the hypotheses AND the real profiling observations together, produce
the FINAL confirmed set of tables and columns needed to answer the question.
Include a table only if it is actually needed; include a column only if it
is actually needed (for selection, filtering, joining, grouping, or
ordering). Only reference tables/columns that appeared above -- never invent
names. If profiling revealed a hypothesis was wrong, drop it.

Respond as JSON: {{"final_schema": {{"table_name": ["column1", "column2"]}}}}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
