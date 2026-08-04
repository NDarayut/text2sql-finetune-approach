"""The writer's EXPLORE/REFINE/SQL/CONFIRM loop (APEX-SQL) plus the shared
repair loop (execute -> hallucination check -> semantic CONFIRM -> retry,
Enterprise's validate/search/fix folded into REFINE's feedback).

One round = SQL (generate) -> execute -> [hallucination check ->] CONFIRM.
EXPLORE runs once up front, not per round (APEX-SQL treats it as a
disambiguation step before writing, not a per-retry step). REFINE is
implicit: each round after the first passes the previous round's concrete
failure (execution error, hallucination hint, or CONFIRM's stated issue)
back into the SQL-generation prompt as feedback, rather than being a
separate LLM call of its own -- collapsing REFINE into SQL's prompt keeps
this to one LLM call per round instead of two, which matters for a 7B
backbone's per-question latency budget.
"""

from __future__ import annotations

from collections import Counter

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient, call_json
from src.repair.hallucination import build_repair_hint, fix_misquoted_identifiers
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer import prompts
from src.writer.guidance import retrieve_guidance
from src.writer.types import WriterResult

CONFIRM_SAMPLE_ROWS = 5


def _extract_sql(parsed: dict | list | None, fallback: str = "") -> str:
    if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
        return parsed["sql"].strip()
    return fallback


def _value_docs(schema: DatabaseSchema) -> dict[tuple[str, str], str]:
    """Benchmark-documented value encodings, keyed case-insensitively so the
    writer can be told what a categorical column's literals actually look like
    instead of guessing them (see prompts.format_schema)."""
    return {
        (table.name.lower(), col.name.lower()): col.value_description
        for table in schema.tables
        for col in table.columns
        if col.value_description
    }


def explore(
    client: LLMClient, executor: SQLExecutor, db_id: str, question: str, evidence: str | None,
    final_schema: dict[str, list[str]], value_docs: dict[tuple[str, str], str] | None = None,
) -> tuple[str, int]:
    messages = prompts.explore_prompt(question, evidence, final_schema, value_docs)
    parsed, calls = call_json(client, messages)
    queries = parsed.get("queries", []) if isinstance(parsed, dict) else []
    if not queries:
        return "(no exploration performed)", calls

    lines = []
    for q in queries[:2]:
        if not isinstance(q, str):
            continue
        result = executor.execute(q, db_id=db_id, row_limit=10)
        if result.success:
            lines.append(f"`{q}` -> {result.rows}")
        else:
            lines.append(f"`{q}` -> ERROR: {result.error}")
    summary = "Exploratory query results:\n" + "\n".join(lines) if lines else "(no exploration performed)"
    return summary, calls


def _result_signature(result) -> tuple:
    """Order-independent multiset of result rows -- the same equality BIRD's
    scorer uses (eval/harness/scoring.exact_match_ex), so two candidates 'agree'
    here exactly when they would score identically."""
    return tuple(sorted(Counter(tuple(row) for row in result.rows).items()))


def self_consistent_sql(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    messages: list[dict],
    n_samples: int,
    temperature: float,
) -> tuple[str, int, str]:
    """Draws n independent samples and returns the SQL whose executed result
    the most samples agree on.

    Replaces sequential self-correction for small backbones. Measured on the
    stratified 44: 61% of questions exhausted all three refine rounds and
    *none* of those were correct, i.e. the retry path converts at 0% -- a 7B
    asked to fix its own query mostly re-emits a variant of the same wrong
    one. Independent samples exploit the diversity the model does have rather
    than the self-assessment it does not, and voting on the executed result
    (not the SQL text) means syntactically different but semantically
    equivalent queries reinforce each other.

    Ties break toward the earliest sample, which is the lowest-temperature-like
    draw in practice. Non-executing candidates are dropped before voting, so a
    query that errors can never win.
    """
    counts: Counter = Counter()
    by_signature: dict[tuple, str] = {}
    calls = 0
    for i in range(n_samples):
        parsed, c = call_json(client, messages, temperature=temperature if i else 0.0)
        calls += c
        sql = _extract_sql(parsed)
        if not sql:
            continue
        sql, _ = fix_misquoted_identifiers(sql, schema)
        result = executor.execute(sql, db_id=schema.db_id)
        if not result.success:
            continue
        signature = _result_signature(result)
        counts[signature] += 1
        by_signature.setdefault(signature, sql)

    if not counts:
        return "", calls, "no_executable_candidate"
    signature, votes = counts.most_common(1)[0]
    return by_signature[signature], calls, f"vote:{votes}/{n_samples}"


def run_writer(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    final_schema: dict[str, list[str]],
    question: str,
    evidence: str | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    max_rounds: int = 3,
    self_consistency_n: int = 1,
    self_consistency_temperature: float = 0.6,
) -> WriterResult:
    """self_consistency_n > 1 replaces the sequential refine loop with n
    independent samples voted on by executed result (see self_consistent_sql)."""
    stage_trace: list[str] = []
    total_calls = 0

    guidance_tips = retrieve_guidance(question, evidence)
    stage_trace.append(f"guidance:{len(guidance_tips)} tips")

    value_docs = _value_docs(schema)
    exploration_summary, calls = explore(
        client, executor, schema.db_id, question, evidence, final_schema, value_docs
    )
    total_calls += calls
    stage_trace.append(f"explore:{'ran' if 'no exploration' not in exploration_summary else 'skipped'}")

    if self_consistency_n > 1:
        messages = prompts.sql_generation_prompt(
            question, evidence, final_schema, guidance_tips, exploration_summary, None, value_docs
        )
        sql, calls, note = self_consistent_sql(
            client, executor, schema, messages, self_consistency_n, self_consistency_temperature
        )
        total_calls += calls
        stage_trace.append(f"self_consistency:{note}")
        return WriterResult(
            sql=sql, confirmed=bool(sql), num_llm_calls=total_calls,
            num_exploration_rounds=1, stage_trace=stage_trace,
        )

    feedback: str | None = None
    last_sql = ""
    best_executed_sql = ""
    best_executed_round = 0
    for round_num in range(1, max_rounds + 1):
        messages = prompts.sql_generation_prompt(
            question, evidence, final_schema, guidance_tips, exploration_summary, feedback, value_docs
        )
        parsed, calls = call_json(client, messages)
        total_calls += calls
        sql = _extract_sql(parsed, fallback=last_sql)
        if not sql:
            stage_trace.append(f"round{round_num}:sql_generation_failed")
            continue

        sql, fixed_columns = fix_misquoted_identifiers(sql, schema)
        if fixed_columns:
            stage_trace.append(f"round{round_num}:auto_fixed_quoting:{fixed_columns}")
        last_sql = sql

        hallucination_hint = build_repair_hint(sql, schema, embedding_index, final_schema)
        if hallucination_hint:
            feedback = hallucination_hint
            stage_trace.append(f"round{round_num}:hallucination_detected")
            continue

        result = executor.execute(sql, db_id=schema.db_id)
        if not result.success:
            feedback = f"Execution error: {result.error}"
            stage_trace.append(f"round{round_num}:execution_error")
            continue

        best_executed_sql = sql
        best_executed_round = round_num

        confirm_messages = prompts.confirm_prompt(
            question, evidence, sql, result.columns, result.rows[:CONFIRM_SAMPLE_ROWS]
        )
        confirm_parsed, calls = call_json(client, confirm_messages)
        total_calls += calls
        confirmed = bool(confirm_parsed.get("confirmed")) if isinstance(confirm_parsed, dict) else True
        issue = confirm_parsed.get("issue", "") if isinstance(confirm_parsed, dict) else ""

        if confirmed:
            stage_trace.append(f"round{round_num}:confirmed")
            return WriterResult(
                sql=sql, confirmed=True, num_llm_calls=total_calls,
                num_exploration_rounds=round_num, stage_trace=stage_trace,
            )

        feedback = issue or "Result did not answer the question as asked."
        stage_trace.append(f"round{round_num}:confirm_rejected")

    # exhausted retries -- best-effort return of the last query that actually
    # executed, rather than literally the final round's SQL: a later round
    # can regress (e.g. re-hallucinate a column a prior round had already
    # fixed) after an earlier round already produced something that ran
    # cleanly, and blindly trusting "last" discards that better candidate.
    stage_trace.append("max_rounds_exhausted")
    final_sql = best_executed_sql or last_sql
    if best_executed_sql and best_executed_sql != last_sql:
        stage_trace.append(f"reverted_to_round{best_executed_round}_last_executable")
    return WriterResult(
        sql=final_sql, confirmed=False, num_llm_calls=total_calls,
        num_exploration_rounds=max_rounds, stage_trace=stage_trace,
    )
