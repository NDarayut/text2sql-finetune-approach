"""The writer's EXPLORE/REFINE/SQL/CONFIRM loop (APEX-SQL) plus the shared
repair loop (execute -> hallucination check -> semantic CONFIRM -> retry,
Enterprise's validate/search/fix folded into REFINE's feedback).

One round = SQL (generate) -> execute -> [hallucination check ->] CONFIRM.
EXPLORE runs once up front, not per round (APEX-SQL treats it as a
disambiguation step before writing, not a per-retry step). REFINE is
implicit: each round after the first passes the full history of rejected
attempts -- each one's SQL *and* its concrete failure (execution error,
hallucination hint, or CONFIRM's stated issue) -- back into the
SQL-generation prompt, rather than being a separate LLM call of its own.
Collapsing REFINE into SQL's prompt keeps this to one LLM call per round
instead of two, which matters for a 7B backbone's per-question latency
budget.

Note on the attempt history: an earlier version passed only the failure
description and not the SQL, which made round 2's prompt identical to round
1's but for one sentence -- and with greedy decoding that reproduces the
same query. That is the mechanical cause of the 0% retry conversion rate
measured in Phase 4, so both the attempt SQL and a non-zero retry
temperature are load-bearing here, not stylistic.
"""

from __future__ import annotations

from collections import Counter

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient, call_json
from src.repair.hallucination import (
    autofix_hallucinations,
    build_repair_hint,
    fix_misquoted_identifiers,
)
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


def _result_signature(result) -> frozenset:
    """Order-independent multiset of result rows -- the same equality BIRD's
    scorer uses (eval/harness/scoring.exact_match_ex), so two candidates 'agree'
    here exactly when they would score identically.

    A frozenset of (row, count) pairs rather than a sorted tuple: sorting the
    rows raises TypeError the moment a result column mixes NULL with text
    (`'<' not supported between instances of 'str' and 'NoneType'`), which any
    LEFT JOIN or sparse column can produce. Set equality is the multiset
    equality we actually want, and it never compares two rows to each other.
    """
    return frozenset(Counter(tuple(row) for row in result.rows).items())


def self_consistent_sql(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    messages: list[dict],
    n_samples: int,
    temperature: float,
) -> tuple[str, int, str, list[str]]:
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
    candidates: list[str] = []
    calls = 0
    for i in range(n_samples):
        parsed, c = call_json(client, messages, temperature=temperature if i else 0.0)
        calls += c
        sql = _extract_sql(parsed)
        if not sql:
            continue
        sql, _ = fix_misquoted_identifiers(sql, schema)
        if sql not in candidates:
            candidates.append(sql)
        result = executor.execute(sql, db_id=schema.db_id)
        if not result.success:
            continue
        signature = _result_signature(result)
        counts[signature] += 1
        by_signature.setdefault(signature, sql)

    if not counts:
        return "", calls, "no_executable_candidate", candidates
    signature, votes = counts.most_common(1)[0]
    return by_signature[signature], calls, f"vote:{votes}/{n_samples}", candidates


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
    retry_temperature: float = 0.3,
    exhausted_fallback: str = "first",
    use_confirm: bool = False,
) -> WriterResult:
    """self_consistency_n > 1 replaces the sequential refine loop with n
    independent samples voted on by executed result (see self_consistent_sql).

    retry_temperature applies to rounds after the first. Round 1 stays greedy;
    once an attempt has been rejected, greedy decoding on a barely-changed
    prompt is what produced the loop's 0% retry conversion, so later rounds are
    sampled to give the model room to leave a wrong basin.

    exhausted_fallback picks which executable candidate is returned when all
    rounds are used up: "first" (the earliest query that ran cleanly) or "last".
    It was effectively "last" before. "first" is the better prior because 8 of 9
    correct answers on the stratified 44 confirmed on round 1, so a CONFIRM
    false-rejection of a correct round-1 query was unrecoverable -- a later,
    worse-but-executable query silently replaced it. Kept as a parameter because
    which is better is an empirical question worth A/B-ing, not a certainty."""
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
        sql, calls, note, candidates = self_consistent_sql(
            client, executor, schema, messages, self_consistency_n, self_consistency_temperature
        )
        total_calls += calls
        stage_trace.append(f"self_consistency:{note}")
        return WriterResult(
            sql=sql, confirmed=bool(sql), num_llm_calls=total_calls,
            num_exploration_rounds=1, stage_trace=stage_trace,
            candidate_sqls=candidates,
        )

    # (sql, why_it_was_rejected) for every round already tried, fed forward in
    # full so the model can see -- and be told not to repeat -- its own work.
    attempts: list[tuple[str, str]] = []
    candidates: list[str] = []
    last_sql = ""
    executed_sqls: list[tuple[int, str]] = []  # (round, sql) that ran cleanly
    for round_num in range(1, max_rounds + 1):
        messages = prompts.sql_generation_prompt(
            question, evidence, final_schema, guidance_tips, exploration_summary,
            attempts or None, value_docs,
        )
        parsed, calls = call_json(
            client, messages, temperature=0.0 if round_num == 1 else retry_temperature
        )
        total_calls += calls
        sql = _extract_sql(parsed, fallback=last_sql)
        if not sql:
            stage_trace.append(f"round{round_num}:sql_generation_failed")
            continue

        sql, fixed_columns = fix_misquoted_identifiers(sql, schema)
        if fixed_columns:
            stage_trace.append(f"round{round_num}:auto_fixed_quoting:{fixed_columns}")

        # Repair unambiguous identifier hallucinations in place rather than
        # describing them to the model. APEX-SQL's REFINE hands the writer the
        # error and asks for a corrected query; measured here that converts at
        # 0% (15 questions entered a retry post-SFT, none came out correct),
        # while the model re-emits its own rejected query 14 times out of 88.
        # Fixing in place also means a repairable query executes this round
        # instead of spending a retry to arrive back at the same place.
        sql, auto_fixes = autofix_hallucinations(sql, schema, final_schema)
        if auto_fixes:
            stage_trace.append(f"round{round_num}:autofixed_identifiers:{auto_fixes}")

        last_sql = sql
        if sql not in candidates:
            candidates.append(sql)

        # a retry that reproduces an already-rejected query has learned nothing;
        # logged so the fix above can be measured rather than assumed effective
        if any(sql == prior_sql for prior_sql, _ in attempts):
            stage_trace.append(f"round{round_num}:repeated_prior_sql")

        hallucination_hint = build_repair_hint(sql, schema, embedding_index, final_schema)
        if hallucination_hint:
            attempts.append((sql, hallucination_hint))
            stage_trace.append(f"round{round_num}:hallucination_detected")
            continue

        result = executor.execute(sql, db_id=schema.db_id)
        if not result.success:
            attempts.append((sql, f"It failed to execute: {result.error}"))
            stage_trace.append(f"round{round_num}:execution_error")
            continue

        executed_sqls.append((round_num, sql))

        # Default: accept the first cleanly-executing query and skip CONFIRM.
        # Measured on the stratified 44 -- with and without CONFIRM scored the
        # *identical set* of 14 questions, so it changed no outcome at all while
        # costing 21% more LLM calls (9.50 -> 7.55) and 38% more latency. It
        # rejected 39 times against 20 confirmations, including rejecting one
        # correct answer three rounds running. Kept behind a flag rather than
        # deleted so the APEX-SQL stage can be re-enabled against a trained
        # writer in Phase 6, where its calibration may differ.
        if not use_confirm:
            stage_trace.append(f"round{round_num}:accepted_without_confirm")
            return WriterResult(
                sql=sql, confirmed=True, num_llm_calls=total_calls,
                num_exploration_rounds=round_num, stage_trace=stage_trace,
                candidate_sqls=candidates,
            )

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
                candidate_sqls=candidates,
            )

        attempts.append((sql, issue or "It ran, but the result did not answer the question as asked."))
        stage_trace.append(f"round{round_num}:confirm_rejected")

    # Exhausted retries. Every candidate here ran cleanly and was rejected by
    # CONFIRM, so the choice is which uncalibrated rejection to disbelieve; see
    # the exhausted_fallback docstring for why "first" is the default.
    stage_trace.append("max_rounds_exhausted")
    if executed_sqls:
        chosen_round, final_sql = executed_sqls[0] if exhausted_fallback == "first" else executed_sqls[-1]
        if final_sql != last_sql:
            stage_trace.append(f"fallback_{exhausted_fallback}_executable:round{chosen_round}")
    else:
        final_sql = last_sql
        stage_trace.append("fallback_no_executable_candidate")
    return WriterResult(
        sql=final_sql, confirmed=False, num_llm_calls=total_calls,
        num_exploration_rounds=max_rounds, stage_trace=stage_trace,
        candidate_sqls=candidates,
    )
