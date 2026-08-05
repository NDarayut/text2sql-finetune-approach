"""The post-ablation writer: one LLM call, DDL schema in, reasoned SQL out.

Measured on the stratified 88 (`writer-base`, greedy, no pipeline of any kind):

    bullet schema + JSON output   33.0%   <- what we had
    DDL schema    + JSON output   37.5%
    bullet schema + <think>       37.5%
    DDL schema    + <think>       40.9%   <- this module

The two factors are additive (interaction -1.1%, zero within noise), and 40.9%
is exactly what the full APEX-SQL pipeline scores at 7.3 LLM calls per question.
So this path buys the entire pipeline's contribution for one call.

What is deliberately absent, and why:

    H-V loop    69% of pipeline compute, never beat a plain schema in any
                measurement; DDL now states the FK join graph outright, which
                was its main output.
    REFINE      0% conversion, measured three separate times (base model,
                post-prompt-fix, post-SFT).
    CONFIRM     scored an identical set of 14 questions with and without, at
                21% more LLM calls.
    EXPLORE     undecided, not deleted -- DDL carries example values now, which
                may subsume it. Left out here so its value can be measured as
                an addition rather than assumed.

What is kept: the deterministic repair layer. Every intervention that has worked
on this project replaced a model judgement with a mechanism, and repair is one.
Its value should shrink when the model can read real DDL; that is worth
measuring, not assuming.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient
from src.repair.hallucination import autofix_hallucinations, fix_misquoted_identifiers
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.ddl_prompt import (
    collect_distinct_values,
    ddl_sql_prompt,
    format_schema_ddl,
    parse_think_answer,
)
from src.writer.loop import _result_signature
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, fit_schema_to_budget
from src.writer.types import WriterResult

DEFAULT_MAX_TOKENS = 1024  # arm D's reasoning measured ~500 tokens


class DDLSchemaCache:
    """Per-database DDL rendering, built once and reused.

    `collect_distinct_values` issues one bounded query per column, which is
    cheap but not free, and the DDL text itself is identical for every question
    against the same database. Caching turns a per-question cost into a
    per-database one.
    """

    def __init__(self, executor: SQLExecutor, sample_values: int = 3):
        self.executor = executor
        self.sample_values = sample_values
        self._values: dict[str, dict] = {}

    def distinct_values(self, schema: DatabaseSchema) -> dict:
        if schema.db_id not in self._values:
            self._values[schema.db_id] = collect_distinct_values(
                self.executor, schema, max_values=self.sample_values
            )
        return self._values[schema.db_id]

    def render(self, schema: DatabaseSchema, final_schema: dict[str, list[str]] | None) -> str:
        return format_schema_ddl(schema, final_schema, self.distinct_values(schema))


def repair_sql(sql: str, schema: DatabaseSchema, final_schema: dict[str, list[str]]) -> tuple[str, list[str]]:
    """The deterministic repair layer: fix identifiers in place rather than
    describing the problem to the model and asking for a new query (which is
    REFINE, which converts at 0%)."""
    notes: list[str] = []
    sql, quoted = fix_misquoted_identifiers(sql, schema)
    if quoted:
        notes.append(f"requoted:{quoted}")
    sql, fixed = autofix_hallucinations(sql, schema, final_schema)
    if fixed:
        notes.append(f"autofixed:{fixed}")
    return sql, notes


def _effective_schema(schema: DatabaseSchema, final_schema: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Repair needs an explicit table->columns map; None means the whole DB."""
    if final_schema is not None:
        return final_schema
    return {t.name: [c.name for c in t.columns] for t in schema.tables}


@dataclass
class ResultGroup:
    """Candidates that returned identical rows, i.e. one distinct answer."""

    sql: str  # representative: the earliest-sampled member
    votes: int
    result: object  # ExecutionResult of the representative
    first_index: int


def group_by_result(
    sqls: list[str], executor: SQLExecutor, db_id: str
) -> tuple[list[ResultGroup], list[str]]:
    """Groups candidates by executed result, largest group first.

    Grouping is by result, not SQL text -- the same equality BIRD's scorer uses
    -- so two differently-written queries returning the same rows reinforce each
    other instead of splitting the vote. Non-executing candidates never form a
    group, so a broken query can never win. Ties break toward the earliest
    sampled candidate.

    Returns (groups, every distinct SQL seen) -- the second is what the harness
    scores for oracle-over-candidates.
    """
    candidates: list[str] = []
    counts: Counter = Counter()
    first_seen: dict = {}
    representative: dict = {}
    results: dict = {}

    for i, sql in enumerate(sqls):
        if not sql:
            continue
        if sql not in candidates:
            candidates.append(sql)
        result = executor.execute(sql, db_id=db_id)
        if not result.success:
            continue
        signature = _result_signature(result)
        counts[signature] += 1
        if signature not in representative:
            representative[signature] = sql
            first_seen[signature] = i
            results[signature] = result

    groups = [
        ResultGroup(representative[s], counts[s], results[s], first_seen[s])
        for s in sorted(counts, key=lambda s: (-counts[s], first_seen[s]))
    ]
    return groups, candidates


def _pick_by_vote(
    sqls: list[str], executor: SQLExecutor, db_id: str
) -> tuple[str, str, list[str]]:
    """Largest result group's representative, or -- when nothing executed -- the
    first parsed candidate, so the harness scores a real (wrong) query rather
    than an empty string, which would conflate "generated nothing" with
    "generated something broken"."""
    groups, candidates = group_by_result(sqls, executor, db_id)
    if not groups:
        return (candidates[0] if candidates else ""), "no_executable_candidate", candidates
    return groups[0].sql, f"vote:{groups[0].votes}/{len(sqls)}", candidates


def run_ddl_writer(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: str,
    evidence: str | None = None,
    ddl_cache: DDLSchemaCache | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    retrieval_top_k: int = 25,
    self_consistency_n: int = 1,
    temperature: float = 0.8,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> WriterResult:
    """One call (or n parallel samples), DDL in, repaired SQL out.

    self_consistency_n > 1 draws n samples in a single vLLM request -- n
    sequences share one prefill, so the schema-heavy prompt is encoded once --
    and votes on the executed result. Left at 1 by default: whether sampling
    has headroom on this backbone is unmeasured at the new baseline, and the
    one measurement we have (n=3, T=0.6, old pipeline) said it does not.
    """
    cache = ddl_cache or DDLSchemaCache(executor)
    stage_trace: list[str] = []

    final_schema, note = fit_schema_to_budget(
        schema=schema,
        question=question,
        evidence=evidence,
        render=lambda fs: cache.render(schema, fs),
        embedding_index=embedding_index,
        token_budget=token_budget,
        retrieval_top_k=retrieval_top_k,
    )
    stage_trace.append(note)

    ddl = cache.render(schema, final_schema)
    messages = ddl_sql_prompt(question, evidence, ddl)
    repair_scope = _effective_schema(schema, final_schema)

    greedy = self_consistency_n <= 1
    response = client.chat(
        messages,
        temperature=0.0 if greedy else temperature,
        max_tokens=max_tokens,
        n=1 if greedy else self_consistency_n,
    )

    repaired: list[str] = []
    for text in response.texts:
        sql = parse_think_answer(text)
        if not sql:
            continue
        sql, notes = repair_sql(sql, schema, repair_scope)
        stage_trace += notes
        repaired.append(sql)

    if not repaired:
        stage_trace.append("no_sql_parsed")
        return WriterResult(
            sql="", confirmed=False, num_llm_calls=1,
            num_exploration_rounds=1, stage_trace=stage_trace, candidate_sqls=[],
        )

    if greedy:
        sql, candidates = repaired[0], repaired[:1]
        result = executor.execute(sql, db_id=schema.db_id)
        stage_trace.append("executed" if result.success else "execution_error")
    else:
        sql, vote_note, candidates = _pick_by_vote(repaired, executor, schema.db_id)
        stage_trace.append(f"self_consistency:{vote_note}")

    return WriterResult(
        sql=sql,
        confirmed=bool(sql),
        num_llm_calls=1,
        num_exploration_rounds=1,
        stage_trace=stage_trace,
        candidate_sqls=candidates,
    )


def run_format_ensemble(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: str,
    evidence: str | None = None,
    ddl_cache: DDLSchemaCache | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> WriterResult:
    """Generates under both prompt formats and votes on the executed result.

    Motivation is this project's own measurement, not a paper's. Two configs
    that *tie* at 36/88 shared only 24 correct answers -- 12 questions were
    solved only by the DDL format and 12 only by the old pipeline, union 54.5%.
    Meanwhile temperature diversity measured near-useless (23/42 unanimous at
    T=0.6; pass@8 == greedy on an 11-question probe). So on this backbone,
    *prompt format* is a far stronger diversity source than sampling
    temperature, which inverts the assumption CSC-SQL's self-consistency rests
    on.

    Two calls, both greedy, so the diversity is structural rather than
    stochastic. With only two candidates a "vote" cannot break a tie on counts
    alone -- when the two disagree, the DDL query wins, because it is the
    stronger arm standalone (40.9% vs 33.0%). That is a prior, not a
    measurement, and it is the first thing to check if this underperforms.

    Unmeasured. Implemented so it can be evaluated, not because it is known to
    work: the union figure it targets is an oracle ceiling, and no selection
    mechanism in this project has ever converted one.
    """
    from src.writer import prompts
    from src.writer.loop import _value_docs

    cache = ddl_cache or DDLSchemaCache(executor)
    stage_trace: list[str] = []

    final_schema, note = fit_schema_to_budget(
        schema=schema,
        question=question,
        evidence=evidence,
        render=lambda fs: cache.render(schema, fs),
        embedding_index=embedding_index,
        token_budget=token_budget,
    )
    stage_trace.append(note)
    repair_scope = _effective_schema(schema, final_schema)

    ddl_messages = ddl_sql_prompt(question, evidence, cache.render(schema, final_schema))
    ddl_text = client.chat(ddl_messages, temperature=0.0, max_tokens=max_tokens).text
    ddl_sql = parse_think_answer(ddl_text)

    bullet_messages = prompts.sql_generation_prompt(
        question, evidence, repair_scope, [], "", None, _value_docs(schema)
    )
    bullet_text = client.chat(
        bullet_messages, temperature=0.0, max_tokens=512, json_mode=True
    ).text
    from src.llm.client import parse_json_response
    from src.writer.loop import _extract_sql

    try:
        bullet_sql = _extract_sql(parse_json_response(bullet_text))
    except Exception:
        bullet_sql = ""

    candidates = []
    for sql in (ddl_sql, bullet_sql):
        if not sql:
            continue
        sql, notes = repair_sql(sql, schema, repair_scope)
        stage_trace += notes
        candidates.append(sql)

    if not candidates:
        stage_trace.append("no_sql_parsed")
        return WriterResult(sql="", confirmed=False, num_llm_calls=2,
                            num_exploration_rounds=1, stage_trace=stage_trace)

    chosen, vote_note, all_candidates = _pick_by_vote(candidates, executor, schema.db_id)
    agreed = len(candidates) == 2 and vote_note.startswith("vote:2")
    stage_trace.append(f"ensemble:{'agree' if agreed else 'disagree'}:{vote_note}")

    return WriterResult(
        sql=chosen, confirmed=bool(chosen), num_llm_calls=2,
        num_exploration_rounds=1, stage_trace=stage_trace, candidate_sqls=all_candidates,
    )
