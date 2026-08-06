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
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, fit_schema_to_budget
from src.writer.types import WriterResult

DEFAULT_MAX_TOKENS = 1024  # arm D's reasoning measured ~500 tokens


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
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> WriterResult:
    """One greedy call, DDL in, repaired SQL out.

    Greedy rather than sampled-and-voted on purpose: sampling diversity measured
    near-useless on this backbone (n=3 at T=0.6 scored below single-shot; 23 of
    42 questions were unanimous 3/3 with only 7 correct -- the errors are
    systematic, not stochastic). Voting assumes independent random errors, which
    is the assumption that does not hold here. scripts/experiments/csc_writer.py
    revisits sampling at T=0.8 with a different selection mechanism; that is an
    experiment, not the system.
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

    response = client.chat(messages, temperature=0.0, max_tokens=max_tokens, n=1)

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

    sql, candidates = repaired[0], repaired[:1]
    result = executor.execute(sql, db_id=schema.db_id)
    stage_trace.append("executed" if result.success else "execution_error")

    return WriterResult(
        sql=sql,
        confirmed=bool(sql),
        num_llm_calls=1,
        num_exploration_rounds=1,
        stage_trace=stage_trace,
        candidate_sqls=candidates,
    )
