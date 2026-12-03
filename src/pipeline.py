"""The system. One path, one LLM call per question.

Wires it into a predict_fn matching eval/runner.py's PredictFn contract, so it
runs through the same harness Phase 1 built and the oracle/trivial-baseline
sanity checks already verified.

Per question:

    1. introspect        tables, columns, dtypes, PK/FK, BIRD column
                         descriptions. Cached per database.
    2. fit to budget     render the full DDL and measure it. Under budget ->
                         hand over everything. Over -> narrow by embedding
                         retrieval + deterministic PK/FK injection. On all 11
                         BIRD-dev databases this is a no-op (max 7,988 tok);
                         it exists for Spider 2.0-Snow, whose schemas do not
                         fit any context.
    3. generate          CSC-SQL corrective self-consistency: sample N=8 at
                         T=0.8, group by executed result, and when the groups
                         disagree hand the top two -- both SQLs with the rows
                         each returned -- to a merge-revision call producing
                         M=8 candidates, then vote. 1 LLM call when the samples
                         agree, 2 when they do not.
    4. repair            deterministic, in place: requote misquoted
                         identifiers, resolve hallucinated table/column names
                         against the schema, fix backticked literals. Only
                         unambiguous matches.
    5. execute           and accept.

The single-sample form of this (n_generate=1) scored 40.9% on the stratified 88
(`writer-base`, no adapter) -- the same as the five-stage APEX-SQL pipeline it
replaced, at 1/7th the LLM calls. CSC sampling is layered on top of that and is
unmeasured on this stack; the `csc:unanimous:skipped_revision` trace tag reports
how often revision even fires, which is the diversity condition the method is
gated on.

What used to be switchable here and is now gone: the H-V orchestrator, the
EXPLORE/REFINE/CONFIRM loop, self-consistency sampling, the recall safety net,
and three schema-selection modes. Each was measured and none paid for itself;
`git show pre-consolidation` has them, and docs/experiments.md has the numbers.
The format ensemble remains an unmeasured hypothesis in scripts/experiments/,
not a mode of the system.
"""

from __future__ import annotations

from eval.harness.types import Question
from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema, introspect
from src.llm.client import LLMClient
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.schema_index.value_index import ValueIndex
from src.writer.ddl_writer import (
    DEFAULT_N_GENERATE,
    DEFAULT_N_REVISE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K_GROUPS,
    DDLSchemaCache,
    run_ddl_writer,
)
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET


def make_predict_fn(
    writer_client: LLMClient,
    reviser_client: LLMClient | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    sample_values: int = 3,
    retrieval_top_k: int = 25,
    n_generate: int = DEFAULT_N_GENERATE,
    n_revise: int = DEFAULT_N_REVISE,
    top_k_groups: int = DEFAULT_TOP_K_GROUPS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    schema_cache: dict[str, DatabaseSchema] | None = None,
    ddl_cache: DDLSchemaCache | None = None,
    linker: str = "column",
    value_indexes: dict[str, ValueIndex] | None = None,
    value_hints: bool = False,
    n_first: int = 0,
):
    """Returns predict_fn(question, executor) -> (sql, num_calls, num_rounds, trace, candidates).

    embedding_index is only consulted when a schema exceeds token_budget; on
    BIRD it is never used and may be None. retrieval_top_k likewise only applies
    to the narrowing path.

    schema_cache and ddl_cache may be supplied pre-warmed and shared across
    threads. Warming them up front matters for two reasons: the first question
    of a new database otherwise pays the whole distinct-value scan while the GPU
    sits idle (~minutes on financial.trans, which has ~1M rows), and a cache
    populated lazily from several worker threads at once is a data race. Once
    warm, both are read-only and safe to share.
    """
    schema_cache = {} if schema_cache is None else schema_cache
    # One DDL rendering per database rather than per question; built lazily
    # because the executor only arrives with the first question.
    ddl_caches: dict[int, DDLSchemaCache] = {}

    def predict_fn(question: Question, executor: SQLExecutor) -> tuple[str, int, int, list[str], list[str]]:
        if question.db_id not in schema_cache:
            schema_cache[question.db_id] = introspect(executor, question.db_id)
        schema = schema_cache[question.db_id]

        cache = ddl_cache or ddl_caches.setdefault(
            id(executor), DDLSchemaCache(executor, sample_values)
        )
        result = run_ddl_writer(
            client=writer_client,
            executor=executor,
            schema=schema,
            question=question.question,
            evidence=question.evidence,
            ddl_cache=cache,
            embedding_index=embedding_index,
            token_budget=token_budget,
            retrieval_top_k=retrieval_top_k,
            n_generate=n_generate,
            n_revise=n_revise,
            top_k_groups=top_k_groups,
            temperature=temperature,
            max_tokens=max_tokens,
            reviser_client=reviser_client,
            linker=linker,
            value_index=(value_indexes or {}).get(question.db_id),
            value_hints=value_hints,
            n_first=n_first,
        )
        return (
            result.sql,
            result.num_llm_calls,
            result.num_exploration_rounds,
            result.stage_trace,
            result.candidate_sqls,
            result.pre_revision_sql,
        )

    return predict_fn
