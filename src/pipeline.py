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
    3. generate          one greedy call. DDL in, <think> reasoning then
                         <answer> SQL out.
    4. repair            deterministic, in place: requote misquoted
                         identifiers, resolve hallucinated table/column names
                         against the schema, fix backticked literals. Only
                         unambiguous matches.
    5. execute           and accept.

Scored 40.9% on the stratified 88 (`writer-base`, no adapter) -- the same as the
five-stage APEX-SQL pipeline it replaces, at 1/7th the LLM calls.

What used to be switchable here and is now gone: the H-V orchestrator, the
EXPLORE/REFINE/CONFIRM loop, self-consistency sampling, the recall safety net,
and three schema-selection modes. Each was measured and none paid for itself;
`git show pre-consolidation` has them, and docs/experiments.md has the numbers.
Unmeasured ideas (CSC-SQL inference, the format ensemble) live in
scripts/experiments/ as hypotheses to test, not as modes of the system.
"""

from __future__ import annotations

from eval.harness.types import Question
from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema, introspect
from src.llm.client import LLMClient
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.ddl_writer import DDLSchemaCache, run_ddl_writer
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET


def make_predict_fn(
    writer_client: LLMClient,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    sample_values: int = 3,
    retrieval_top_k: int = 25,
):
    """Returns predict_fn(question, executor) -> (sql, num_calls, num_rounds, trace, candidates).

    embedding_index is only consulted when a schema exceeds token_budget; on
    BIRD it is never used and may be None. retrieval_top_k likewise only applies
    to the narrowing path.
    """
    schema_cache: dict[str, DatabaseSchema] = {}
    # One DDL rendering per database rather than per question; built lazily
    # because the executor only arrives with the first question.
    ddl_caches: dict[int, DDLSchemaCache] = {}

    def predict_fn(question: Question, executor: SQLExecutor) -> tuple[str, int, int, list[str], list[str]]:
        if question.db_id not in schema_cache:
            schema_cache[question.db_id] = introspect(executor, question.db_id)
        schema = schema_cache[question.db_id]

        cache = ddl_caches.setdefault(id(executor), DDLSchemaCache(executor, sample_values))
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
        )
        return (
            result.sql,
            result.num_llm_calls,
            result.num_exploration_rounds,
            result.stage_trace,
            result.candidate_sqls,
        )

    return predict_fn
