"""Wires retrieval + orchestrator + writer into one predict_fn matching
eval/runner.py's PredictFn contract, so the full pipeline can be run through
the same harness Phase 1 built (and the same harness the trivial-baseline
and oracle sanity checks already verified).
"""

from __future__ import annotations

from eval.harness.types import Question
from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema, introspect
from src.llm.client import LLMClient
from src.orchestrator.schema_linking import retrieval_only_schema, run_schema_linking
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.csc import (
    DEFAULT_N_GENERATE,
    DEFAULT_N_REVISE,
    DEFAULT_TOP_K_GROUPS,
    run_csc_writer,
)
from src.writer.ddl_writer import (
    DDLSchemaCache,
    run_ddl_writer,
    run_format_ensemble,
)
from src.writer.loop import run_writer
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET


def make_predict_fn(
    orchestrator_client: LLMClient,
    writer_client: LLMClient,
    embedding_index: SchemaEmbeddingIndex | None = None,
    use_orchestrator: bool = True,
    writer_mode: str = "ddl",
    csc_n_generate: int = DEFAULT_N_GENERATE,
    csc_n_revise: int = DEFAULT_N_REVISE,
    csc_top_k_groups: int = DEFAULT_TOP_K_GROUPS,
    schema_mode: str = "orchestrator",
    retrieval_top_k: int = 25,
    recall_safety_top_k: int = 0,
    narrow_synthesis_columns: bool = True,
    max_rounds: int = 3,
    self_consistency_n: int = 1,
    exhausted_fallback: str = "first",
    use_confirm: bool = False,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    sample_values: int = 3,
    temperature: float = 0.8,
):
    """Returns predict_fn(question, executor) -> (sql, num_calls, num_rounds, trace, candidates).

    writer_mode selects the writer, and is the primary switch after the format
    ablation:

    - "ddl"      -- one LLM call: DDL schema in, <think> reasoning out,
      deterministic repair, execute. Scored 40.9% standalone on the stratified
      88, matching the full APEX-SQL pipeline at 1/7th the calls. Ignores
      schema_mode: it fits the schema to a token budget itself, which is the
      only role schema linking earned.
    - "ensemble" -- "ddl" plus a second generation under the old bullet/JSON
      format, voting on the executed result. Targets the 12-vs-12 disjointness
      between the two formats. Unmeasured.
    - "csc"      -- CSC-SQL's inference method: sample n, group by executed
      result, merge-revise the top two groups, vote over the revisions. Two LLM
      requests. Everything from the paper except GRPO. Unmeasured.
    - "legacy"   -- the APEX-SQL EXPLORE/REFINE/SQL/CONFIRM loop below, kept so
      every earlier measurement stays reproducible. schema_mode applies.

    schema_mode selects how the writer's schema is chosen (legacy only):

    - "orchestrator" -- APEX-SQL's five-stage H-V loop. Costs ~69% of the
      pipeline's LLM calls.
    - "full"         -- hand over the entire schema, zero linking calls. The
      "writer only" reference point in the Phase 6 matrix. Punishing on wide
      databases (formula_1 has 14 tables).
    - "retrieval"    -- embedding retrieval plus deterministic join-key
      injection, zero linking calls. The middle path: narrower than "full",
      far cheaper than the loop.

    use_orchestrator is kept for backwards compatibility -- False maps to
    "full", which is what it always meant.
    """
    if writer_mode not in ("ddl", "ensemble", "csc", "legacy"):
        raise ValueError(f"unknown writer_mode {writer_mode!r}")
    if not use_orchestrator and schema_mode == "orchestrator":
        schema_mode = "full"
    if schema_mode not in ("orchestrator", "full", "retrieval"):
        raise ValueError(f"unknown schema_mode {schema_mode!r}")
    if schema_mode == "retrieval" and embedding_index is None:
        raise ValueError("schema_mode='retrieval' requires an embedding_index")

    schema_cache: dict[str, DatabaseSchema] = {}
    # One DDL rendering per database rather than per question; built lazily
    # because the executor only arrives with the first question.
    ddl_caches: dict[int, DDLSchemaCache] = {}

    def predict_fn(question: Question, executor: SQLExecutor) -> tuple[str, int, int, list[str], list[str]]:
        if question.db_id not in schema_cache:
            schema_cache[question.db_id] = introspect(executor, question.db_id)
        schema = schema_cache[question.db_id]

        if writer_mode in ("ddl", "ensemble", "csc"):
            cache = ddl_caches.setdefault(id(executor), DDLSchemaCache(executor, sample_values))
            common = dict(
                client=writer_client,
                executor=executor,
                schema=schema,
                question=question.question,
                evidence=question.evidence,
                ddl_cache=cache,
                embedding_index=embedding_index,
                token_budget=token_budget,
            )
            if writer_mode == "ddl":
                result = run_ddl_writer(
                    **common,
                    retrieval_top_k=retrieval_top_k,
                    self_consistency_n=self_consistency_n,
                    temperature=temperature,
                )
            elif writer_mode == "csc":
                result = run_csc_writer(
                    **common,
                    retrieval_top_k=retrieval_top_k,
                    n_generate=csc_n_generate,
                    n_revise=csc_n_revise,
                    top_k_groups=csc_top_k_groups,
                    temperature=temperature,
                )
            else:
                result = run_format_ensemble(**common)
            return (
                result.sql,
                result.num_llm_calls,
                result.num_exploration_rounds,
                result.stage_trace,
                result.candidate_sqls,
            )

        total_calls = 0
        trace: list[str] = []

        if schema_mode == "orchestrator":
            linking = run_schema_linking(
                client=orchestrator_client,
                executor=executor,
                schema=schema,
                question=question.question,
                evidence=question.evidence,
                embedding_index=embedding_index,
                recall_safety_top_k=recall_safety_top_k,
                narrow_synthesis_columns=narrow_synthesis_columns,
            )
            final_schema = linking.final_schema
            total_calls += linking.num_llm_calls
            trace += linking.stage_trace
        elif schema_mode == "retrieval":
            final_schema = retrieval_only_schema(
                schema=schema,
                question=question.question,
                evidence=question.evidence,
                embedding_index=embedding_index,
                top_k=retrieval_top_k,
            )
            trace.append(
                f"schema:retrieval_top{retrieval_top_k}:"
                f"{len(final_schema)} tables/{sum(len(c) for c in final_schema.values())} columns"
            )
        else:
            final_schema = {t.name: [c.name for c in t.columns] for t in schema.tables}
            trace.append("schema:full")

        writer_result = run_writer(
            client=writer_client,
            executor=executor,
            schema=schema,
            final_schema=final_schema,
            question=question.question,
            evidence=question.evidence,
            embedding_index=embedding_index,
            max_rounds=max_rounds,
            self_consistency_n=self_consistency_n,
            exhausted_fallback=exhausted_fallback,
            use_confirm=use_confirm,
        )
        total_calls += writer_result.num_llm_calls
        trace += writer_result.stage_trace

        return (
            writer_result.sql,
            total_calls,
            writer_result.num_exploration_rounds,
            trace,
            writer_result.candidate_sqls,
        )

    return predict_fn
