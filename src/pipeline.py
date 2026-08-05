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
from src.orchestrator.schema_linking import run_schema_linking
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.loop import run_writer


def make_predict_fn(
    orchestrator_client: LLMClient,
    writer_client: LLMClient,
    embedding_index: SchemaEmbeddingIndex | None = None,
    use_orchestrator: bool = True,
    recall_safety_top_k: int = 0,
    narrow_synthesis_columns: bool = True,
    max_rounds: int = 3,
    self_consistency_n: int = 1,
    exhausted_fallback: str = "first",
    use_confirm: bool = False,
):
    """Returns predict_fn(question, executor) -> (sql, num_calls, num_rounds, trace, candidates).

    use_orchestrator=False skips the H-V loop and hands the writer the full
    schema directly -- the "writer only" reference point the plan's Phase 6
    comparison matrix calls for, to measure what the orchestrator adds.
    """
    schema_cache: dict[str, DatabaseSchema] = {}

    def predict_fn(question: Question, executor: SQLExecutor) -> tuple[str, int, int, list[str], list[str]]:
        if question.db_id not in schema_cache:
            schema_cache[question.db_id] = introspect(executor, question.db_id)
        schema = schema_cache[question.db_id]

        total_calls = 0
        trace: list[str] = []

        if use_orchestrator:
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
        else:
            final_schema = {t.name: [c.name for c in t.columns] for t in schema.tables}
            trace.append("orchestrator:skipped")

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
