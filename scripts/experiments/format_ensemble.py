"""EXPERIMENT (unmeasured): generate under both prompt formats, vote on the
executed result.

Not part of the system. Lives here because it is a hypothesis to test, not a
component -- `src/pipeline.py` has exactly one path and this is not it. If it
measures well, it gets promoted into the writer; if not, it gets deleted.

Motivation is this project's own measurement, not a paper's. Two configs that
*tie* at 36/88 shared only 24 correct answers -- 12 questions were solved only
by the DDL format and 12 only by the old pipeline, union 54.5%. Meanwhile
temperature diversity measured near-useless (23/42 unanimous at T=0.6; pass@8 ==
greedy on an 11-question probe). So on this backbone *prompt format* looks like
a far stronger diversity source than sampling temperature, which inverts the
assumption CSC-SQL's self-consistency rests on.

Two calls, both greedy, so the diversity is structural rather than stochastic.
With only two candidates a "vote" cannot break a tie on counts alone -- when the
two disagree, the DDL query wins, because it is the stronger arm standalone
(40.9% vs 33.0%). That is a prior, not a measurement, and it is the first thing
to check if this underperforms.

The union figure it targets is an oracle ceiling, and no selection mechanism in
this project has ever converted one (`n_lost_to_selection` = 0 across five runs).
"""

from __future__ import annotations

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient, parse_json_response
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.ddl_prompt import ddl_sql_prompt, parse_think_answer
from src.writer.ddl_writer import (
    DEFAULT_MAX_TOKENS,
    DDLSchemaCache,
    _effective_schema,
    _pick_by_vote,
    repair_sql,
)
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, fit_schema_to_budget
from src.writer.types import WriterResult

from scripts.experiments import bullet_format


def _extract_sql(parsed: dict | list | None, fallback: str = "") -> str:
    if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
        return parsed["sql"].strip()
    return fallback


def _value_docs(schema: DatabaseSchema) -> dict[tuple[str, str], str]:
    """Benchmark-documented value encodings, keyed case-insensitively so the
    writer can be told what a categorical column's literals actually look like
    instead of guessing them."""
    return {
        (table.name.lower(), col.name.lower()): col.value_description
        for table in schema.tables
        for col in table.columns
        if col.value_description
    }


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

    bullet_messages = bullet_format.sql_generation_prompt(
        question, evidence, repair_scope, [], "", None, _value_docs(schema)
    )
    bullet_text = client.chat(
        bullet_messages, temperature=0.0, max_tokens=512, json_mode=True
    ).text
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
