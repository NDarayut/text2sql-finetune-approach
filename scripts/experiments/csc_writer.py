"""CSC-SQL's inference-time method (arXiv:2505.13271), everything except GRPO.

Three stages, following the paper:

  1. Sample N candidates in parallel at temperature 0.8, execute them all, and
     group by execution result.
  2. If every candidate agrees, return that answer -- the paper skips revision
     when the samples are consistent.
     Otherwise take the **top two** groups and hand both SQLs *together with the
     rows each returned* to a merge-revision call, which writes M new candidates.
  3. Vote over the M revisions and return the winner.

Defaults are theirs: N=8, M=8, top-2 groups (their Table 5 finds group size 2
beats 1 and 3), temperature 0.8.

Why this is worth implementing even though our REFINE measured 0% conversion
three separate times: REFINE asks *"here is your wrong SQL, fix it"* -- the input
is the model's opinion of its own output, which at 7B carries no information.
Merge revision asks *"here are two different answers and the rows each one
actually returned, which is right?"* -- the input is external, deterministic
evidence, and the task is discrimination rather than self-assessment. Different
mechanism, so our REFINE result does not predict it.

What it is gated on, and honestly:

  - The paper's own Limitations section: CSC needs sampling diversity. If every
    sample lands in one group, stage 2 never runs and this is exactly
    `run_ddl_writer`.
  - Their Table 2: an *untrained* merge-revision model often degrades results;
    the gains they report largely come from GRPO-training the reviser, which is
    the one component not implemented here. Expect the inference-only version to
    be worth ~+2 points at 7B, not the headline number.

Unmeasured on this stack.
"""

from __future__ import annotations

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.ddl_prompt import DDL_SYSTEM_PROMPT, ddl_sql_prompt, parse_think_answer
from src.writer.ddl_writer import (
    DEFAULT_MAX_TOKENS,
    DDLSchemaCache,
    ResultGroup,
    _effective_schema,
    group_by_result,
    repair_sql,
)
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, fit_schema_to_budget
from src.writer.types import WriterResult

MERGE_SAMPLE_ROWS = 5
DEFAULT_N_GENERATE = 8
DEFAULT_N_REVISE = 8
DEFAULT_TOP_K_GROUPS = 2


def _format_rows(group: ResultGroup, max_rows: int = MERGE_SAMPLE_ROWS) -> str:
    """Renders a candidate's execution result for the merge prompt.

    The row count is shown separately from the sample rows because the two
    candidates in a merge often differ precisely in cardinality -- one aggregates
    where the other does not -- and truncated samples alone would hide that.
    """
    result = group.result
    columns = ", ".join(result.columns) if getattr(result, "columns", None) else "?"
    rows = result.rows[:max_rows]
    body = "\n".join(f"    {row}" for row in rows) or "    (no rows)"
    more = f"\n    ... ({len(result.rows) - max_rows} more rows)" if len(result.rows) > max_rows else ""
    return f"  columns: {columns}\n  {len(result.rows)} row(s) returned:\n{body}{more}"


def merge_revision_prompt(
    question: str,
    evidence: str | None,
    schema_text: str,
    groups: list[ResultGroup],
) -> list[dict]:
    """The paper's merge-revision template: both candidates, both result sets,
    and a request to reason before answering.

    The candidates are labelled by vote count, which is real information -- the
    model should know which answer the sampling actually favoured -- but the
    prompt deliberately does not tell it to prefer the leader, since the whole
    reason this stage exists is that the leader is sometimes wrong.
    """
    evidence_line = f"\nHint: {evidence}" if evidence else ""
    blocks = []
    for i, group in enumerate(groups, 1):
        blocks.append(
            f"Candidate {i} ({group.votes} vote(s)):\n"
            f"  SQL: {group.sql}\n"
            f"{_format_rows(group)}"
        )
    candidates_text = "\n\n".join(blocks)

    user = f"""Database schema:

{schema_text}

Question: {question}{evidence_line}

Two different SQL queries were written for this question. They return different \
results, so at most one of them is right:

{candidates_text}

Compare the two candidates against the question and against the rows each one \
actually returned. Work out which interpretation the question asks for -- check \
the join path, the filters, the aggregation, and whether the number of rows \
returned matches what the question wants. Reason inside <think> </think> tags.

Then give the single correct SQLite query inside <answer> </answer> tags. It may \
be one of the candidates unchanged, or a corrected query if both are wrong.

<think>"""
    return [
        {"role": "system", "content": DDL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def run_csc_writer(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: str,
    evidence: str | None = None,
    ddl_cache: DDLSchemaCache | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    retrieval_top_k: int = 25,
    n_generate: int = DEFAULT_N_GENERATE,
    n_revise: int = DEFAULT_N_REVISE,
    top_k_groups: int = DEFAULT_TOP_K_GROUPS,
    temperature: float = 0.8,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> WriterResult:
    """Sample -> group -> merge-revise the top two -> vote. Two LLM requests
    (n_generate sequences, then n_revise), not n_generate + n_revise round
    trips: vLLM samples n sequences from one shared prefill."""
    cache = ddl_cache or DDLSchemaCache(executor)
    stage_trace: list[str] = []
    calls = 0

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
    schema_text = cache.render(schema, final_schema)
    repair_scope = _effective_schema(schema, final_schema)

    def generate(messages: list[dict], n: int) -> list[str]:
        response = client.chat(
            messages, temperature=temperature, max_tokens=max_tokens, n=n
        )
        out = []
        for text in response.texts:
            sql = parse_think_answer(text)
            if not sql:
                continue
            sql, notes = repair_sql(sql, schema, repair_scope)
            stage_trace.extend(notes)
            out.append(sql)
        return out

    # Stage 1 -- sample and group
    sampled = generate(ddl_sql_prompt(question, evidence, schema_text), n_generate)
    calls += 1
    groups, candidates = group_by_result(sampled, executor, schema.db_id)
    stage_trace.append(
        f"csc:sampled{len(sampled)}/{n_generate}:groups{len(groups)}"
        f":{[g.votes for g in groups]}"
    )

    if not groups:
        stage_trace.append("csc:no_executable_candidate")
        return WriterResult(
            sql=candidates[0] if candidates else "", confirmed=False,
            num_llm_calls=calls, num_exploration_rounds=1,
            stage_trace=stage_trace, candidate_sqls=candidates,
        )

    # The paper returns directly when the samples are consistent -- there is no
    # second group to merge against, so revision could only introduce error.
    if len(groups) < 2:
        stage_trace.append("csc:unanimous:skipped_revision")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=1, stage_trace=stage_trace,
            candidate_sqls=candidates,
        )

    # Stage 2 -- merge-revise the top-k groups
    top = groups[:top_k_groups]
    revisions = generate(
        merge_revision_prompt(question, evidence, schema_text, top), n_revise
    )
    calls += 1
    for sql in revisions:
        if sql not in candidates:
            candidates.append(sql)

    if not revisions:
        stage_trace.append("csc:revision_unparseable:fell_back_to_top1")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=2, stage_trace=stage_trace,
            candidate_sqls=candidates,
        )

    # Stage 3 -- vote over the revisions
    revision_groups, _ = group_by_result(revisions, executor, schema.db_id)
    if not revision_groups:
        # Every revision is broken. The pre-revision leader executed cleanly, so
        # keep it rather than returning a query known not to run.
        stage_trace.append("csc:revisions_unexecutable:kept_top1")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=2, stage_trace=stage_trace,
            candidate_sqls=candidates,
        )

    chosen = revision_groups[0]
    changed = chosen.sql != groups[0].sql
    stage_trace.append(
        f"csc:revised:{chosen.votes}/{len(revisions)}:"
        f"{'changed_answer' if changed else 'kept_top1'}"
    )
    return WriterResult(
        sql=chosen.sql, confirmed=True, num_llm_calls=calls,
        num_exploration_rounds=2, stage_trace=stage_trace,
        candidate_sqls=candidates,
    )
