"""The orchestrator's H-V (hypothesis-verification) loop: Logical Planning ->
Dual-Pathway Pruning -> Semantic Linking -> Parallel Data Profiling ->
Global Synthesis. Adapted from APEX-SQL's schema-linking stage; see
docs/papers_summary.md for what was borrowed/adapted.

Design note on why the orchestrator sees the FULL schema rather than only
the Phase 2 embedding index's top-k: dual-pathway pruning is APEX-SQL's
mechanism for handling large schemas by reasoning over every table, and
Phase 2 measured only 73.3% Strict Recall Rate for the off-the-shelf
embedding retriever alone (see docs/experiments.md, Phase 2) -- hard-
filtering to its top-k before the orchestrator runs would inherit that gap
and defeat the point of running an H-V loop at all. Instead, embedding
retrieval results are passed into the semantic-linking stage as a soft hint
(src/orchestrator/prompts.py::semantic_linking_prompt), letting the
orchestrator's own reasoning catch gold columns the embedding search missed.
This only works because BIRD/Spider databases are small enough (a handful to
a few dozen tables) to fit in one prompt; it would need revisiting for
databases with hundreds of tables.

Every stage is defensive against malformed JSON output (a real risk at 7B
scale): on a parse failure, that stage's LLM call is retried once with a
stricter reminder, then falls back to the most permissive safe default
(e.g. treat the table as surviving pruning, keep a hypothesis's guessed
columns) so retrieval recall is protected even when a stage's reasoning
fails, rather than silently producing an empty result.
"""

from __future__ import annotations

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient, call_json
from src.orchestrator import prompts
from src.orchestrator.types import (
    PlanResult,
    ProfilingObservation,
    PruningResult,
    SchemaLinkingResult,
    TableHypothesis,
)
from src.schema_index.embedding_index import SchemaEmbeddingIndex

PROFILING_ROW_LIMIT = 5


def _schema_to_table_columns(schema: DatabaseSchema) -> dict[str, list[str]]:
    return {table.name: [col.name for col in table.columns] for table in schema.tables}


def _schema_key_columns(schema: DatabaseSchema) -> dict[str, set[str]]:
    """Primary/foreign-key columns per table, known deterministically from
    schema introspection -- no LLM judgment needed or wanted here. Phase 3's
    first verification run showed id/key columns were the dominant miss
    pattern (17 of 30 sample misses): the LLM stages narrow toward
    "columns needed for SELECT" and systematically drop join/filter keys
    that never appear in the output but were needed to get there. Auto-
    injecting them removes that failure mode instead of trying to prompt
    around it."""
    keys: dict[str, set[str]] = {}
    for table in schema.tables:
        table_keys = {col.name for col in table.columns if col.is_primary_key}
        table_keys.update(fk_col for fk_col, _, _ in table.foreign_keys)
        keys[table.name] = table_keys
    return keys


def retrieval_only_schema(
    schema: DatabaseSchema,
    question: str,
    evidence: str | None,
    embedding_index: SchemaEmbeddingIndex,
    top_k: int = 25,
) -> dict[str, list[str]]:
    """Schema linking by embedding retrieval alone -- zero LLM calls.

    The H-V loop costs ~69% of the pipeline's LLM calls and has never beaten
    simply handing the writer a schema (measured EX-neutral against the
    full-schema path on the base writer). Meanwhile the Phase 2 index reaches
    91.3% non-strict recall on its own, and description-enriched indexing later
    tripled strict recall -- all without a model call. This is the middle path
    the codebase lacked: narrower than the entire schema, far cheaper than the
    five-stage loop.

    Join keys are injected deterministically for every retrieved table, exactly
    as the H-V loop does (_schema_key_columns). Without this the writer cannot
    write a join at all: retrieval ranks columns by semantic similarity to the
    question, and a foreign key like `CDSCode` resembles no part of the question
    text, so it is never retrieved -- it is needed to *get* to the answer, not
    to express it. This was the dominant miss pattern in Phase 3 and the fix is
    the same one here.
    """
    candidates = embedding_index.retrieve(question, db_id=schema.db_id, evidence=evidence, top_k=top_k)
    by_table_lower = {t.name.lower(): t.name for t in schema.tables}

    final: dict[str, list[str]] = {}
    for candidate in candidates:
        table = by_table_lower.get(str(candidate["table"]).lower())
        if table is None:
            continue
        final.setdefault(table, [])
        if candidate["column"] not in final[table]:
            final[table].append(candidate["column"])

    key_columns = _schema_key_columns(schema)
    columns_by_table = {t.name: [c.name for c in t.columns] for t in schema.tables}
    for table in list(final):
        for key in sorted(key_columns.get(table, set())):
            if key not in final[table]:
                final[table].append(key)
        # preserve the schema's own column order so the writer sees a table
        # rendered the way the database defines it, not in retrieval-rank order
        order = {name: i for i, name in enumerate(columns_by_table.get(table, []))}
        final[table].sort(key=lambda c: order.get(c, len(order)))
    return final


def logical_planning(client: LLMClient, question: str, evidence: str | None) -> tuple[PlanResult, int]:
    messages = prompts.logical_planning_prompt(question, evidence)
    parsed, calls = call_json(client, messages)
    subgoals = parsed.get("subgoals", []) if isinstance(parsed, dict) else []
    return PlanResult(subgoals=subgoals or [question], raw_text=str(parsed)), calls


def dual_pathway_pruning(
    client: LLMClient,
    question: str,
    evidence: str | None,
    plan: PlanResult,
    tables: dict[str, list[str]],
) -> tuple[PruningResult, int]:
    all_tables = set(tables.keys())
    total_calls = 0

    keep_messages = prompts.dual_pathway_pruning_prompt(question, evidence, plan.subgoals, tables, "keep")
    keep_parsed, calls = call_json(client, keep_messages)
    total_calls += calls
    keep_raw = keep_parsed.get("keep_tables", []) if isinstance(keep_parsed, dict) else []
    keep_tables = {t for t in keep_raw if t in all_tables}

    delete_messages = prompts.dual_pathway_pruning_prompt(question, evidence, plan.subgoals, tables, "delete")
    delete_parsed, calls = call_json(client, delete_messages)
    total_calls += calls
    delete_raw = delete_parsed.get("delete_tables", []) if isinstance(delete_parsed, dict) else []
    # never let the delete pathway drop a table the keep pathway wants -- keep wins ties
    delete_tables = {t for t in delete_raw if t in all_tables} - keep_tables

    surviving = (all_tables - delete_tables) | keep_tables
    return PruningResult(keep_tables=keep_tables, delete_tables=delete_tables, surviving_tables=surviving), total_calls


def semantic_linking(
    client: LLMClient,
    question: str,
    evidence: str | None,
    surviving_tables: dict[str, list[str]],
    embedding_hints: list[str],
    key_columns: dict[str, set[str]],
) -> tuple[list[TableHypothesis], int]:
    messages = prompts.semantic_linking_prompt(question, evidence, surviving_tables, embedding_hints)
    parsed, calls = call_json(client, messages)
    hypotheses = []
    raw_list = parsed.get("hypotheses", []) if isinstance(parsed, dict) else []
    valid_columns = {t: set(cols) for t, cols in surviving_tables.items()}
    for h in raw_list:
        table = h.get("table")
        if table not in surviving_tables:
            continue
        candidate_columns = {c for c in h.get("candidate_columns", []) if c in valid_columns[table]}
        candidate_columns |= key_columns.get(table, set())  # always keep PK/FK columns, LLM judgment or not
        hypotheses.append(
            TableHypothesis(
                table=table,
                functional_role=h.get("functional_role", ""),
                candidate_columns=sorted(candidate_columns) or surviving_tables[table],
                profiling_queries=[q for q in h.get("profiling_queries", []) if isinstance(q, str)],
            )
        )
    # fallback: any surviving table the model didn't produce a hypothesis for
    # still gets a pass-through hypothesis (all columns) so it isn't silently lost
    covered = {h.table for h in hypotheses}
    for table, columns in surviving_tables.items():
        if table not in covered:
            hypotheses.append(TableHypothesis(table=table, functional_role="", candidate_columns=columns))
    return hypotheses, calls


def parallel_data_profiling(
    executor: SQLExecutor, db_id: str, hypotheses: list[TableHypothesis], max_queries_per_table: int = 2
) -> list[ProfilingObservation]:
    observations = []
    for hyp in hypotheses:
        for query in hyp.profiling_queries[:max_queries_per_table]:
            result = executor.execute(query, db_id=db_id, row_limit=PROFILING_ROW_LIMIT)
            observations.append(
                ProfilingObservation(
                    table=hyp.table,
                    query=query,
                    success=result.success,
                    sample_rows=result.rows if result.success else [],
                    error=result.error,
                )
            )
    return observations


def _summarize_hypotheses(hypotheses: list[TableHypothesis]) -> str:
    lines = []
    for h in hypotheses:
        lines.append(f"- {h.table} (role: {h.functional_role or 'unspecified'}): columns {h.candidate_columns}")
    return "\n".join(lines) or "(none)"


def _summarize_profiling(observations: list[ProfilingObservation]) -> str:
    if not observations:
        return "(no profiling queries were run)"
    lines = []
    for obs in observations:
        if obs.success:
            lines.append(f"- [{obs.table}] `{obs.query}` -> {obs.sample_rows}")
        else:
            lines.append(f"- [{obs.table}] `{obs.query}` -> ERROR: {obs.error}")
    return "\n".join(lines)


def global_synthesis(
    client: LLMClient,
    question: str,
    evidence: str | None,
    hypotheses: list[TableHypothesis],
    observations: list[ProfilingObservation],
    key_columns: dict[str, set[str]],
    narrow_columns: bool = True,
) -> tuple[dict[str, list[str]], int]:
    """narrow_columns=False keeps synthesis's *table* selection but retains
    every column semantic linking proposed for those tables.

    Per-stage recall measurement (fixed 50-question BIRD sample) attributes the
    loop's recall loss almost entirely to its two narrowing stages -- SRR runs
    84% after pruning, 52% after semantic linking, 40% after synthesis, while
    pruning itself barely loses anything. Synthesis's column-level narrowing
    therefore costs 12pp of SRR, and a gold column dropped here is
    unrecoverable (measured: 50% EX when final_schema is complete, 3% when it
    isn't). Choosing which tables are in play is the part of synthesis that
    reads on the profiling observations; dropping individual columns within an
    already-relevant table is the part that is expensive when wrong.
    """
    messages = prompts.global_synthesis_prompt(
        question, evidence, _summarize_hypotheses(hypotheses), _summarize_profiling(observations)
    )
    parsed, calls = call_json(client, messages)
    valid_columns = {h.table: set(h.candidate_columns) for h in hypotheses}
    final_schema: dict[str, list[str]] = {}
    raw = parsed.get("final_schema", {}) if isinstance(parsed, dict) else {}
    if isinstance(raw, dict):
        for table, columns in raw.items():
            if table not in valid_columns:
                continue
            if narrow_columns:
                kept = {c for c in columns if c in valid_columns[table]} if isinstance(columns, list) else set()
            else:
                kept = set(valid_columns[table])
            kept |= key_columns.get(table, set()) & valid_columns[table]  # never let synthesis drop PK/FK columns
            if kept:
                final_schema[table] = sorted(kept)
    if not final_schema:
        # synthesis failed to produce anything usable -- fall back to the
        # hypothesis stage's output rather than handing the writer an empty schema
        final_schema = {h.table: h.candidate_columns for h in hypotheses if h.candidate_columns}
    return final_schema, calls


def _apply_recall_safety_net(
    final_schema: dict[str, list[str]],
    candidates: list[dict],
    key_columns: dict[str, set[str]],
    top_k: int,
) -> tuple[dict[str, list[str]], int]:
    """Unions the top-k embedding-retrieved columns into the synthesized
    schema, so a column retrieval already found can't be lost by a later LLM
    stage choosing to drop it.

    Motivated by a measured result, not a hunch: on a fixed 50-question BIRD
    sample, when the H-V loop's final schema contained every gold column the
    pipeline scored 50% EX, and when it dropped even one it scored 3% -- and
    it dropped at least one on 64% of questions (SRR 36%). A dropped column is
    unrecoverable downstream (the writer cannot filter on what it was never
    shown, and instead invents a substitute like `CDSCode LIKE '%Continuation%'`
    for a missing `Educational Option Type`), whereas an extra irrelevant
    column only costs the writer some precision. The two error types are that
    asymmetric, so retrieval's recall is used as a floor under the LLM stages
    rather than as a hint they may discard.

    Also pulls in each added table's PK/FK columns, since a table reachable
    only through a join is useless to the writer without the join keys.

    DEFAULT-DISABLED: this did raise schema recall as intended (SRR 36% -> 42%
    at k=15) but *lowered* end-to-end EX at every width tried -- 20% with it
    off, 16% at k=15, 12% at k=40, on the same 50 questions. The reason is the
    other half of the asymmetry above: the columns being added came from an
    untrained bge-small retriever whose own top-15 recall is just 8% SRR, so
    the net effect was mostly noise, and the writer's precision degraded
    faster than its recall improved. Recall is only worth buying when the
    columns bought are precise, which makes retriever quality (Phase 5's
    HN-SupCon training, and the description-enriched documents added since)
    the real lever rather than a wider net over weak candidates. Kept, wired
    and documented rather than deleted, because it becomes worth re-testing
    the moment the retriever improves.
    """
    if top_k <= 0 or not candidates:
        return final_schema, 0
    merged = {table: list(cols) for table, cols in final_schema.items()}
    added = 0
    for candidate in candidates[:top_k]:
        table, column = candidate["table"], candidate["column"]
        existing = merged.setdefault(table, [])
        if not any(c.lower() == column.lower() for c in existing):
            existing.append(column)
            added += 1
        for key in sorted(key_columns.get(table, set())):
            if not any(c.lower() == key.lower() for c in existing):
                existing.append(key)
                added += 1
    return {t: sorted(cols) for t, cols in merged.items() if cols}, added


def run_schema_linking(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: str,
    evidence: str | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    embedding_top_k: int = 25,
    recall_safety_top_k: int = 0,
    narrow_synthesis_columns: bool = True,
) -> SchemaLinkingResult:
    """Runs the full H-V loop for one question against one database.

    recall_safety_top_k unions the top-k embedding-retrieved columns into the
    final schema. Defaults to 0 (disabled) -- see _apply_recall_safety_net,
    which measured worse end-to-end EX at every width tried."""
    tables = _schema_to_table_columns(schema)
    key_columns = _schema_key_columns(schema)
    stage_trace = []
    total_calls = 0

    plan, calls = logical_planning(client, question, evidence)
    total_calls += calls
    stage_trace.append(f"plan:{len(plan.subgoals)} subgoals")

    pruning, calls = dual_pathway_pruning(client, question, evidence, plan, tables)
    total_calls += calls
    stage_trace.append(f"pruning:{len(pruning.surviving_tables)}/{len(tables)} tables survived")

    surviving_tables = {t: cols for t, cols in tables.items() if t in pruning.surviving_tables}

    embedding_hints: list[str] = []
    candidates: list[dict] = []
    if embedding_index is not None:
        candidates = embedding_index.retrieve(question, db_id=schema.db_id, evidence=evidence, top_k=embedding_top_k)
        embedding_hints = [f"{c['table']}.{c['column']}" for c in candidates]

    hypotheses, calls = semantic_linking(client, question, evidence, surviving_tables, embedding_hints, key_columns)
    total_calls += calls
    stage_trace.append(f"semantic_linking:{len(hypotheses)} hypotheses")

    observations = parallel_data_profiling(executor, schema.db_id, hypotheses)
    stage_trace.append(f"profiling:{len(observations)} queries executed")

    final_schema, calls = global_synthesis(
        client, question, evidence, hypotheses, observations, key_columns,
        narrow_columns=narrow_synthesis_columns,
    )
    total_calls += calls
    stage_trace.append(f"synthesis:{sum(len(v) for v in final_schema.values())} columns in final schema")

    final_schema, n_added = _apply_recall_safety_net(final_schema, candidates, key_columns, recall_safety_top_k)
    if n_added:
        stage_trace.append(f"recall_safety_net:+{n_added} columns")

    return SchemaLinkingResult(
        db_id=schema.db_id,
        question=question,
        plan=plan,
        pruning=pruning,
        hypotheses=hypotheses,
        profiling=observations,
        final_schema=final_schema,
        num_llm_calls=total_calls,
        stage_trace=stage_trace,
    )
