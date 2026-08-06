"""Schema narrowing by embedding retrieval plus deterministic key injection.

Extracted from the retired H-V orchestrator, which is the only part of it that
survived measurement. Its role is no longer accuracy -- it never beat handing
the writer a plain schema -- but *fit*: `writer.schema_budget` calls this only
when a database's DDL exceeds the writer's context budget. On BIRD that never
happens; on Spider 2.0-Snow it always will.
"""

from __future__ import annotations

from src.execution.schema_introspection import DatabaseSchema
from src.schema_index.embedding_index import SchemaEmbeddingIndex


def schema_key_columns(schema: DatabaseSchema) -> dict[str, set[str]]:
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

    The Phase 2 index reaches 91.3% non-strict recall on its own, and
    description-enriched indexing later tripled strict recall -- all without a
    model call.

    Join keys are injected deterministically for every retrieved table. Without
    this the writer cannot write a join at all: retrieval ranks columns by
    semantic similarity to the question, and a foreign key like `CDSCode`
    resembles no part of the question text, so it is never retrieved -- it is
    needed to *get* to the answer, not to express it. This was the dominant miss
    pattern in Phase 3.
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

    key_columns = schema_key_columns(schema)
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
