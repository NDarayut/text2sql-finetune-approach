"""Phase 2 verification: build the schema embedding index for a sample of
BIRD databases and check whether top-k retrieval actually surfaces the
columns the gold SQL references (a recall diagnostic in the same spirit as
APEX-SQL's SRR/NSR/NSF metrics, reused later in Phase 3 for the orchestrator).

Usage: uv run python -m src.schema_index.build_and_verify
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from eval.harness.loaders import load_bird
from src.execution.schema_introspection import introspect
from src.execution.sql_analysis import extract_referenced_tables_columns
from src.execution.sqlite_adapter import SQLiteExecutor
from src.schema_index.embedding_index import SchemaEmbeddingIndex

INDEX_DIR = Path(__file__).parent.parent.parent / "data" / "indexes" / "bird_schema_index"


def build_index(sqlite_root: str, db_ids: list[str]) -> SchemaEmbeddingIndex:
    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    executor = SQLiteExecutor(sqlite_root)
    index = SchemaEmbeddingIndex(persist_dir=str(INDEX_DIR), collection_name="bird_dev")
    for db_id in db_ids:
        schema = introspect(executor, db_id)
        index.index_schema(schema)
    executor.close()
    return index


def verify_retrieval(index: SchemaEmbeddingIndex, questions, top_k: int = 25) -> None:
    n_total = 0
    n_full_recall = 0  # SRR-style: every gold column present in top-k
    recall_sum = 0.0  # NSR-style: fraction of gold columns present, averaged

    for q in questions:
        gold_pairs = extract_referenced_tables_columns(q.gold_sql)
        gold_columns = {col.lower() for _, col in gold_pairs if col and col != "*"}
        if not gold_columns:
            continue

        candidates = index.retrieve(q.question, db_id=q.db_id, evidence=q.evidence, top_k=top_k)
        retrieved_columns = {c["column"].lower() for c in candidates}

        hit = gold_columns & retrieved_columns
        recall = len(hit) / len(gold_columns)
        recall_sum += recall
        n_full_recall += int(recall == 1.0)
        n_total += 1

        marker = "OK" if recall == 1.0 else f"MISS ({sorted(gold_columns - retrieved_columns)})"
        print(f"[{marker}] db={q.db_id!r} q={q.question[:60]!r} recall={recall:.2f}")

    print()
    print(f"n_questions_scored={n_total}")
    print(f"Strict Recall Rate (all gold columns retrieved): {n_full_recall / n_total:.2%}")
    print(f"Mean Non-Strict Recall (fraction of gold columns retrieved): {recall_sum / n_total:.2%}")


if __name__ == "__main__":
    random.seed(0)
    sqlite_root = "data/bird/dev_20240627/dev_databases"
    all_questions = load_bird("data/bird")

    sample = random.sample(all_questions, 30)
    db_ids = sorted({q.db_id for q in sample})
    print(f"Indexing {len(db_ids)} databases touched by the 30-question sample: {db_ids}")

    index = build_index(sqlite_root, db_ids)
    verify_retrieval(index, sample, top_k=25)
