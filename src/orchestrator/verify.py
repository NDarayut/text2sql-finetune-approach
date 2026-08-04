"""Phase 3 verification: run the orchestrator's H-V loop over a BIRD sample
and check whether the final synthesized schema subset actually contains the
gold columns -- the same SRR/NSR-style diagnostic used in Phase 2
(src/schema_index/build_and_verify.py), reused per the plan's verification
gate for this phase. This is the first real signal on whether a 7B
general-purpose orchestrator (Qwen2.5-7B-Instruct) can carry APEX-SQL's H-V
loop, since the paper only validates frontier-scale backbones.

Requires the orchestrator backbone served locally (scripts/serve_orchestrator.sh)
before running.

Usage: uv run python -m src.orchestrator.verify [--n N] [--base-url URL]
"""

from __future__ import annotations

import argparse
import random
import time

from eval.harness.loaders import load_bird
from src.execution.schema_introspection import introspect
from src.execution.sql_analysis import extract_referenced_tables_columns
from src.execution.sqlite_adapter import SQLiteExecutor
from src.llm.client import VLLMClient
from src.orchestrator.schema_linking import run_schema_linking
from src.schema_index.embedding_index import SchemaEmbeddingIndex

SQLITE_ROOT = "data/bird/dev_20240627/dev_databases"
INDEX_DIR = "data/indexes/bird_schema_index_phase3"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--base-url", default="http://localhost:8001")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    all_questions = load_bird("data/bird")
    sample = random.sample(all_questions, args.n)
    db_ids = sorted({q.db_id for q in sample})
    print(f"Running orchestrator over {len(sample)} questions across {len(db_ids)} databases: {db_ids}")

    executor = SQLiteExecutor(SQLITE_ROOT)
    client = VLLMClient(base_url=args.base_url, model="orchestrator")

    embedding_index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name="bird_dev_phase3")
    schemas = {}
    for db_id in db_ids:
        schema = introspect(executor, db_id)
        schemas[db_id] = schema
        embedding_index.index_schema(schema)

    n_total = 0
    n_full_recall = 0
    recall_sum = 0.0
    total_calls = 0
    total_latency = 0.0
    n_errors = 0

    for q in sample:
        gold_pairs = extract_referenced_tables_columns(q.gold_sql)
        gold_columns = {col.lower() for _, col in gold_pairs if col and col != "*"}
        if not gold_columns:
            continue

        start = time.monotonic()
        try:
            result = run_schema_linking(
                client=client,
                executor=executor,
                schema=schemas[q.db_id],
                question=q.question,
                evidence=q.evidence,
                embedding_index=embedding_index,
            )
        except Exception as e:
            n_errors += 1
            print(f"[ERROR] db={q.db_id!r} q={q.question[:60]!r} -> {e}")
            continue
        elapsed = time.monotonic() - start
        total_latency += elapsed
        total_calls += result.num_llm_calls

        retrieved_columns = {col.lower() for cols in result.final_schema.values() for col in cols}
        hit = gold_columns & retrieved_columns
        recall = len(hit) / len(gold_columns)

        n_total += 1
        recall_sum += recall
        n_full_recall += int(recall == 1.0)

        marker = "OK" if recall == 1.0 else f"MISS ({sorted(gold_columns - retrieved_columns)})"
        print(
            f"[{marker}] db={q.db_id!r} q={q.question[:60]!r} recall={recall:.2f} "
            f"calls={result.num_llm_calls} latency={elapsed:.1f}s trace={result.stage_trace}"
        )

    print()
    print(f"n_questions_scored={n_total} (errors={n_errors})")
    if n_total:
        print(f"Strict Recall Rate (all gold columns retrieved): {n_full_recall / n_total:.2%}")
        print(f"Mean Non-Strict Recall (fraction of gold columns retrieved): {recall_sum / n_total:.2%}")
        print(f"Mean LLM calls per question: {total_calls / n_total:.1f}")
        print(f"Mean latency per question: {total_latency / n_total:.1f}s")

    executor.close()


if __name__ == "__main__":
    main()
