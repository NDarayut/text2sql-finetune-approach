"""Benchmarks the system over the **full Spider 1.0 dev set** (1,034 questions,
20 databases) -- the same pipeline and, by default, the same trained reviser
just validated on BIRD dev, pointed at a different benchmark for the first time.

Nothing in the pipeline is BIRD-specific by construction: schema introspection
reads real SQLite files regardless of source, BIRD's per-column description
CSVs degrade to an empty dict when absent (see src/execution/bird_descriptions.py),
and `exact_match_ex` is Spider 1.0's own scoring rule too, not a BIRD stand-in
(see eval/harness/scoring.py). This script is what tests whether "nothing is
BIRD-specific" survives contact with a different benchmark, rather than
assuming it from the design.

One thing IS different and worth watching in the results: BIRD ships evidence
hints and per-column descriptions/value_description; Spider 1.0 ships neither.
The writer's schema-linking and literal-grounding advantages measured on BIRD
partly came from that metadata (see the system-overview artifact), so a gap
between BIRD and Spider1 accuracy is expected and does not by itself indicate
a pipeline bug.

Structurally a copy of scripts/run_bird_dev.py (loader, paths, index dir and
cache file swapped for Spider 1.0's own) rather than a generalized shared
runner, so a benchmark-specific quirk in one never silently changes the other's
behavior.

Serve the writer and (optionally) reviser first:
    scripts/serve_writer.sh              # or serve_writer_sft.sh for the SFT adapter
    scripts/serve_reviser_sft.sh         # omit --reviser-model to skip this

Example:
    uv run python scripts/run_spider1_dev.py --writer-model writer-base \
        --reviser-model reviser --reviser-urls http://localhost:8001 \
        --run-name spider1_dev --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.harness.loaders import load_spider1  # noqa: E402
from eval.harness.scoring import score  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMPool  # noqa: E402
from src.pipeline import make_predict_fn  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer.ddl_writer import DEFAULT_MAX_TOKENS, DDLSchemaCache  # noqa: E402
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET  # noqa: E402

BENCHMARK = "spider1"
DATA_DIR = "data/spider1"
SQLITE_ROOT = "data/spider1/spider/database"
INDEX_DIR = "data/indexes/spider1_dev"
COLLECTION = "spider1_dev"
WARM_CACHE = Path("data/cache")
CACHE_FILE = WARM_CACHE / "distinct_values_spider1_s3.pkl"  # separate from BIRD's cache -- disjoint db_ids, but never share the file


def load_done(path: Path) -> dict[str, dict]:
    """Previously completed predictions, keyed by qid. Malformed trailing lines
    are dropped rather than fatal -- a run killed mid-write leaves a partial
    final line, and that must not block the resume it exists to enable."""
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        done[record["qid"]] = record
    return done


def summarize(records: list[dict], elapsed: float) -> dict:
    total = len(records)
    by_db: dict[str, list] = defaultdict(list)
    for r in records:
        by_db[r["db_id"]].append(r)

    return {
        "benchmark": BENCHMARK,
        "split": "dev",
        "n_questions": total,
        "n_correct": sum(r["ex_correct"] for r in records),
        "execution_accuracy": sum(r["ex_correct"] for r in records) / max(1, total),
        "oracle_execution_accuracy": sum(r["oracle_correct"] for r in records) / max(1, total),
        "n_lost_to_selection": sum(
            1 for r in records if r["oracle_correct"] and not r["ex_correct"]
        ),
        "execute_rate": sum(r["executed"] for r in records) / max(1, total),
        "avg_llm_calls": sum(r["num_llm_calls"] for r in records) / max(1, total),
        "avg_latency_seconds": sum(r["latency_seconds"] for r in records) / max(1, total),
        "by_database": {
            k: {
                "n": len(v),
                "execution_accuracy": sum(r["ex_correct"] for r in v) / len(v),
            }
            for k, v in sorted(by_db.items())
        },
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="first N dev questions; 0 = all 1,034")
    parser.add_argument("--run-name", default="spider1_dev")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--writer-model", default="arctic",
                        help="served name of the writer (scripts/serve_arctic.sh)")
    parser.add_argument("--writer-urls", default="http://localhost:8000",
                        help="comma-separated vLLM replicas, one per GPU")
    parser.add_argument("--reviser-model", default="reviser",
                        help="model name for the merge-revision call: 'reviser' "
                             "(scripts/serve_reviser_sft.sh). 'none' = the writer "
                             "serves both roles.")
    parser.add_argument("--reviser-urls", default="http://localhost:8001",
                        help="comma-separated vLLM replicas for --reviser-model")
    parser.add_argument("--adaptive-k", type=int, default=0,
                        help="adaptive sampling: draw K writer samples first and stop if they "
                             "all return the same rows; 0 = off (draw all 8 at once)")
    parser.add_argument("--workers", type=int, default=16,
                        help="questions in flight at once; keeps the GPUs fed while "
                             "other questions execute SQL and score")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="writer generation budget; the default stops Arctic's rare runaway "
                             "repetition loops without truncating real answers. "
                             "The reviser's budget is unaffected.")
    parser.add_argument("--harness", choices=["ours", "aicser"], default="ours",
                        help="'aicser' swaps our pipeline for Aicser CE's unmodified "
                             "text-to-SQL service (scripts/experiments/aicser_harness.py); "
                             "data, model, scoring and outputs stay identical")
    parser.add_argument("--linker", choices=["column", "table"], default="column",
                        help="narrowing strategy when a schema exceeds --token-budget")
    parser.add_argument("--value-hints", action="store_true",
                        help="add question-matched database values to the writer prompt")
    parser.add_argument("--no-resume", action="store_true", help="discard prior predictions")
    args = parser.parse_args()
    if args.reviser_model in ("none", ""):
        args.reviser_model = None

    questions = load_spider1(DATA_DIR, "dev")
    if args.limit:
        questions = questions[: args.limit]
    db_ids = sorted({q.db_id for q in questions})
    print(f"{len(questions)} questions across {len(db_ids)} databases")
    print(f"model={args.writer_model}\n")

    run_dir = RESULTS_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    records_path = run_dir / "predictions.jsonl"
    if args.no_resume and records_path.exists():
        records_path.unlink()

    done = load_done(records_path)
    if done:
        print(f"resuming: {len(done)} questions already answered\n")

    executor = SQLiteExecutor(SQLITE_ROOT)
    # Indexing every dev database is only needed when a schema can overflow the
    # budget; on Spider 1.0 nothing does (largest measured at 1,945 tokens), but
    # building it keeps the retrieval fallback available rather than silently absent.
    index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
    schema_cache = {}
    for db_id in db_ids:
        schema_cache[db_id] = introspect(executor, db_id)
        index.index_schema(schema_cache[db_id])
    print(f"indexed {len(db_ids)} databases")

    # --- warm the distinct-value scans before any worker starts ---------------
    WARM_CACHE.mkdir(parents=True, exist_ok=True)
    ddl_cache = DDLSchemaCache(executor, sample_values=3)
    if CACHE_FILE.exists():
        try:
            ddl_cache._values.update(pickle.loads(CACHE_FILE.read_bytes()))
        except Exception:
            pass  # a corrupt cache must never block a run; just rebuild it
    missing = [d for d in db_ids if d not in ddl_cache._values]
    if missing:
        print(f"warming distinct-value scans for {len(missing)} database(s)...", flush=True)
        for d in missing:
            t0 = time.time()
            ddl_cache.warm(schema_cache[d])
            print(f"  {d:28s} {time.time()-t0:5.1f}s", flush=True)
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(ddl_cache._values))
        tmp.replace(CACHE_FILE)
    print(f"schema caches warm ({len(ddl_cache._values)} databases)\n", flush=True)

    urls = [u.strip() for u in args.writer_urls.split(",") if u.strip()]
    client = VLLMPool(urls, model=args.writer_model)
    print(f"replicas: {', '.join(urls)}   workers: {args.workers}\n", flush=True)

    reviser_client = None
    if args.reviser_model:
        if not args.reviser_urls:
            parser.error("--reviser-model requires --reviser-urls")
        reviser_urls = [u.strip() for u in args.reviser_urls.split(",") if u.strip()]
        reviser_client = VLLMPool(reviser_urls, model=args.reviser_model)
        print(f"reviser: {args.reviser_model} @ {', '.join(reviser_urls)}\n", flush=True)

    value_indexes = None
    if args.value_hints or args.linker == "table":
        from src.schema_index.value_index import ValueIndex
        value_indexes = {d: ValueIndex.build(executor.db_root / executor.db_path_template.format(db_id=d))
                         for d in db_ids}
    predict_fn = make_predict_fn(
        writer_client=client,
        reviser_client=reviser_client,
        embedding_index=index,
        token_budget=args.token_budget,
        max_tokens=args.max_tokens,
        n_first=args.adaptive_k,
        schema_cache=schema_cache,
        linker=args.linker,
        value_indexes=value_indexes,
        value_hints=args.value_hints,   # pre-warmed, read-only, shared
        ddl_cache=ddl_cache,         # pre-warmed, read-only, shared
    )
    if args.harness == "aicser":
        # Same served model, same questions, same scorer -- only the harness changes.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
        from aicser_harness import HARNESS_ID, make_aicser_predict_fn
        if args.reviser_model:
            parser.error("--harness aicser is single-model; drop --reviser-model")
        predict_fn = make_aicser_predict_fn(schema_cache, urls, served_model=args.writer_model)
        print(f"harness: {HARNESS_ID}\n", flush=True)

    status_path = run_dir / "status.json"
    lock = threading.Lock()
    started = time.time()
    counter = {"new": 0}

    def write_progress(final: bool = False) -> dict:
        """Status and a live summary, so the dashboard can show a run in flight
        rather than only after it ends. Called under `lock`."""
        records = [done[q.qid] for q in questions if q.qid in done]
        summary = summarize(records, time.time() - started)
        summary["writer_model"] = args.writer_model
        summary["workers"] = args.workers
        summary["replicas"] = urls
        summary["reviser_model"] = args.reviser_model  # None => writer served both roles
        summary["harness"] = args.harness
        summary["max_tokens"] = args.max_tokens
        summary["adaptive_k"] = args.adaptive_k
        summary["linker"] = args.linker
        summary["value_hints"] = args.value_hints
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        elapsed = time.time() - started
        rate = counter["new"] / max(1e-9, elapsed / 60)
        remaining = (len(questions) - len(done)) / max(1e-9, rate)
        status_path.write_text(json.dumps({
            "status": "complete" if final else "running",
            "n_done": len(done), "n_total": len(questions),
            "execution_accuracy": summary["execution_accuracy"],
            "questions_per_minute": round(rate, 2),
            "eta_minutes": None if final else round(remaining, 1),
        }, indent=2))
        return summary

    # Visible in the dashboard from the moment it starts, not from question 25.
    with lock:
        write_progress()

    todo = [q for q in questions if q.qid not in done]
    print(f"{len(todo)} questions to do\n", flush=True)

    # Each worker needs its own SQLite handles: sqlite3 connections belong to the
    # thread that opened them, and SQLiteExecutor caches one per db_id.
    local = threading.local()

    def worker_executor() -> SQLiteExecutor:
        if not hasattr(local, "ex"):
            local.ex = SQLiteExecutor(SQLITE_ROOT)
        return local.ex

    def process(q) -> dict:
        ex = worker_executor()
        t0 = time.time()
        try:
            predicted_sql, n_calls, n_rounds, trace, *extra = predict_fn(q, ex)
            error = None
        except Exception as exc:  # one bad question must not end a long run
            predicted_sql, n_calls, n_rounds, trace, extra = "", 0, 0, [f"error:{exc}"], []
            error = str(exc)
        latency = time.time() - t0

        candidates = extra[0] if extra else []
        pre_revision_sql = extra[1] if len(extra) > 1 else None
        gold_result = ex.execute(q.gold_sql, db_id=q.db_id)
        pred_result = ex.execute(predicted_sql, db_id=q.db_id) if predicted_sql else None
        ex_correct = bool(pred_result and score(BENCHMARK, pred_result, gold_result))

        oracle_correct, oracle_rank = ex_correct, (1 if ex_correct else None)
        if not ex_correct:
            for rank, sql in enumerate(candidates, 1):
                r = ex.execute(sql, db_id=q.db_id)
                if r.success and score(BENCHMARK, r, gold_result):
                    oracle_correct, oracle_rank = True, rank
                    break

        return {
            "qid": q.qid, "db_id": q.db_id, "difficulty": q.difficulty,
            "question": q.question, "gold_sql": q.gold_sql,
            "predicted_sql": predicted_sql,
            "ex_correct": ex_correct,
            "executed": bool(pred_result and pred_result.success),
            "execution_error": error,
            "oracle_correct": oracle_correct, "oracle_rank": oracle_rank,
            "num_llm_calls": n_calls, "num_exploration_rounds": n_rounds,
            "latency_seconds": latency, "stage_trace": trace,
            "candidate_sqls": candidates,
            "pre_revision_sql": pre_revision_sql,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, q): q for q in todo}
        for fut in as_completed(futures):
            record = fut.result()
            # One writer at a time, flushed and fsynced: the checkpoint is the
            # only thing standing between a kill -9 and losing hours of work.
            with lock:
                with records_path.open("a") as fh:
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                done[record["qid"]] = record
                counter["new"] += 1
                if counter["new"] % 5 == 0 or len(done) == len(questions):
                    summary = write_progress()
                    elapsed = time.time() - started
                    rate = counter["new"] / max(1e-9, elapsed / 60)
                    remaining = (len(questions) - len(done)) / max(1e-9, rate)
                    print(f"[{len(done):4d}/{len(questions)}] "
                          f"EX={summary['execution_accuracy']:.1%}  "
                          f"{rate:.1f} q/min  ETA {remaining/60:.1f}h", flush=True)

    with lock:
        summary = write_progress(final=True)

    print(f"\n=== {run_dir.name} ===")
    print(f"EX:                {summary['execution_accuracy']:.2%} "
          f"({summary['n_correct']}/{summary['n_questions']})")
    print(f"Oracle EX:         {summary['oracle_execution_accuracy']:.2%}")
    print(f"Lost to selection: {summary['n_lost_to_selection']}")
    print(f"Executes:          {summary['execute_rate']:.1%}")
    print(f"Avg LLM calls:     {summary['avg_llm_calls']:.2f}")
    print(f"Avg latency:       {summary['avg_latency_seconds']:.1f}s")

    records = [done[q.qid] for q in questions if q.qid in done]
    trace_counts = Counter(t.split(":")[0] for r in records for t in (r.get("stage_trace") or []))
    print("\nTrace tags:")
    for tag, n in trace_counts.most_common(12):
        print(f"  {n:5d}  {tag}")


if __name__ == "__main__":
    main()
