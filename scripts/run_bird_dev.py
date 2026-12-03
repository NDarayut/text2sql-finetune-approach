"""Benchmarks the system over the **full BIRD dev set** (1,534 questions).

This is the run that makes our numbers comparable to published ones. Everything
measured so far has been on the stratified 88, which is a screening slice: it
tells us whether a change helps, but not where we stand. CSC-SQL reports 58-64%
on full dev for the same base weights we serve, and two independent
configurations of ours both landed on exactly 40.9% on the 88 -- which makes
"our slice is harder than dev average" the leading hypothesis for the gap.
**This script is what tests it.**

Resumable by design. A full-dev run is hours long, and losing it to a crash at
question 1,200 would be worse than the measurement is worth. Predictions are
appended as they complete and already-answered qids are skipped on restart, so
re-invoking the same --run-name continues where it stopped.

Serve one replica per GPU first, then point the runner at both:
    scripts/serve_writer.sh          # GPU 1, port 8000
    scripts/serve_writer_gpu0.sh     # GPU 0, port 8001

Questions are independent, so they run concurrently across --workers threads and
are fanned across the replicas. Sequential execution left the GPU idle through
every schema scan, SQL execution and scoring pass -- measured at 0% utilisation
for stretches -- because one question cannot generate and execute at once.

**Resumable.** Predictions append as they complete and finished qids are skipped
on restart, so re-invoking the same --run-name continues where it stopped, even
after a kill -9 or a reboot. Stop it whenever; pick it up tomorrow.

Example:
    uv run python scripts/run_bird_dev.py --writer-model writer-base \
        --run-name devfull --workers 8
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

from eval.harness.loaders import load_bird  # noqa: E402
from eval.harness.scoring import score  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from scripts.run_stratified import COLLECTION, DATA_DIR, INDEX_DIR, SQLITE_ROOT  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMPool  # noqa: E402
from src.pipeline import make_predict_fn  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer.ddl_writer import DEFAULT_MAX_TOKENS, DEFAULT_TOP_K_GROUPS, DDLSchemaCache  # noqa: E402
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET  # noqa: E402

WARM_CACHE = Path("data/cache")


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
    by_difficulty: dict[str, list] = defaultdict(list)
    by_db: dict[str, list] = defaultdict(list)
    for r in records:
        by_difficulty[r.get("difficulty") or "unknown"].append(r)
        by_db[r["db_id"]].append(r)

    return {
        "benchmark": "bird",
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
        "by_difficulty": {
            k: {
                "n": len(v),
                "execution_accuracy": sum(r["ex_correct"] for r in v) / len(v),
            }
            for k, v in sorted(by_difficulty.items())
        },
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
    parser.add_argument("--limit", type=int, default=0, help="first N dev questions; 0 = all 1,534")
    parser.add_argument("--run-name", default="bird_dev")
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
    parser.add_argument("--top-k-groups", type=int, default=DEFAULT_TOP_K_GROUPS,
                        help="how many distinct-result candidate groups the merge "
                             "prompt shows the reviser. Raising it lets the reviser "
                             "see answers that currently never reach it, at the cost "
                             "of a longer prompt and more ways to be confused.")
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
    parser.add_argument("--harness", choices=["ours", "aicser", "arctic-native"], default="ours",
                        help="'aicser' swaps our pipeline for Aicser CE's unmodified "
                             "text-to-SQL service (scripts/experiments/aicser_harness.py); "
                             "data, model, scoring and outputs stay identical")
    parser.add_argument("--linker", choices=["column", "table"], default="column",
                        help="narrowing strategy when a schema exceeds --token-budget: "
                             "top-k columns (default) or the budget-filling table linker")
    parser.add_argument("--mega", action="store_true",
                        help="stress setting: present each dev database together with all "
                             "522 BIRD-train tables as distractors (scripts/experiments/mega_schema.py)")
    parser.add_argument("--value-hints", action="store_true",
                        help="add question-matched database values to the writer prompt")
    parser.add_argument("--no-resume", action="store_true", help="discard prior predictions")
    args = parser.parse_args()
    if args.reviser_model in ("none", ""):
        args.reviser_model = None

    questions = load_bird(DATA_DIR, "dev")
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
    schema_cache = {}
    value_indexes = None
    mega_values = None
    if args.mega:
        # ~530-table schemas: target + every BIRD-train table, shuffled. The SQL
        # still runs against the real target database.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
        from mega_schema import build_all, index_megas
        megas = build_all(db_ids)
        index = index_megas(megas)
        mega_values = {}
        value_indexes = {}
        for db_id, (mega, values, vidx, _src) in megas.items():
            schema_cache[db_id] = mega
            mega_values[db_id] = values
            value_indexes[db_id] = vidx
        print(f"mega schemas: " + ", ".join(
            f"{d}={len(m.tables)}t" for d, (m, *_r) in megas.items()), flush=True)
    else:
        # Indexing every dev database is only needed when a schema can overflow the
        # budget; on BIRD nothing does, but building it keeps the retrieval fallback
        # available rather than silently absent.
        index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
        for db_id in db_ids:
            schema_cache[db_id] = introspect(executor, db_id)
            index.index_schema(schema_cache[db_id])
        if args.value_hints or args.linker == "table":
            from src.schema_index.value_index import ValueIndex
            value_indexes = {d: ValueIndex.build(Path(SQLITE_ROOT) / d / f"{d}.sqlite") for d in db_ids}
    print(f"indexed {len(db_ids)} databases")

    # --- warm the distinct-value scans before any worker starts ---------------
    # These are the expensive part of a new database (financial.trans has ~1M
    # rows) and they used to be paid lazily, mid-run, by whichever question
    # happened to touch a database first -- with every GPU idle for the
    # duration. Cached to disk so a resumed run pays nothing at all.
    WARM_CACHE.mkdir(parents=True, exist_ok=True)
    ddl_cache = DDLSchemaCache(executor, sample_values=3)
    cache_file = WARM_CACHE / f"distinct_values_s{3}.pkl"
    if mega_values is not None:
        # Mega values come from mega_schema's own cache; never let them reach
        # the shared per-database file that normal runs load.
        ddl_cache._values.update(mega_values)
        cache_file = WARM_CACHE / "mega" / "runner_values_unused.pkl"
    elif cache_file.exists():
        try:
            ddl_cache._values.update(pickle.loads(cache_file.read_bytes()))
        except Exception:
            pass  # a corrupt cache must never block a run; just rebuild it
    missing = [d for d in db_ids if d not in ddl_cache._values]
    if missing:
        print(f"warming distinct-value scans for {len(missing)} database(s)...", flush=True)
        for d in missing:
            t0 = time.time()
            ddl_cache.warm(schema_cache[d])
            print(f"  {d:28s} {time.time()-t0:5.1f}s", flush=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(ddl_cache._values))
        tmp.replace(cache_file)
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

    predict_fn = make_predict_fn(
        writer_client=client,
        reviser_client=reviser_client,
        embedding_index=index,
        token_budget=args.token_budget,
        top_k_groups=args.top_k_groups,
        max_tokens=args.max_tokens,
        n_first=args.adaptive_k,
        schema_cache=schema_cache,   # pre-warmed, read-only, shared
        ddl_cache=ddl_cache,         # pre-warmed, read-only, shared
        linker=args.linker,
        value_indexes=value_indexes,
        value_hints=args.value_hints,
    )
    if args.harness == "aicser":
        # Same served model, same questions, same scorer -- only the harness changes.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
        from aicser_harness import HARNESS_ID, make_aicser_predict_fn
        if args.reviser_model:
            parser.error("--harness aicser is single-model; drop --reviser-model")
        predict_fn = make_aicser_predict_fn(schema_cache, urls, served_model=args.writer_model)
        print(f"harness: {HARNESS_ID}\n", flush=True)
    elif args.harness == "arctic-native":
        # The model's own published inference recipe, as a reference point for
        # what our harness adds or costs it. Single model, single greedy call.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
        from arctic_native import make_arctic_native_predict_fn
        if args.reviser_model:
            parser.error("--harness arctic-native is single-model; drop --reviser-model")
        predict_fn = make_arctic_native_predict_fn(
            client, schema_cache, ddl_cache, max_tokens=args.max_tokens)
        print("harness: arctic-native (published prompt, greedy, 1 call)\n", flush=True)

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
        summary["top_k_groups"] = args.top_k_groups
        summary["max_tokens"] = args.max_tokens
        summary["adaptive_k"] = args.adaptive_k
        summary["token_budget"] = args.token_budget
        summary["linker"] = args.linker
        summary["mega"] = args.mega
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
        ex_correct = bool(pred_result and score("bird", pred_result, gold_result))

        oracle_correct, oracle_rank = ex_correct, (1 if ex_correct else None)
        if not ex_correct:
            for rank, sql in enumerate(candidates, 1):
                r = ex.execute(sql, db_id=q.db_id)
                if r.success and score("bird", r, gold_result):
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
            # lets a base-vs-trained comparison split "revision changed the
            # answer" into fixes and regressions, which the final SQL cannot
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

    print("\nBy difficulty:")
    for level, stats in summary["by_difficulty"].items():
        print(f"  {level:12s} n={stats['n']:4d}  EX={stats['execution_accuracy']:.1%}")

    print("\nReference points on full BIRD dev, Qwen2.5-Coder-7B-Instruct:")
    print("  CSC-SQL SC@4  58.34%   SC@8  62.18%   SC@64 64.45%")
    print("  CSC-SQL CSC@8 64.28%   (+GRPO 66.96%)")
    print("  ours, stratified-88    40.9%  (this run says whether that slice was hard)")

    records = [done[q.qid] for q in questions if q.qid in done]
    trace_counts = Counter(t.split(":")[0] for r in records for t in (r.get("stage_trace") or []))
    print("\nTrace tags:")
    for tag, n in trace_counts.most_common(12):
        print(f"  {n:5d}  {tag}")


if __name__ == "__main__":
    main()
