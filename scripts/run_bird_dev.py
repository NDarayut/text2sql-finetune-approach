"""Benchmarks a writer_mode over the **full BIRD dev set** (1,534 questions).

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

Both backbones must be serving first:
    scripts/serve_writer.sh         # GPU 1, port 8000
    scripts/serve_orchestrator.sh   # GPU 0, port 8001 (legacy writer_mode only)

Cost, extrapolated from the stratified 88 at ~4 questions/minute:

    --writer-mode ddl        1 request/q      ~6-7 hours
    --writer-mode ensemble   2 requests/q     ~11 hours
    --writer-mode csc        2 requests/q,
                             8+8 sequences    much longer -- use --limit
    --writer-mode legacy     7.3 calls/q      ~30+ hours (not recommended)

For anything but `ddl`, prefer `--limit 400` first: 400 questions is enough to
separate configurations that differ by more than ~4 points, and costs a third of
the time.

Example:
    uv run python scripts/run_bird_dev.py --writer-mode ddl --run-name devfull_ddl
    uv run python scripts/run_bird_dev.py --writer-mode csc --limit 400 --run-name dev400_csc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.harness.loaders import load_bird  # noqa: E402
from eval.harness.scoring import score  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from scripts.run_stratified import COLLECTION, DATA_DIR, INDEX_DIR, SQLITE_ROOT  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMClient  # noqa: E402
from src.pipeline import make_predict_fn  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET  # noqa: E402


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
    parser.add_argument("--writer-mode", choices=["ddl", "ensemble", "csc", "legacy"], default="ddl")
    parser.add_argument("--limit", type=int, default=0, help="first N dev questions; 0 = all 1,534")
    parser.add_argument("--run-name", default="bird_dev")
    parser.add_argument("--self-consistency-n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--csc-n-generate", type=int, default=8)
    parser.add_argument("--csc-n-revise", type=int, default=8)
    parser.add_argument("--csc-top-k-groups", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--schema-mode", choices=["orchestrator", "full", "retrieval"],
                        default="orchestrator", help="legacy writer_mode only")
    parser.add_argument("--writer-model", default="writer",
                        help="'writer' = SFT adapter, 'writer-base' = raw instruct weights")
    parser.add_argument("--writer-url", default="http://localhost:8000")
    parser.add_argument("--orchestrator-url", default="http://localhost:8001")
    parser.add_argument("--no-resume", action="store_true", help="discard prior predictions")
    args = parser.parse_args()

    questions = load_bird(DATA_DIR, "dev")
    if args.limit:
        questions = questions[: args.limit]
    db_ids = sorted({q.db_id for q in questions})
    print(f"{len(questions)} questions across {len(db_ids)} databases")
    print(f"writer_mode={args.writer_mode} model={args.writer_model}\n")

    run_dir = RESULTS_ROOT / f"{args.run_name}_{args.writer_mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    records_path = run_dir / "predictions.jsonl"
    if args.no_resume and records_path.exists():
        records_path.unlink()

    done = load_done(records_path)
    if done:
        print(f"resuming: {len(done)} questions already answered\n")

    executor = SQLiteExecutor(SQLITE_ROOT)
    # Indexing every dev database is only needed when a schema can overflow the
    # budget (or for legacy schema_mode); on BIRD nothing does, but building it
    # keeps the retrieval fallback available rather than silently absent.
    index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
    for db_id in db_ids:
        index.index_schema(introspect(executor, db_id))
    print(f"indexed {len(db_ids)} databases\n")

    predict_fn = make_predict_fn(
        orchestrator_client=VLLMClient(base_url=args.orchestrator_url, model="orchestrator"),
        writer_client=VLLMClient(base_url=args.writer_url, model=args.writer_model),
        embedding_index=index,
        writer_mode=args.writer_mode,
        csc_n_generate=args.csc_n_generate,
        csc_n_revise=args.csc_n_revise,
        csc_top_k_groups=args.csc_top_k_groups,
        schema_mode=args.schema_mode,
        self_consistency_n=args.self_consistency_n,
        temperature=args.temperature,
        token_budget=args.token_budget,
    )

    started = time.time()
    n_new = 0
    for i, q in enumerate(questions, 1):
        if q.qid in done:
            continue

        t0 = time.time()
        try:
            predicted_sql, n_calls, n_rounds, trace, *extra = predict_fn(q, executor)
            error = None
        except Exception as exc:  # one bad question must not end a 7-hour run
            predicted_sql, n_calls, n_rounds, trace, extra = "", 0, 0, [f"error:{exc}"], []
            error = str(exc)
        latency = time.time() - t0

        candidates = extra[0] if extra else []
        gold_result = executor.execute(q.gold_sql, db_id=q.db_id)
        pred_result = executor.execute(predicted_sql, db_id=q.db_id) if predicted_sql else None
        ex_correct = bool(pred_result and score("bird", pred_result, gold_result))

        oracle_correct, oracle_rank = ex_correct, (1 if ex_correct else None)
        if not ex_correct:
            for rank, sql in enumerate(candidates, 1):
                r = executor.execute(sql, db_id=q.db_id)
                if r.success and score("bird", r, gold_result):
                    oracle_correct, oracle_rank = True, rank
                    break

        record = {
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
        }
        with records_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        done[q.qid] = record
        n_new += 1

        if n_new % 25 == 0 or i == len(questions):
            so_far = list(done.values())
            acc = sum(r["ex_correct"] for r in so_far) / len(so_far)
            rate = n_new / max(1e-9, (time.time() - started) / 60)
            remaining = (len(questions) - len(done)) / max(1e-9, rate)
            (run_dir / "status.json").write_text(json.dumps({
                "status": "running", "n_done": len(done), "n_total": len(questions),
                "execution_accuracy": acc, "eta_minutes": round(remaining, 1),
            }, indent=2))
            print(f"[{len(done):4d}/{len(questions)}] EX={acc:.1%}  "
                  f"{rate:.1f} q/min  ETA {remaining/60:.1f}h", flush=True)

    records = [done[q.qid] for q in questions if q.qid in done]
    summary = summarize(records, time.time() - started)
    summary["writer_mode"] = args.writer_mode
    summary["writer_model"] = args.writer_model
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "status.json").write_text(json.dumps(
        {"status": "complete", "n_done": len(records), "n_total": len(questions)}, indent=2))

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

    trace_counts = Counter(t.split(":")[0] for r in records for t in (r.get("stage_trace") or []))
    print("\nTrace tags:")
    for tag, n in trace_counts.most_common(12):
        print(f"  {n:5d}  {tag}")


if __name__ == "__main__":
    main()
