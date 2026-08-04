"""Runs a (pipeline config, benchmark, split, sample size) combination end to
end and writes structured results to eval/results/<run_id>/.

This is the one entry point both the CLI and the dashboard's run launcher use,
so a run triggered either way produces identical, comparable artifacts.

Current state: wires up loading + gold-SQL execution + scoring. The actual
prediction step is a pluggable `predict_fn` -- Phase 1 verifies the harness
with a trivial baseline; Phases 3-4 plug in the real orchestrator+writer
pipeline once built.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from eval.harness.loaders import LOADERS
from eval.harness.scoring import score
from eval.harness.types import PredictionRecord, Question
from src.execution.base import SQLExecutor

RESULTS_ROOT = Path(__file__).parent / "results"

PredictFn = Callable[[Question, SQLExecutor], tuple[str, int, int, list[str]]]
"""predict_fn(question, executor) -> (predicted_sql, num_llm_calls, num_exploration_rounds, stage_trace)"""


def trivial_baseline(question: Question, executor: SQLExecutor) -> tuple[str, int, int, list[str]]:
    """Sanity-check baseline for Phase 1: always predicts `SELECT 1`. Should
    score ~0% EX (except degenerate gold queries), confirming the harness
    itself isn't silently marking everything correct."""
    return "SELECT 1", 0, 0, ["trivial_baseline"]


def run_benchmark(
    benchmark: str,
    data_dir: str | Path,
    executor: SQLExecutor,
    predict_fn: PredictFn = trivial_baseline,
    split: str = "dev",
    sample_size: int | None = None,
    run_name: str | None = None,
    questions: list[Question] | None = None,
) -> str:
    """questions, when given, is evaluated as-is instead of loading the split.

    sample_size takes a prefix, which on BIRD-dev means a single database
    (the first 89 questions are all california_schools) -- passing an explicit
    list is how a stratified, multi-database sample gets evaluated.
    """
    if benchmark not in LOADERS:
        raise ValueError(f"Unknown benchmark {benchmark!r}; expected one of {list(LOADERS)}")

    if questions is None:
        questions = (
            LOADERS[benchmark](data_dir, split) if benchmark != "spider2-snow" else LOADERS[benchmark](data_dir)
        )
        if sample_size is not None:
            questions = questions[:sample_size]

    run_id = f"{run_name or 'run'}_{benchmark}_{uuid.uuid4().hex[:8]}"
    run_dir = RESULTS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_status(run_dir, status="running", n_done=0, n_total=len(questions))

    records: list[PredictionRecord] = []
    predictions_path = run_dir / "predictions.jsonl"
    for i, q in enumerate(questions, start=1):
        start = time.monotonic()
        try:
            predicted_sql, n_calls, n_rounds, trace = predict_fn(q, executor)
            error = None
        except Exception as e:  # a crashing predict_fn shouldn't kill the whole run
            predicted_sql, n_calls, n_rounds, trace = "", 0, 0, ["predict_fn_exception"]
            error = str(e)
        latency = time.monotonic() - start

        gold_result = executor.execute(q.gold_sql, db_id=q.db_id)
        pred_result = executor.execute(predicted_sql, db_id=q.db_id) if not error else None

        ex_correct = score(benchmark, pred_result, gold_result) if pred_result is not None else False
        exec_error = error or (pred_result.error if pred_result and not pred_result.success else None)

        record = PredictionRecord(
            qid=q.qid,
            db_id=q.db_id,
            question=q.question,
            gold_sql=q.gold_sql,
            predicted_sql=predicted_sql,
            ex_correct=ex_correct,
            execution_error=exec_error,
            latency_seconds=latency,
            num_llm_calls=n_calls,
            num_exploration_rounds=n_rounds,
            stage_trace=trace,
        )
        records.append(record)

        # written after every question (not batched at the end) so a run in
        # progress can be watched live -- both from the terminal and from
        # dashboard/app.py, which polls this same run_dir
        with open(predictions_path, "a") as f:
            f.write(json.dumps(asdict(record)) + "\n")
        _write_summary(run_dir, benchmark, split, records)
        _write_status(run_dir, status="running", n_done=i, n_total=len(questions))

        marker = "OK" if ex_correct else "MISS"
        print(
            f"[{i}/{len(questions)}] [{marker}] db={q.db_id!r} q={q.question[:60]!r} "
            f"latency={latency:.1f}s calls={n_calls} trace={trace}",
            flush=True,
        )

    _write_status(run_dir, status="complete", n_done=len(records), n_total=len(questions))
    return run_id


def _write_status(run_dir: Path, status: str, n_done: int, n_total: int) -> None:
    with open(run_dir / "status.json", "w") as f:
        json.dump({"status": status, "n_done": n_done, "n_total": n_total}, f, indent=2)


def _write_summary(run_dir: Path, benchmark: str, split: str, records: list[PredictionRecord]) -> None:
    n = len(records)
    n_correct = sum(r.ex_correct for r in records)
    summary = {
        "benchmark": benchmark,
        "split": split,
        "n_questions": n,
        "n_correct": n_correct,
        "execution_accuracy": (n_correct / n) if n else 0.0,
        "avg_latency_seconds": (sum(r.latency_seconds for r in records) / n) if n else 0.0,
        "avg_llm_calls": (sum(r.num_llm_calls for r in records) / n) if n else 0.0,
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a Text-to-SQL benchmark pass")
    parser.add_argument("--benchmark", required=True, choices=list(LOADERS))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--sqlite-root", help="Root dir containing per-db_id sqlite files (BIRD/Spider 1.0)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    from src.execution.sqlite_adapter import SQLiteExecutor

    ex = SQLiteExecutor(args.sqlite_root or args.data_dir)
    run_id = run_benchmark(
        benchmark=args.benchmark,
        data_dir=args.data_dir,
        executor=ex,
        split=args.split,
        sample_size=args.sample_size,
        run_name=args.run_name,
    )
    print(f"Run complete: {run_id}")
    print((RESULTS_ROOT / run_id / "summary.json").read_text())
