"""Scores a scripts/run_spider2_lite_local.py run with the *official*
Spider2-Lite grader (eval/vendor/spider2_lite/, vendored from xlang-ai/Spider2
-- see eval/vendor/spider2_lite/README_VENDORED.md), instead of the runner's
own in-loop diagnostic EX.

Why this exists, not just the runner's own scorer: gold SQL is shipped for
only ~24/135 local questions, so exact_match_ex against gold_sql (what BIRD/
Spider1's own runners use) is blind on the other ~111. The official grader
instead executes our predicted SQL itself and compares the *result* against
evaluation_suite/gold/exec_result/ (shipped for all 135, with a per-question
condition_cols/ignore_order tolerance) -- the same thing the Spider2-Lite
leaderboard actually measures.

Must run the vendored copy *in place* under data/spider2/spider2-lite/
evaluation_suite/, not eval/vendor/spider2_lite/'s copy: its own root_dir
logic derives from `__file__`'s location to find spider2-lite.jsonl and
resource/databases/ two directories up, so a relocated copy resolves the
wrong paths. eval/vendor/spider2_lite/ exists for provenance/diffing only.

Usage:
    uv run python scripts/eval_spider2_lite_local.py --run-name spider2_lite_local
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "eval" / "results"
SPIDER2_LITE = ROOT / "data" / "spider2" / "spider2-lite"
EVAL_SUITE = SPIDER2_LITE / "evaluation_suite"
GOLD_DIR = EVAL_SUITE / "gold"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", default="spider2_lite_local")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()

    run_dir = RESULTS_ROOT / args.run_name
    pred_sql_dir = run_dir / "pred_sql"
    if not pred_sql_dir.exists():
        raise FileNotFoundError(f"no predicted SQL at {pred_sql_dir} -- run scripts/run_spider2_lite_local.py first")
    n_sql = len(list(pred_sql_dir.glob("*.sql")))
    print(f"{n_sql} predicted .sql files in {pred_sql_dir}")

    cmd = [
        sys.executable, str(EVAL_SUITE / "evaluate.py"),
        "--mode", "sql",
        "--result_dir", str(pred_sql_dir.resolve()),
        "--gold_dir", str(GOLD_DIR.resolve()),
        "--max_workers", str(args.max_workers),
        "--timeout", str(args.timeout),
    ]
    print(f"running: {' '.join(cmd)}\n(cwd={EVAL_SUITE})\n", flush=True)
    proc = subprocess.run(cmd, cwd=str(EVAL_SUITE), capture_output=True, text=True)
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print(proc.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"evaluate.py exited {proc.returncode}")

    # evaluate.py writes <result_dir>-ids.csv (correct instance_ids) next to
    # the prediction dir -- pull the count out rather than re-parsing stdout.
    ids_csv = Path(f"{pred_sql_dir.resolve()}-ids.csv")
    n_correct = 0
    if ids_csv.exists():
        n_correct = max(0, len(ids_csv.read_text().splitlines()) - 1)  # minus header

    total_local = 135
    summary = {
        "benchmark": "spider2-lite-local",
        "n_scored": n_sql,
        "n_correct": n_correct,
        "official_execution_accuracy": n_correct / total_local,
        "official_execution_accuracy_of_scored": n_correct / max(1, n_sql),
    }
    (run_dir / "official_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== official Spider2-Lite (local subset) score ===")
    print(f"correct:                 {n_correct}/{total_local}")
    print(f"official EX (of 135):    {summary['official_execution_accuracy']:.2%}")
    print(f"-> {run_dir / 'official_summary.json'}")


if __name__ == "__main__":
    main()
