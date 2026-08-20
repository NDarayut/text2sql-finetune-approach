"""Scores an existing Spider 1.0 run (scripts/run_spider1_dev.py output) with
the *official* test-suite evaluator (eval/vendor/, vendored from
taoyds/test-suite-sql-eval -- see eval/vendor/README_VENDORED.md), instead of
our own single-instance exact_match_ex.

Why this exists, not just our own scorer: our EX (eval/harness/scoring.py)
executes against one database file per schema. The official leaderboard
metric executes against a *test suite* of ~20-30 perturbed database instances
per schema and requires the result to match on all of them, which is what
stops two semantically different queries from being scored equal just because
one dev database's specific data happens not to distinguish them. This script
is what makes our number genuinely comparable to a paper's reported Spider
dev EX or Exact Set Match, rather than our own similarly-named but looser
measurement.

No --plug_value: that flag is for systems that don't predict literal values
themselves (it substitutes gold's values into the prediction before scoring).
Our writer generates full SQL including literals, so omitting it is the
"with values" mode the tool's own README recommends reporting.

Usage:
    uv run python scripts/eval_spider1_official.py --run-name spider1_dev
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "eval" / "results"
VENDOR_DIR = ROOT / "eval" / "vendor"
TEST_SUITE_DB = ROOT / "data" / "spider1" / "test_suite_database"
TABLES_JSON = ROOT / "data" / "spider1" / "spider" / "tables.json"


def load_predictions(run_name: str) -> list[dict]:
    path = RESULTS_ROOT / run_name / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no predictions at {path} -- run scripts/run_spider1_dev.py first")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    # stable order: numeric qid, so gold/predict line-pairing is deterministic
    # and reruns of this script against the same predictions are reproducible
    rows.sort(key=lambda r: int(r["qid"]))
    return rows


def _one_line(sql: str) -> str:
    """evaluation.py's file format is one query per physical line (blank
    lines are session separators); our writer sometimes emits multi-line SQL
    (e.g. subqueries formatted across lines), which would otherwise be
    misread as extra session breaks and desync gold/predict line counts --
    the exact crash this collapsing prevents. Match on execution semantics
    is unaffected: SQL is whitespace-insensitive."""
    return " ".join(sql.split())


def write_gold_predict(rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    gold_path = out_dir / "official_gold.txt"
    predict_path = out_dir / "official_predict.txt"
    with gold_path.open("w") as gf, predict_path.open("w") as pf:
        for r in rows:
            # single-turn dataset: one flat session (no blank-line separators)
            # is the standard Spider convention -- session boundaries only
            # affect turn-level SParC/CoSQL reporting we don't use.
            gf.write(f"{_one_line(r['gold_sql'])}\t{r['db_id']}\n")
            # blank predicted SQL is legal input to the tool (scores as wrong,
            # doesn't crash it) -- happens when our pipeline produced nothing
            pf.write(f"{_one_line(r['predicted_sql']) or 'SELECT 1'}\n")
    return gold_path, predict_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", default="spider1_dev")
    ap.add_argument("--etype", default="all", choices=["exec", "match", "all"])
    ap.add_argument("--limit", type=int, default=0, help="score only the first N (for a quick sanity check)")
    args = ap.parse_args()

    if not TEST_SUITE_DB.exists():
        sys.exit(f"test-suite databases not found at {TEST_SUITE_DB}")

    run_dir = RESULTS_ROOT / args.run_name
    rows = load_predictions(args.run_name)
    if args.limit:
        rows = rows[: args.limit]
    print(f"scoring {len(rows)} predictions from {run_dir}/predictions.jsonl")

    gold_path, predict_path = write_gold_predict(rows, run_dir)

    cmd = [
        sys.executable, str(VENDOR_DIR / "evaluation.py"),
        "--gold", str(gold_path),
        "--pred", str(predict_path),
        "--db", str(TEST_SUITE_DB),
        "--table", str(TABLES_JSON),
        "--etype", args.etype,
    ]
    print("running:", " ".join(cmd), "\n")
    result = subprocess.run(cmd, capture_output=True, text=True)

    out_path = run_dir / "official_eval_output.txt"
    out_path.write_text(result.stdout + "\n\nSTDERR:\n" + result.stderr)
    print(result.stdout[-6000:])  # the tool's own report is long; tail has the summary tables
    if result.returncode != 0:
        print(f"\nevaluation.py exited {result.returncode}; full output saved to {out_path}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"\nfull output saved to {out_path}")


if __name__ == "__main__":
    main()
