"""What's the *official* test-suite oracle EX for an existing Spider1 run --
i.e. if selection were perfect, what's the ceiling?

scripts/eval_spider1_official.py scores only the one SQL the pipeline picked.
This scores every candidate the writer generated for each question (stored in
predictions.jsonl's candidate_sqls) against the official test-suite evaluator,
and counts a question as an oracle hit if *any* candidate matches. This is the
number that decides what's worth investing in next: if the oracle ceiling is
already at or above a target, the gap is a selection problem (train/improve
the reviser); if the oracle itself falls short, no amount of selection can
close it -- that's a generation problem (more samples, better prompting, or
training the writer on this benchmark).

Uses eval/vendor/exec_eval.py::eval_exec_match directly rather than shelling
out to evaluation.py per candidate -- ~8x the queries of the single-answer
official eval, so avoiding a fresh process per call matters.

Usage:
    uv run python scripts/eval_spider1_oracle.py --run-name spider1_dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "eval" / "results"
VENDOR_DIR = ROOT / "eval" / "vendor"
TEST_SUITE_DB = ROOT / "data" / "spider1" / "test_suite_database"

sys.path.insert(0, str(VENDOR_DIR))  # vendor/ uses flat imports (process_sql, exec_eval), not a package


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", default="spider1_dev")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N questions (sanity check)")
    args = ap.parse_args()

    from evaluation import Evaluator, build_foreign_key_map_from_json  # noqa: E402
    from exec_eval import eval_exec_match  # noqa: E402
    from process_sql import Schema, get_schema, get_sql  # noqa: E402

    run_dir = RESULTS_ROOT / args.run_name
    rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r["qid"]))
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} questions from {run_dir}/predictions.jsonl")

    evaluator = Evaluator()
    schema_cache: dict[str, Schema] = {}

    by_hardness: dict[str, list[bool]] = {}
    oracle_hits = 0
    already_hit_by_top1 = 0  # sanity cross-check against eval_spider1_official.py's own number

    for i, r in enumerate(rows, 1):
        db_id = r["db_id"]
        db_path = TEST_SUITE_DB / db_id / f"{db_id}.sqlite"
        gold_sql = " ".join(r["gold_sql"].split())

        if db_id not in schema_cache:
            schema_cache[db_id] = Schema(get_schema(str(db_path)))
        hardness = evaluator.eval_hardness(get_sql(schema_cache[db_id], gold_sql))
        by_hardness.setdefault(hardness, [])

        candidates = [r["predicted_sql"]] + list(r.get("candidate_sqls") or [])
        seen = set()
        hit = False
        top1_hit = False
        for j, cand in enumerate(candidates):
            cand = " ".join((cand or "SELECT 1").split())
            if cand in seen:
                continue
            seen.add(cand)
            ok = bool(eval_exec_match(
                db=str(db_path), p_str=cand, g_str=gold_sql,
                plug_value=False, keep_distinct=False, progress_bar_for_each_datapoint=False,
            ))
            if ok:
                hit = True
                if j == 0:
                    top1_hit = True
                break  # oracle: first match is enough

        by_hardness[hardness].append(hit)
        oracle_hits += hit
        already_hit_by_top1 += top1_hit

        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  oracle so far: {oracle_hits/i:.1%}", flush=True)

    total = len(rows)
    print(f"\n=== official test-suite ORACLE EX, {args.run_name} ===")
    print(f"top-1 (sanity check vs eval_spider1_official.py): {already_hit_by_top1/total:.1%}")
    print(f"oracle (best of all candidates):                  {oracle_hits/total:.1%}  ({oracle_hits}/{total})")
    print("\nby hardness:")
    for level in ["easy", "medium", "hard", "extra"]:
        vals = by_hardness.get(level, [])
        if vals:
            print(f"  {level:8s} n={len(vals):4d}  oracle={sum(vals)/len(vals):.1%}")


if __name__ == "__main__":
    main()
