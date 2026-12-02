"""Simulate adaptive self-consistency from a stored run. CPU only, no model calls.

Policy: draw k samples first; if they are unanimous by executed result, stop
and answer; otherwise draw the remaining (n-k) and run the normal pipeline.
The stored run's first k writer samples stand in for the "first draw" (they
are i.i.d. at T=0.8), and for questions that do not stop early the stored
final answer is what the full pipeline produced.

Reports EX under the policy vs the stored EX, and the writer samples saved.

    uv run python scripts/experiments/adaptive_sampling_sim.py --run reviser_ab_sft --k 4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.harness.scoring import score  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402

ROOT = "data/bird/dev_20240627/dev_databases"
_SAMPLED = re.compile(r"csc:sampled(\d+)/(\d+)")


def _key(result):
    """Order-insensitive result identity, as BIRD's scorer compares sets."""
    return frozenset(map(tuple, result.rows)) if result.success else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="reviser_ab_sft")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    preds = [json.loads(l) for l in open(f"eval/results/{args.run}/predictions.jsonl")]

    import threading
    local = threading.local()

    def ex():
        if not hasattr(local, "e"):
            local.e = SQLiteExecutor(ROOT)
        return local.e

    def analyse(p):
        m = next((_SAMPLED.match(t) for t in p["stage_trace"] if _SAMPLED.match(t)), None)
        n_parsed = int(m.group(1)) if m else 0
        samples = p["candidate_sqls"][:n_parsed]
        e = ex()
        gold = e.execute(p["gold_sql"], db_id=p["db_id"])
        keys, correct = [], []
        for sql in samples[: max(args.k)]:
            r = e.execute(sql, db_id=p["db_id"])
            keys.append(_key(r))
            correct.append(bool(r.success and score("bird", r, gold)))
        return p["qid"], p["ex_correct"], keys, correct

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(analyse, preds))

    base = sum(r[1] for r in rows)
    print(f"run={args.run} n={len(rows)} stored EX={base/len(rows):.2%}")
    for k in args.k:
        ex_sim, stopped, flipped_up, flipped_down = 0, 0, 0, 0
        for _qid, stored_ok, keys, correct in rows:
            first = keys[:k]
            if len(first) == k and first[0] is not None and all(x == first[0] for x in first):
                stopped += 1
                ok = correct[0]
                flipped_up += ok and not stored_ok
                flipped_down += stored_ok and not ok
            else:
                ok = stored_ok
            ex_sim += ok
        n = len(rows)
        saved = stopped * (8 - k) / (n * 8)
        print(f"k={k}: stop early on {stopped}/{n} ({stopped/n:.1%})  EX={ex_sim/n:.2%} "
              f"(delta {100*(ex_sim-base)/n:+.2f}pp: +{flipped_up}/-{flipped_down})  "
              f"writer samples saved={saved:.1%}")


if __name__ == "__main__":
    main()
