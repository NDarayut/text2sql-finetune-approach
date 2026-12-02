"""Precondition check for value-level schema linking, CPU-only, no model calls.

Question: how many of a stored run's wrong answers miss a gold *value literal*
(e.g. gold filters `County = 'Amador'` and the prediction uses another
spelling or no filter at all), and would a mechanical question->value matcher
have surfaced that literal when the prompt currently does not?

Our DDL rendering shows only 3 distinct example values per column, so a
literal that is neither among those 3 nor spelled out in the evidence is
something the writer has to guess. This measures the size of that population
before any GPU time is spent on fixing it (the CLAUDE.md precondition rule).

    uv run python scripts/experiments/value_linking_precheck.py --run reviser_ab_sft
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.schema_index.value_index import ValueIndex  # noqa: E402

DB_ROOT = Path("data/bird/dev_20240627/dev_databases")
_LIT = re.compile(r"'((?:[^']|'')*)'")


def literals(sql: str) -> list[str]:
    out = []
    for m in _LIT.finditer(sql or ""):
        v = m.group(1).replace("''", "'").strip("%").strip()
        if len(v) >= 2 and not re.fullmatch(r"[\d.\-/: ]+", v):  # skip numbers/dates
            out.append(v)
    return out


def shown_examples(conn: sqlite3.Connection, table: str, col: str, k: int = 3) -> set[str]:
    """The same values ddl_prompt.collect_distinct_values would show."""
    try:
        rows = conn.execute(
            f'SELECT DISTINCT "{col}" FROM (SELECT "{col}" FROM "{table}" LIMIT 50000) '
            f'WHERE "{col}" IS NOT NULL LIMIT {k}').fetchall()
    except sqlite3.Error:
        return set()
    return {str(r[0]) for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="reviser_ab_sft")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--db-root", default=str(DB_ROOT),
                    help="Spider1: data/spider1/spider/database")
    ap.add_argument("--dev-json", default="data/bird/dev_20240627/dev.json",
                    help="BIRD dev.json, for evidence; pass '' for benchmarks without it")
    args = ap.parse_args()
    db_root = Path(args.db_root)

    dev = ({str(q["question_id"]): q for q in json.load(open(args.dev_json))}
           if args.dev_json else {})
    preds = [json.loads(l) for l in open(f"eval/results/{args.run}/predictions.jsonl")]

    indexes: dict[str, ValueIndex] = {}
    conns: dict[str, sqlite3.Connection] = {}
    stats = Counter()
    by_outcome = defaultdict(Counter)

    for p in preds:
        db = p["db_id"]
        if db not in indexes:
            path = db_root / db / f"{db}.sqlite"
            indexes[db] = ValueIndex.build(path)
            conns[db] = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        idx, conn = indexes[db], conns[db]
        evidence = dev.get(p["qid"], {}).get("evidence", "") or ""
        outcome = "correct" if p["ex_correct"] else "wrong"

        gold_lits = [v for v in literals(p["gold_sql"]) if idx.locate(v)]
        if not gold_lits:
            by_outcome[outcome]["no_db_literal"] += 1
            continue
        by_outcome[outcome]["has_db_literal"] += 1

        hits = idx.match(p["question"], evidence, top_k=args.top_k)
        hit_vals = {h.value.lower() for h in hits}
        pred = (p["predicted_sql"] or "")

        missed = [v for v in gold_lits if v not in pred]
        if missed:
            by_outcome[outcome]["pred_misses_a_gold_literal"] += 1
        for v in missed:
            in_evidence = v.lower() in evidence.lower()
            shown = any(v in shown_examples(conn, t, c) for t, c in idx.locate(v))
            retrieved = v.lower() in hit_vals
            stats[(outcome, "in_evidence" if in_evidence else
                   "shown_in_ddl" if shown else
                   "retrieved" if retrieved else "unreachable")] += 1

        for v in gold_lits:
            stats[("all_gold_literals", "retrieved" if v.lower() in hit_vals else "not_retrieved")] += 1

    print(f"run={args.run}  n={len(preds)}")
    for o in ("wrong", "correct"):
        print(o, dict(by_outcome[o]))
    print("\nmissed gold literals, by what the prompt offered (first matching bucket):")
    for k in sorted(stats):
        print(f"  {k}: {stats[k]}")
    tot = stats[("all_gold_literals", "retrieved")] + stats[("all_gold_literals", "not_retrieved")]
    print(f"\nmatcher recall on all gold DB literals @top{args.top_k}: "
          f"{stats[('all_gold_literals', 'retrieved')]}/{tot}")


if __name__ == "__main__":
    main()
