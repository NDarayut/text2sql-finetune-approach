"""Record every decision the table linker makes on one stress-test question.

Builds the ~445-table schema for the question's database (see mega_schema.py),
runs the linker with its explain record on, and writes the scores, the order
in which tables were considered, which were accepted, the gold tables and
each table's source database to a JSON file. assets/make_figures.py draws
the README's linker walk-through from it.

    uv run python scripts/experiments/linker_trace.py --qid 1025 --out results/linker_trace_1025.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.harness.loaders import load_bird  # noqa: E402
from linker_recall import gold_sets  # noqa: E402
from mega_schema import build_all, index_megas  # noqa: E402
from src.schema_index.table_linker import link_tables_to_budget, table_token_costs  # noqa: E402
from src.writer.ddl_prompt import format_schema_ddl  # noqa: E402
from src.writer.schema_budget import estimate_tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=8000)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    questions = {q.qid: q for q in load_bird("data/bird")}
    picked = [questions[q] for q in args.qid]
    megas = build_all(sorted({q.db_id for q in picked}))
    index = index_megas(megas)
    for q in picked:
        mega, values, vidx, src = megas[q.db_id]
        costs = table_token_costs(mega, lambda fs: format_schema_ddl(mega, fs, values), estimate_tokens)
        explain: dict = {}
        final, hits, note = link_tables_to_budget(mega, q.question, q.evidence, index, costs,
                                                  args.budget, vidx, explain=explain)
        target = {t.name.lower(): {c.name.lower() for c in t.columns} for t in mega.tables if src[t.name] == q.db_id}
        gold_tables, gold_pairs = gold_sets(q.gold_sql, target)
        record = {
            "qid": q.qid, "db_id": q.db_id, "question": q.question, "evidence": q.evidence,
            "gold_sql": q.gold_sql, "n_tables": len(mega.tables), "budget": args.budget,
            "full_schema_tokens": sum(costs.values()),
            "gold_tables": sorted(gold_tables),
            "selected": {t: cols for t, cols in final.items()},
            "value_hits": [{"table": h.table, "column": h.column, "value": h.value, "matched": h.matched}
                           for h in hits],
            "note": note,
            "source_db": {t: src[t] for t in set(explain["scores"]) | {s["table"] for s in explain["steps"]}},
            "costs": {t: costs[t] for t in set(explain["scores"]) | {s["table"] for s in explain["steps"]}},
            **explain,
        }
        out = Path(args.out_dir) / f"linker_trace_{q.qid}.json"
        out.write_text(json.dumps(record, indent=1))
        recall = all(t in {x.lower() for x in final} for t in gold_tables)
        print(f"{q.qid} {q.db_id}: {note}  gold tables {sorted(gold_tables)} all shown={recall}  -> {out}")


if __name__ == "__main__":
    main()
