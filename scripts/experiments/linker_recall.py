"""Schema-linking recall on the ~530-table "mega" BIRD setting. CPU only, no LLM.

Does the linker hand the writer every table and column the gold SQL needs,
and at what prompt size? A column the writer is never shown is unrecoverable
downstream (Phase 3: EX 50% when linking kept all gold columns vs 3% when it
dropped one), so strict recall is the number that bounds end-to-end EX.

Arms:
  col25    current harness path: top-25 columns + PK/FK  (linking.retrieval_only_schema)
  col100   same, top-100 -- control: is any gain just "more columns"?
  tblNk    new table-level linker, budget N tokens, with value evidence
  tbl8k-nv new linker without the value index (ablation)
  tbl8k-noadj new linker without the FK-adjacency prior (ablation)
  tbl8k-seed4 new linker with 4 seed tables instead of the default 2
  tbl8k-noseed new linker without relevance seeding (ablation)

    uv run python scripts/experiments/linker_recall.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.harness.loaders import load_bird  # noqa: E402
from mega_schema import build_all, index_megas  # noqa: E402
from src.execution.sql_analysis import extract_referenced_tables_columns  # noqa: E402
from src.schema_index.linking import retrieval_only_schema  # noqa: E402
from src.schema_index.table_linker import link_tables_to_budget, table_token_costs  # noqa: E402
from src.writer.ddl_prompt import format_schema_ddl  # noqa: E402
from src.writer.schema_budget import estimate_tokens  # noqa: E402


def gold_sets(sql: str, target_tables: dict[str, list[str]]):
    """(gold tables, gold (table,col) pairs), lower-cased, unresolved columns
    attributed to whichever gold table has them."""
    try:
        tree = sqlglot.parse_one(sql, dialect="sqlite")
        tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    except Exception:
        return set(), set()
    tables &= set(target_tables)
    pairs = set()
    for t, c in extract_referenced_tables_columns(sql):
        if not c or c == "*":
            continue
        t, c = t.lower(), c.lower()
        if not t:
            owners = [tt for tt in tables if c in target_tables[tt]]
            if len(owners) != 1:
                continue
            t = owners[0]
        if t in target_tables and c in target_tables[t]:
            pairs.add((t, c))
    return tables, pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval/results/linker_recall_mega")
    args = ap.parse_args()

    questions = load_bird("data/bird")
    if args.limit:
        questions = questions[: args.limit]
    db_ids = sorted({q.db_id for q in questions})
    print(f"{len(questions)} questions, {len(db_ids)} target dbs; building mega schemas...", flush=True)
    megas = build_all(db_ids)
    index = index_megas(megas)

    costs, full_tok = {}, {}
    for db, (mega, values, _v, src) in megas.items():
        render = lambda fs, m=mega, v=values: format_schema_ddl(m, fs, v)
        costs[db] = table_token_costs(mega, render, estimate_tokens)
        full_tok[db] = sum(costs[db].values())
        n_target = sum(1 for s in src.values() if s == db)
        print(f"  {db:26s} {len(mega.tables)} tables ({n_target} target)  ~{full_tok[db]:,} tok whole", flush=True)

    arms = {
        "col25": lambda q, m, vi, c: (retrieval_only_schema(m, q.question, q.evidence, index, top_k=25), None),
        "col100": lambda q, m, vi, c: (retrieval_only_schema(m, q.question, q.evidence, index, top_k=100), None),
        "tbl4k": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 4000, vi)[:2],
        "tbl8k": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 8000, vi)[:2],
        "tbl8k-nv": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 8000, None)[:2],
        "tbl8k-noadj": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 8000, vi,
                                                                 adjacency_bonus=0.0)[:2],
        "tbl8k-seed4": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 8000, vi,
                                                                 n_seeds=4)[:2],
        "tbl8k-noseed": lambda q, m, vi, c: link_tables_to_budget(m, q.question, q.evidence, index, c, 8000, vi,
                                                                  n_seeds=0)[:2],
    }
    agg = {a: defaultdict(float) for a in arms}
    rows = []
    for i, q in enumerate(questions):
        mega, values, vidx, src = megas[q.db_id]
        target_tables = {t.name.lower(): {c.name.lower() for c in t.columns}
                         for t in mega.tables if src[t.name] == q.db_id}
        g_tables, g_pairs = gold_sets(q.gold_sql, target_tables)
        if not g_tables:
            continue
        row = {"qid": q.qid, "db_id": q.db_id, "difficulty": q.difficulty}
        for name, fn in arms.items():
            t0 = time.time()
            final, _hits = fn(q, mega, vidx, costs[q.db_id])
            dt = time.time() - t0
            kept = {t.lower(): {c.lower() for c in cols} for t, cols in final.items()}
            t_ok = g_tables <= set(kept)
            c_ok = all(t in kept and c in kept[t] for t, c in g_pairs)
            n_distract = sum(1 for t in final if src[t] != q.db_id)
            tok = estimate_tokens(format_schema_ddl(mega, final, values))
            a = agg[name]
            a["n"] += 1; a["table_srr"] += t_ok; a["col_srr"] += c_ok
            a["tokens"] += tok; a["tables"] += len(final); a["distractors"] += n_distract
            a["seconds"] += dt
            row[name] = {"t_ok": t_ok, "c_ok": c_ok, "tok": tok, "n_tables": len(final)}
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(questions)}  " + "  ".join(
                f"{n}:{agg[n]['col_srr']/agg[n]['n']:.1%}" for n in arms), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_question.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    summary = {}
    print(f"\n{'arm':10s} {'tableSRR':>9s} {'colSRR':>8s} {'tokens':>8s} {'tables':>7s} {'distract':>9s} {'ms/q':>6s}")
    for name, a in agg.items():
        n = a["n"]
        summary[name] = {k: (v / n if k != "n" else v) for k, v in a.items()}
        print(f"{name:10s} {a['table_srr']/n:9.1%} {a['col_srr']/n:8.1%} {a['tokens']/n:8.0f} "
              f"{a['tables']/n:7.1f} {a['distractors']/n:9.1f} {1000*a['seconds']/n:6.0f}")
    summary["mega_full_tokens"] = full_tok
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
