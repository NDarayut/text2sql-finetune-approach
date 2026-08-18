"""Builds a merge-revision training corpus from Spider 1.0-train, to be mixed
with data/grpo/merge_revision_corpus.jsonl (BIRD-train) into one reviser
training set that spans both benchmarks' schemas.

Why: the existing reviser was trained purely on BIRD-train's 68 databases and
transferred to Spider1 dev untested. Spider1-train adds 146 *different*
databases (zero overlap with Spider1-dev's 20 -- verified before this script
was written), taking the combined corpus from 68 to 214 distinct schemas. A
reviser trained across that much more schema diversity is the direct way to
make it generalize rather than pattern-match BIRD's specific naming
conventions and domains.

Same method as training/grpo/build_corpus.py, deliberately not shared code:
sample 8 candidates from the (current, live) writer, execute and group them,
keep only the questions where the samples disagree, record the top two groups
plus gold. Mirrors that script exactly except for the loader, which normalizes
Spider1's question schema (query/db_id, no evidence field) to the same shape.

Generated against the *current* pipeline and prompt format -- not reused from
an earlier interface -- so this doesn't repeat the writer-SFT staleness
mistake (see the leaderboard artifact's BIRD row #3).

    uv run python training/grpo/build_corpus_spider1.py --limit 2500 --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMPool  # noqa: E402
from src.writer.ddl_prompt import ddl_sql_prompt, parse_think_answer  # noqa: E402
from src.writer.ddl_writer import (  # noqa: E402
    DDLSchemaCache,
    _effective_schema,
    group_by_result,
    merge_revision_prompt,
    repair_sql,
)
from src.writer.schema_budget import (  # noqa: E402
    DEFAULT_TOKEN_BUDGET,
    estimate_tokens,
    fit_schema_to_budget,
)

TRAIN_FILES = [Path("data/spider1/spider/train_spider.json"), Path("data/spider1/spider/train_others.json")]
TRAIN_DBS = Path("data/spider1/spider/database")
OUT = Path("data/grpo/merge_revision_corpus_spider1.jsonl")


def load_train(limit: int, seed: int) -> list[dict]:
    """Normalizes Spider1's question shape to the same {question, evidence,
    SQL, db_id, qid} shape build_corpus.py's BIRD rows use, so the rest of
    this script -- and training/sft/build_reviser_dataset.py downstream --
    doesn't need to know which benchmark a row came from."""
    rows = []
    for path in TRAIN_FILES:
        rows.extend(json.loads(path.read_text()))
    for i, r in enumerate(rows):
        r["qid"] = f"spider1-{i}"
        r["SQL"] = r["query"]
        r["evidence"] = None  # Spider1 ships no evidence hints, unlike BIRD
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=2500, help="questions to sample; 0 = all 8,659")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-generate", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--writer-urls", default="http://localhost:8000,http://localhost:8001")
    ap.add_argument("--writer-model", default="writer-base")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    questions = load_train(args.limit, args.seed)
    db_ids = sorted({q["db_id"] for q in questions})
    print(f"{len(questions)} questions across {len(db_ids)} Spider1-train databases")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["qid"])
            except json.JSONDecodeError:
                continue
        print(f"resuming: {len(done)} questions already processed")

    warm_ex = SQLiteExecutor(str(TRAIN_DBS))
    schema_cache = {}
    ddl_cache = DDLSchemaCache(warm_ex, sample_values=3)
    print("warming schemas (one distinct-value scan per database)...", flush=True)
    usable = []
    for i, db in enumerate(db_ids, 1):
        try:
            schema_cache[db] = introspect(warm_ex, db)
            ddl_cache.warm(schema_cache[db])
            usable.append(db)
        except Exception as exc:  # a missing/corrupt train db must not stop the build
            print(f"  skip {db}: {type(exc).__name__}: {exc}")
        if i % 10 == 0:
            print(f"  {i}/{len(db_ids)}", flush=True)

    too_big = []
    for db in list(usable):
        if estimate_tokens(ddl_cache.render(schema_cache[db], None)) > DEFAULT_TOKEN_BUDGET:
            too_big.append(db)
            usable.remove(db)
    if too_big:
        print(f"skipping {len(too_big)} database(s) larger than the context: {', '.join(too_big)}")

    questions = [q for q in questions if q["db_id"] in set(usable) and q["qid"] not in done]
    print(f"warm. {len(questions)} questions to process\n", flush=True)

    client = VLLMPool(
        [u.strip() for u in args.writer_urls.split(",") if u.strip()],
        model=args.writer_model,
    )
    local = threading.local()
    lock = threading.Lock()
    stats = {"seen": 0, "kept": 0, "unanimous": 0, "dead": 0}
    started = time.time()

    def ex_for_thread() -> SQLiteExecutor:
        if not hasattr(local, "ex"):
            local.ex = SQLiteExecutor(str(TRAIN_DBS))
        return local.ex

    def process(q: dict) -> dict | None:
        ex = ex_for_thread()
        schema = schema_cache[q["db_id"]]
        final_schema, _ = fit_schema_to_budget(
            schema=schema, question=q["question"], evidence=q.get("evidence"),
            render=lambda fs: ddl_cache.render(schema, fs),
            embedding_index=None, token_budget=DEFAULT_TOKEN_BUDGET,
        )
        schema_text = ddl_cache.render(schema, final_schema)
        scope = _effective_schema(schema, final_schema)

        resp = client.chat(
            ddl_sql_prompt(q["question"], q.get("evidence"), schema_text),
            temperature=args.temperature, max_tokens=1024, n=args.n_generate,
        )
        sqls = []
        for text in resp.texts:
            sql = parse_think_answer(text)
            if not sql:
                continue
            sql, _ = repair_sql(sql, schema, scope)
            sqls.append(sql)

        groups, _ = group_by_result(sqls, ex, q["db_id"])
        if len(groups) < 2:
            return {"__skip__": "unanimous" if groups else "dead", "qid": q["qid"]}

        top = groups[:2]
        messages = merge_revision_prompt(q["question"], q.get("evidence"), schema_text, top)
        return {
            "qid": q["qid"],
            "db_id": q["db_id"],
            "question": q["question"],
            "evidence": q.get("evidence"),
            "gold_sql": q["SQL"],
            "prompt": messages,
            "candidates": [{"sql": g.sql, "votes": g.votes} for g in top],
            "n_groups": len(groups),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, q): q for q in questions}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as exc:
                with lock:
                    stats["seen"] += 1
                    print(f"  error: {type(exc).__name__}: {exc}", flush=True)
                continue
            with lock:
                stats["seen"] += 1
                if rec is None:
                    pass
                elif "__skip__" in rec:
                    stats[rec["__skip__"]] += 1
                else:
                    with out_path.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                    stats["kept"] += 1
                if stats["seen"] % 50 == 0:
                    rate = stats["seen"] / max(1e-9, (time.time() - started) / 60)
                    left = (len(questions) - stats["seen"]) / max(1e-9, rate)
                    print(
                        f"[{stats['seen']:5d}/{len(questions)}] kept={stats['kept']} "
                        f"unanimous={stats['unanimous']} dead={stats['dead']}  "
                        f"{rate:.1f} q/min  ETA {left/60:.1f}h",
                        flush=True,
                    )

    total = max(1, stats["seen"])
    print(f"\n=== corpus ===\n  processed {stats['seen']}")
    print(f"  kept (disagreed)  {stats['kept']:5d}  ({stats['kept']/total:.0%})")
    print(f"  unanimous         {stats['unanimous']:5d}  ({stats['unanimous']/total:.0%})")
    print(f"  nothing executed  {stats['dead']:5d}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
