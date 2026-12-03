"""What do a writer's longest generations look like? GPU, no scoring.

Sends the pipeline's real writer prompt for a spread of BIRD dev questions,
n samples each, and records every sequence's finish reason, token count and
the tail of its text. Used to decide whether runaway generations (the ones
that hit max_tokens) are repetition loops that can be cut early at no cost.

    uv run python scripts/experiments/writer_length_probe.py --model arctic --n-questions 64 \
        --out results/writer_length_probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.harness.loaders import load_bird  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.writer.ddl_prompt import ddl_sql_prompt  # noqa: E402
from src.writer.ddl_writer import DDLSchemaCache  # noqa: E402

ROOT = "data/bird/dev_20240627/dev_databases"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="arctic")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n-questions", type=int, default=64)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/writer_length_probe.jsonl")
    args = ap.parse_args()

    qs = load_bird("data/bird")
    step = max(1, len(qs) // args.n_questions)
    picked = qs[::step][: args.n_questions]  # spread over all 11 databases
    ex = SQLiteExecutor(ROOT)
    cache = DDLSchemaCache(ex)
    schemas = {}
    prompts = []
    for q in picked:
        if q.db_id not in schemas:
            schemas[q.db_id] = introspect(ex, q.db_id)
        ddl = cache.render(schemas[q.db_id], None)
        prompts.append((q, ddl_sql_prompt(q.question, q.evidence, ddl)))

    def run(item):
        q, messages = item
        r = requests.post(f"{args.url}/v1/chat/completions", json={
            "model": args.model, "messages": messages, "n": args.n,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
        }, timeout=1800).json()
        out = []
        for ch in r["choices"]:
            text = ch["message"]["content"] or ""
            out.append({"qid": q.qid, "db_id": q.db_id, "finish": ch["finish_reason"],
                        "chars": len(text), "has_answer": "<answer>" in text,
                        "tail": text[-600:]})
        return out, r["usage"]

    rows, gen_tokens = [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        for out, usage in pool.map(run, prompts):
            rows.extend(out)
            gen_tokens += usage["completion_tokens"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    length = [r for r in rows if r["finish"] == "length"]
    print(f"{len(picked)} questions x {args.n} = {len(rows)} sequences, {gen_tokens} generated tokens")
    print(f"finish=length: {len(length)} ({len(length)/len(rows):.1%}) on "
          f"{len({r['qid'] for r in length})} questions; with <answer>: {sum(r['has_answer'] for r in length)}")


if __name__ == "__main__":
    main()
