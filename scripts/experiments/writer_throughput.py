"""Writer serving throughput on real BIRD prompts: wall time and tokens/s.

Sends the exact stage-1 writer request (DDL prompt, n=8, T=0.8, max_tokens
1024) for N BIRD-dev questions spread across all databases, with W concurrent
clients, and reports wall time and generated tokens per second. Used to compare
vLLM serving flags (e.g. --enforce-eager vs CUDA graphs) on the same load.

    uv run python scripts/experiments/writer_throughput.py --n 96 --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.harness.loaders import load_bird  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.writer.ddl_prompt import ddl_sql_prompt  # noqa: E402
from src.writer.ddl_writer import DDLSchemaCache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="writer-base")
    ap.add_argument("--label", default="")
    ap.add_argument("--max-tokens", type=int, default=1536)
    args = ap.parse_args()

    qs = load_bird("data/bird")
    step = max(1, len(qs) // args.n)
    qs = qs[::step][: args.n]
    ex = SQLiteExecutor("data/bird/dev_20240627/dev_databases")
    cache = DDLSchemaCache(ex, 3)
    import pickle
    cache._values.update(pickle.loads(Path("data/cache/distinct_values_s3.pkl").read_bytes()))
    schemas = {d: introspect(ex, d) for d in {q.db_id for q in qs}}
    prompts = [ddl_sql_prompt(q.question, q.evidence, cache.render(schemas[q.db_id], None)) for q in qs]

    def send(msgs):
        t0 = time.time()
        r = requests.post(f"{args.url}/v1/chat/completions", json={
            "model": args.model, "messages": msgs, "n": 8, "temperature": 0.8,
            "max_tokens": args.max_tokens, "seed": 0}, timeout=900)
        r.raise_for_status()
        return r.json()["usage"]["completion_tokens"], time.time() - t0

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(send, prompts))
    wall = time.time() - t0
    toks = sum(t for t, _ in res)
    lat = sorted(l for _, l in res)
    out = {"label": args.label, "n": len(prompts), "workers": args.workers, "wall_s": round(wall, 1),
           "gen_tokens": toks, "tok_per_s": round(toks / wall, 1),
           "p50_latency_s": round(lat[len(lat) // 2], 1), "q_per_min": round(60 * len(prompts) / wall, 1)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
