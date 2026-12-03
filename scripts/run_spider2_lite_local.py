"""Benchmarks the system over Spider2-Lite's **local-SQLite subset** (135
questions, 30 databases) -- the one Spider2 split usable with zero external
accounts. See docs/handoff.md (2026-08-11 entry) for how this was scoped.

Structurally a copy of scripts/run_spider1_dev.py/run_bird_dev.py, not a
shared runner, for the same reason those two are separate: a benchmark-
specific quirk here should never silently change BIRD/Spider1 behavior.

Two things genuinely differ from those two runners:

1. Gold SQL is shipped for only ~24/135 questions, so BIRD/Spider1's approach
   (execute gold_sql, compare result sets) is blind on the other ~111 --
   *not* "ungraded," which the first version of this script got wrong (it
   silently scored those as incorrect by construction, which reads on a
   dashboard as "the model got everything wrong" rather than "we didn't
   check"). Spider2-Lite's actual gold is evaluation_suite/gold/exec_result/
   -- a pre-computed result CSV per instance, shipped for all 135 -- plus a
   condition_cols/ignore_order tolerance per instance in
   evaluation_suite/gold/spider2lite_eval.jsonl. This script loads both and
   scores every question against them using eval/vendor/spider2_lite/
   compare.py (compare_pandas_table / compare_multi_pandas_table, extracted
   from the official evaluate.py -- see that file's docstring for why it's a
   separate copy rather than importing evaluate.py directly into a live run).
   This is the same comparison scripts/eval_spider2_lite_local.py's subprocess
   call to the real evaluate.py performs, so the in-loop number here should
   already agree with the official one -- run the official grader anyway
   afterward as the authoritative cross-check, since it also re-executes the
   predicted SQL itself rather than trusting this process's own execution.
2. SQLite files sit flat under resource/databases/<db>.sqlite, not one
   subfolder per db_id like BIRD/Spider1 -- hence the custom db_path_template.

Serve the writer and (optionally) reviser first:
    scripts/serve_writer.sh
    scripts/serve_reviser_sft.sh

Example:
    uv run python scripts/run_spider2_lite_local.py --writer-model writer-base \
        --reviser-model reviser --reviser-urls http://localhost:8001 \
        --run-name spider2_lite_local --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "vendor" / "spider2_lite"))

from compare import compare_multi_pandas_table, compare_pandas_table  # noqa: E402
from eval.harness.loaders import load_spider2_lite_local  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from src.execution.base import ExecutionResult  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMPool  # noqa: E402
from src.pipeline import make_predict_fn  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer.ddl_writer import DEFAULT_MAX_TOKENS, DDLSchemaCache  # noqa: E402
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, estimate_tokens  # noqa: E402

BENCHMARK = "spider2-lite-local"
DATA_DIR = "data/spider2/spider2-lite"
SQLITE_ROOT = "data/spider2/spider2-lite/resource/databases"
DB_PATH_TEMPLATE = "{db_id}.sqlite"  # flat, unlike BIRD/Spider1's {db_id}/{db_id}.sqlite
INDEX_DIR = "data/indexes/spider2_lite_local"
COLLECTION = "spider2_lite_local"
WARM_CACHE = Path("data/cache")
CACHE_FILE = WARM_CACHE / "distinct_values_spider2_lite_local_s3.pkl"
GOLD_EVAL_CONFIG = Path(DATA_DIR) / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
GOLD_EXEC_RESULT_DIR = Path(DATA_DIR) / "evaluation_suite" / "gold" / "exec_result"


def load_eval_config() -> dict[str, dict]:
    """{instance_id: {condition_cols, ignore_order}}, per-question grading
    tolerance shipped alongside gold_result -- covers all 547 Spider2-Lite
    instances, so every one of the 135 local questions has an entry."""
    out = {}
    for line in GOLD_EVAL_CONFIG.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        out[item["instance_id"]] = item
    return out


def resolve_gold_paths(qid: str) -> tuple[list[Path], bool]:
    """Mirrors evaluate.py's resolve_gold_paths exactly (see
    eval/vendor/spider2_lite/compare.py's docstring for why that file isn't
    imported directly): a single `<qid>.csv`, or -- when a question accepts
    more than one valid result shape -- `<qid>_a.csv`, `<qid>_b.csv`, ..."""
    base_path = GOLD_EXEC_RESULT_DIR / f"{qid}.csv"
    if base_path.exists():
        return [base_path], True
    pattern = re.compile(rf"^{re.escape(qid)}(_[a-z])?\.csv$")
    csv_files = sorted(f for f in os.listdir(GOLD_EXEC_RESULT_DIR) if pattern.match(f))
    return [GOLD_EXEC_RESULT_DIR / f for f in csv_files], False


_gold_csv_cache: dict[Path, pd.DataFrame] = {}


def load_gold_csv(path: Path) -> pd.DataFrame:
    if path not in _gold_csv_cache:
        _gold_csv_cache[path] = pd.read_csv(path)
    return _gold_csv_cache[path]


def score_against_gold(pred: ExecutionResult, qid: str, eval_config: dict) -> bool:
    """The actual Spider2-Lite grading rule (see module docstring): does the
    predicted result set contain the gold result, per that question's own
    condition_cols/ignore_order tolerance -- not gold_sql text comparison,
    which only ~24/135 of these questions could even attempt."""
    if not pred.success or not pred.rows:
        return False
    try:
        pred_df = pd.DataFrame(pred.rows, columns=pred.columns or None)
        gold_paths, is_single = resolve_gold_paths(qid)
        if not gold_paths:
            return False
        standard = eval_config.get(qid, {})
        condition_cols = standard.get("condition_cols")
        ignore_order = standard.get("ignore_order", False)
        if is_single:
            return bool(compare_pandas_table(pred_df, load_gold_csv(gold_paths[0]), condition_cols, ignore_order))
        gold_dfs = [load_gold_csv(p) for p in gold_paths]
        return bool(compare_multi_pandas_table(pred_df, gold_dfs, condition_cols, ignore_order))
    except Exception:
        # A malformed/empty result (wrong column count, unhashable cell type,
        # ...) is a wrong answer, not a crash that should take down the run.
        return False


def load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        done[record["qid"]] = record
    return done


def summarize(records: list[dict], elapsed: float) -> dict:
    total = len(records)
    by_db: dict[str, list] = defaultdict(list)
    for r in records:
        by_db[r["db_id"]].append(r)
    with_result = [r for r in records if r["has_gold_result"]]

    return {
        "benchmark": BENCHMARK,
        "split": "local",
        "n_questions": total,
        "n_with_gold_sql": sum(1 for r in records if r["gold_sql"]),  # text only, informational
        "n_with_gold_result": len(with_result),  # should be ~all 135; what scoring actually runs against
        "n_correct": sum(r["ex_correct"] for r in with_result),
        # Named to match every other runner's summary.json (dashboard/app.py's
        # SUMMARY_KEYS gate requires "execution_accuracy" verbatim). Scored
        # against gold *results* (score_against_gold), not gold_sql text, so
        # this covers ~all 135 questions, not just the ~24 with gold_sql --
        # see the module docstring. scripts/eval_spider2_lite_local.py's
        # official-grader cross-check should land close to this number, and
        # is still the one that counts for reporting.
        "execution_accuracy": sum(r["ex_correct"] for r in with_result) / max(1, len(with_result)),
        "oracle_execution_accuracy": sum(r["oracle_correct"] for r in with_result) / max(1, len(with_result)),
        "execute_rate": sum(r["executed"] for r in records) / max(1, total),
        "avg_llm_calls": sum(r["num_llm_calls"] for r in records) / max(1, total),
        "avg_latency_seconds": sum(r["latency_seconds"] for r in records) / max(1, total),
        "by_database": {
            k: {
                "n": len(v),
                "execute_rate": sum(r["executed"] for r in v) / len(v),
                "execution_accuracy": (
                    sum(r["ex_correct"] for r in v if r["has_gold_result"])
                    / max(1, sum(1 for r in v if r["has_gold_result"]))
                ),
            }
            for k, v in sorted(by_db.items())
        },
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="first N questions; 0 = all 135")
    parser.add_argument("--run-name", default="spider2_lite_local")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--writer-model", default="arctic",
                        help="served name of the writer (scripts/serve_arctic.sh)")
    parser.add_argument("--writer-urls", default="http://localhost:8000")
    parser.add_argument("--reviser-model", default="reviser",
                        help="model name for the merge-revision call: 'reviser' "
                             "(scripts/serve_reviser_sft.sh). 'none' = the writer "
                             "serves both roles.")
    parser.add_argument("--reviser-urls", default="http://localhost:8001",
                        help="comma-separated vLLM replicas for --reviser-model")
    parser.add_argument("--adaptive-k", type=int, default=0,
                        help="adaptive sampling: draw K writer samples first and stop if they "
                             "all return the same rows; 0 = off (draw all 8 at once)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="writer generation budget; the default stops Arctic's rare runaway "
                             "repetition loops without truncating real answers. "
                             "The reviser's budget is unaffected.")
    parser.add_argument("--harness", choices=["ours", "aicser"], default="ours",
                        help="'aicser' swaps our pipeline for Aicser CE's unmodified "
                             "text-to-SQL service (scripts/experiments/aicser_harness.py); "
                             "data, model, scoring and outputs stay identical")
    parser.add_argument("--linker", choices=["column", "table"], default="column",
                        help="narrowing strategy when a schema exceeds --token-budget")
    parser.add_argument("--value-hints", action="store_true",
                        help="add question-matched database values to the writer prompt")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.reviser_model in ("none", ""):
        args.reviser_model = None

    questions = load_spider2_lite_local(DATA_DIR)
    if args.limit:
        questions = questions[: args.limit]
    db_ids = sorted({q.db_id for q in questions})
    print(f"{len(questions)} questions across {len(db_ids)} databases")
    print(f"model={args.writer_model}\n")

    eval_config = load_eval_config()
    n_with_result = sum(1 for q in questions if resolve_gold_paths(q.qid)[0])
    print(f"gold exec_result available for {n_with_result}/{len(questions)} questions "
          f"(gold_sql text for {sum(1 for q in questions if q.gold_sql)}/{len(questions)})\n")

    run_dir = RESULTS_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_sql_dir = run_dir / "pred_sql"
    pred_sql_dir.mkdir(exist_ok=True)
    records_path = run_dir / "predictions.jsonl"
    if args.no_resume and records_path.exists():
        records_path.unlink()

    done = load_done(records_path)
    if done:
        print(f"resuming: {len(done)} questions already answered\n")

    executor = SQLiteExecutor(SQLITE_ROOT, db_path_template=DB_PATH_TEMPLATE)
    index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
    schema_cache = {}
    oversized = []
    for db_id in db_ids:
        schema_cache[db_id] = introspect(executor, db_id)
        index.index_schema(schema_cache[db_id])
    print(f"indexed {len(db_ids)} databases")

    WARM_CACHE.mkdir(parents=True, exist_ok=True)
    ddl_cache = DDLSchemaCache(executor, sample_values=3)
    if CACHE_FILE.exists():
        try:
            ddl_cache._values.update(pickle.loads(CACHE_FILE.read_bytes()))
        except Exception:
            pass
    missing = [d for d in db_ids if d not in ddl_cache._values]
    if missing:
        print(f"warming distinct-value scans for {len(missing)} database(s)...", flush=True)
        for d in missing:
            t0 = time.time()
            ddl_cache.warm(schema_cache[d])
            print(f"  {d:28s} {time.time()-t0:5.1f}s", flush=True)
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(ddl_cache._values))
        tmp.replace(CACHE_FILE)
    print(f"schema caches warm ({len(ddl_cache._values)} databases)\n", flush=True)

    # Unlike BIRD/Spider1, some of these schemas are known-large -- flag rather
    # than silently narrow, since fit_schema_to_budget's narrowing path has
    # never been exercised against a real oversized schema before this run.
    for db_id in db_ids:
        n_tok = estimate_tokens(ddl_cache.render(schema_cache[db_id], None))
        if n_tok > args.token_budget:
            oversized.append((db_id, n_tok))
    if oversized:
        print("databases whose full DDL exceeds the token budget (narrowing path will engage):")
        for db_id, n_tok in oversized:
            print(f"  {db_id:28s} {n_tok:6d} tok")
        print()

    urls = [u.strip() for u in args.writer_urls.split(",") if u.strip()]
    client = VLLMPool(urls, model=args.writer_model)
    print(f"replicas: {', '.join(urls)}   workers: {args.workers}\n", flush=True)

    reviser_client = None
    if args.reviser_model:
        if not args.reviser_urls:
            parser.error("--reviser-model requires --reviser-urls")
        reviser_urls = [u.strip() for u in args.reviser_urls.split(",") if u.strip()]
        reviser_client = VLLMPool(reviser_urls, model=args.reviser_model)
        print(f"reviser: {args.reviser_model} @ {', '.join(reviser_urls)}\n", flush=True)

    value_indexes = None
    if args.value_hints or args.linker == "table":
        from src.schema_index.value_index import ValueIndex
        value_indexes = {d: ValueIndex.build(executor.db_root / executor.db_path_template.format(db_id=d))
                         for d in db_ids}
    predict_fn = make_predict_fn(
        writer_client=client,
        reviser_client=reviser_client,
        embedding_index=index,
        token_budget=args.token_budget,
        max_tokens=args.max_tokens,
        n_first=args.adaptive_k,
        schema_cache=schema_cache,
        linker=args.linker,
        value_indexes=value_indexes,
        value_hints=args.value_hints,
        ddl_cache=ddl_cache,
    )
    if args.harness == "aicser":
        # Same served model, same questions, same scorer -- only the harness changes.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
        from aicser_harness import HARNESS_ID, make_aicser_predict_fn
        if args.reviser_model:
            parser.error("--harness aicser is single-model; drop --reviser-model")
        predict_fn = make_aicser_predict_fn(schema_cache, urls, served_model=args.writer_model)
        print(f"harness: {HARNESS_ID}\n", flush=True)

    status_path = run_dir / "status.json"
    lock = threading.Lock()
    started = time.time()
    counter = {"new": 0}

    def write_progress(final: bool = False) -> dict:
        records = [done[q.qid] for q in questions if q.qid in done]
        summary = summarize(records, time.time() - started)
        summary["writer_model"] = args.writer_model
        summary["workers"] = args.workers
        summary["replicas"] = urls
        summary["reviser_model"] = args.reviser_model
        summary["harness"] = args.harness
        summary["max_tokens"] = args.max_tokens
        summary["adaptive_k"] = args.adaptive_k
        summary["linker"] = args.linker
        summary["value_hints"] = args.value_hints
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        elapsed = time.time() - started
        rate = counter["new"] / max(1e-9, elapsed / 60)
        remaining = (len(questions) - len(done)) / max(1e-9, rate)
        status_path.write_text(json.dumps({
            "status": "complete" if final else "running",
            "n_done": len(done), "n_total": len(questions),
            "execute_rate": summary["execute_rate"],
            "questions_per_minute": round(rate, 2),
            "eta_minutes": None if final else round(remaining, 1),
        }, indent=2))
        return summary

    with lock:
        write_progress()

    todo = [q for q in questions if q.qid not in done]
    print(f"{len(todo)} questions to do\n", flush=True)

    local = threading.local()

    def worker_executor() -> SQLiteExecutor:
        if not hasattr(local, "ex"):
            local.ex = SQLiteExecutor(SQLITE_ROOT, db_path_template=DB_PATH_TEMPLATE)
        return local.ex

    def process(q) -> dict:
        ex = worker_executor()
        t0 = time.time()
        try:
            predicted_sql, n_calls, n_rounds, trace, *extra = predict_fn(q, ex)
            error = None
        except Exception as exc:
            predicted_sql, n_calls, n_rounds, trace, extra = "", 0, 0, [f"error:{exc}"], []
            error = str(exc)
        latency = time.time() - t0

        candidates = extra[0] if extra else []
        pre_revision_sql = extra[1] if len(extra) > 1 else None

        # Official grading input, regardless of whether gold_sql exists.
        (pred_sql_dir / f"{q.qid}.sql").write_text(predicted_sql or "")

        pred_result = ex.execute(predicted_sql, db_id=q.db_id) if predicted_sql else None

        # Real grading: against gold *results* (score_against_gold, all 135),
        # not gold_sql text (only ~24/135) -- see module docstring.
        has_gold_result = bool(resolve_gold_paths(q.qid)[0])
        ex_correct = bool(pred_result and score_against_gold(pred_result, q.qid, eval_config))
        oracle_correct, oracle_rank = ex_correct, (1 if ex_correct else None)
        if has_gold_result and not ex_correct:
            for rank, sql in enumerate(candidates, 1):
                r = ex.execute(sql, db_id=q.db_id)
                if r.success and score_against_gold(r, q.qid, eval_config):
                    oracle_correct, oracle_rank = True, rank
                    break

        return {
            "qid": q.qid, "db_id": q.db_id, "difficulty": q.difficulty,
            "question": q.question, "gold_sql": q.gold_sql,
            "has_gold_result": has_gold_result,
            "predicted_sql": predicted_sql,
            "ex_correct": ex_correct,
            "executed": bool(pred_result and pred_result.success),
            "execution_error": error,
            "oracle_correct": oracle_correct, "oracle_rank": oracle_rank,
            "num_llm_calls": n_calls, "num_exploration_rounds": n_rounds,
            "latency_seconds": latency, "stage_trace": trace,
            "candidate_sqls": candidates,
            "pre_revision_sql": pre_revision_sql,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, q): q for q in todo}
        for fut in as_completed(futures):
            record = fut.result()
            with lock:
                with records_path.open("a") as fh:
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                done[record["qid"]] = record
                counter["new"] += 1
                if counter["new"] % 5 == 0 or len(done) == len(questions):
                    summary = write_progress()
                    elapsed = time.time() - started
                    rate = counter["new"] / max(1e-9, elapsed / 60)
                    remaining = (len(questions) - len(done)) / max(1e-9, rate)
                    print(f"[{len(done):4d}/{len(questions)}] "
                          f"execute_rate={summary['execute_rate']:.1%}  "
                          f"{rate:.1f} q/min  ETA {remaining/60:.1f}min", flush=True)

    with lock:
        summary = write_progress(final=True)

    print(f"\n=== {run_dir.name} ===")
    print(f"Executes:          {summary['execute_rate']:.1%}")
    print(f"Avg LLM calls:     {summary['avg_llm_calls']:.2f}")
    print(f"Avg latency:       {summary['avg_latency_seconds']:.1f}s")
    print(f"(scored against gold results, {summary['n_with_gold_result']}/{summary['n_questions']}; "
          f"gold_sql text available for only {summary['n_with_gold_sql']}/{summary['n_questions']})")
    print(f"  EX:              {summary['execution_accuracy']:.2%}")
    print(f"  Oracle EX:       {summary['oracle_execution_accuracy']:.2%}")
    print(f"\nOfficial cross-check: scripts/eval_spider2_lite_local.py --run-name {args.run_name}")

    records = [done[q.qid] for q in questions if q.qid in done]
    trace_counts = Counter(t.split(":")[0] for r in records for t in (r.get("stage_trace") or []))
    print("\nTrace tags:")
    for tag, n in trace_counts.most_common(12):
        print(f"  {n:5d}  {tag}")


if __name__ == "__main__":
    main()
