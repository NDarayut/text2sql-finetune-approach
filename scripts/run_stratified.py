"""Runs the full pipeline over BIRD-dev's stratified sample and reports EX
alongside the loop's oracle accuracy.

The stratified sample (n per database, across all 11 dev databases) is the
project's standard evaluation slice: BIRD-dev's question list is grouped by
database, so a prefix sample -- what `run_benchmark(sample_size=...)` takes --
is a single-database sample, which is how the earlier 24% `california_schools`
figure ended up unrepresentative. This existed only as in-session code until
now; it's a script so a config change can be re-measured against exactly the
same questions.

Both backbones must be serving first:
    scripts/serve_orchestrator.sh   # GPU 0, port 8001
    scripts/serve_writer.sh         # GPU 1, port 8000

Example:
    uv run python scripts/run_stratified.py --run-name refine_fix
    uv run python scripts/run_stratified.py --exhausted-fallback last --run-name fallback_last
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

# running this file directly puts scripts/ on sys.path rather than the repo
# root, so `eval`/`src` wouldn't resolve without this
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.harness.loaders import load_bird  # noqa: E402
from eval.runner import RESULTS_ROOT, run_benchmark  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMClient  # noqa: E402
from src.pipeline import make_predict_fn  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET  # noqa: E402

DATA_DIR = "data/bird"
SQLITE_ROOT = "data/bird/dev_20240627/dev_databases"
INDEX_DIR = "data/indexes/bird_stratified"
COLLECTION = "bird_stratified"


def stratified_sample(per_db: int, seed: int):
    """n questions from every dev database, database order fixed and each
    database's draw seeded independently so changing per_db or adding a
    database doesn't reshuffle the others."""
    questions = load_bird(DATA_DIR, "dev")
    by_db: dict[str, list] = {}
    for q in questions:
        by_db.setdefault(q.db_id, []).append(q)

    sample = []
    for db_id in sorted(by_db):
        pool = by_db[db_id]
        rng = random.Random(f"{seed}:{db_id}")
        sample.extend(rng.sample(pool, min(per_db, len(pool))))
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-db", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default="stratified")
    parser.add_argument("--writer-mode", choices=["ddl", "ensemble", "csc", "legacy"], default="ddl",
                        help="ddl = 1-call DDL+reasoning writer (default since the format "
                             "ablation); ensemble = ddl plus a bullet/JSON candidate, voted; "
                             "csc = CSC-SQL inference (sample, group, merge-revise top 2, vote); "
                             "legacy = the APEX-SQL EXPLORE/REFINE/SQL/CONFIRM loop")
    parser.add_argument("--csc-n-generate", type=int, default=8, help="CSC stage-1 samples")
    parser.add_argument("--csc-n-revise", type=int, default=8, help="CSC merge-revision samples")
    parser.add_argument("--csc-top-k-groups", type=int, default=2,
                        help="vote groups fed to merge revision; the paper finds 2 best")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET,
                        help="narrow the schema only when its DDL exceeds this (ddl/ensemble)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="sampling temperature when --self-consistency-n > 1")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--self-consistency-n", type=int, default=1)
    parser.add_argument("--exhausted-fallback", choices=["first", "last"], default="first")
    parser.add_argument("--schema-mode", choices=["orchestrator", "full", "retrieval"],
                        default="orchestrator",
                        help="how the writer's schema is chosen (legacy only); "
                             "see src/pipeline.make_predict_fn")
    parser.add_argument("--retrieval-top-k", type=int, default=25)
    parser.add_argument("--confirm", action="store_true", help="re-enable the CONFIRM stage (off by default; measured to change no outcomes)")
    parser.add_argument("--writer-url", default="http://localhost:8000")
    parser.add_argument("--orchestrator-url", default="http://localhost:8001")
    args = parser.parse_args()

    sample = stratified_sample(args.per_db, args.seed)
    db_ids = sorted({q.db_id for q in sample})
    print(f"{len(sample)} questions across {len(db_ids)} databases: {db_ids}\n")

    executor = SQLiteExecutor(SQLITE_ROOT)
    index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
    for db_id in db_ids:
        index.index_schema(introspect(executor, db_id))

    predict_fn = make_predict_fn(
        orchestrator_client=VLLMClient(base_url=args.orchestrator_url, model="orchestrator"),
        writer_client=VLLMClient(base_url=args.writer_url, model="writer"),
        embedding_index=index,
        writer_mode=args.writer_mode,
        csc_n_generate=args.csc_n_generate,
        csc_n_revise=args.csc_n_revise,
        csc_top_k_groups=args.csc_top_k_groups,
        token_budget=args.token_budget,
        temperature=args.temperature,
        schema_mode=args.schema_mode,
        retrieval_top_k=args.retrieval_top_k,
        max_rounds=args.max_rounds,
        self_consistency_n=args.self_consistency_n,
        exhausted_fallback=args.exhausted_fallback,
        use_confirm=args.confirm,
    )

    run_id = run_benchmark(
        benchmark="bird",
        data_dir=DATA_DIR,
        executor=executor,
        predict_fn=predict_fn,
        questions=sample,
        run_name=args.run_name,
    )

    run_dir = RESULTS_ROOT / run_id
    summary = json.loads((run_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]

    print(f"\n=== {run_id} ===")
    print(f"EX:              {summary['execution_accuracy']:.1%} ({summary['n_correct']}/{summary['n_questions']})")
    print(f"Oracle EX:       {summary['oracle_execution_accuracy']:.1%}  (any generated candidate scored)")
    print(f"Lost to selection: {summary['n_lost_to_selection']}  <- right query generated, wrong one returned")
    print(f"Avg LLM calls:   {summary['avg_llm_calls']:.2f}")

    # the two diagnostics the refine-loop fix is supposed to move: whether a
    # retry still re-emits an already-rejected query, and whether the loop keeps
    # exhausting its rounds without ever converting
    trace_counts = Counter(
        tag.split(":", 1)[-1] if tag.startswith("round") else tag
        for r in records
        for tag in (r.get("stage_trace") or [])
    )
    print("\nTrace tags:")
    for tag, n in trace_counts.most_common():
        print(f"  {n:3d}  {tag}")

    exhausted = [r for r in records if "max_rounds_exhausted" in (r.get("stage_trace") or [])]
    print(f"\nExhausted all rounds: {len(exhausted)}/{len(records)}, of which correct: "
          f"{sum(r['ex_correct'] for r in exhausted)}")
    ranks = Counter(r["oracle_rank"] for r in records if r["oracle_rank"])
    print(f"First scoring candidate by position: {dict(sorted(ranks.items()))}")


if __name__ == "__main__":
    main()
