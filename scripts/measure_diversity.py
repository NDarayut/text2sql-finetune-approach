"""Measures whether parallel sampling has any headroom for this writer, by
drawing n candidates per question at a fixed temperature and reporting the four
metrics CSC-SQL (Sheng & Xu, 2025) reports:

    greedy       -- our production decode (temperature 0), for reference
    SC@n         -- self-consistency: the SQL whose executed result the most
                    samples agree on
    major_top2@n -- correct if *either* of the two largest vote groups is
                    correct; CSC's ceiling, since merge-revision only ever
                    picks between those two
    pass@n       -- correct if *any* sample is correct; the ceiling for all
                    selection methods

Why this run exists. Phase 4 concluded "errors are systematic, not stochastic"
from a self-consistency run at n=3, temperature 0.6 (23/42 unanimous, 7
correct). CSC-SQL's Figure 3 sweeps temperature 0.2 -> 1.0 on this exact
backbone (Qwen2.5-Coder-7B-Instruct) and finds sampling diversity is strongly
temperature-dependent -- pass@64 moves ~10 points from T=0.2 to T=0.8, and they
settle on 0.8. n=3 at T=0.6 is under-powered to reject the diversity
hypothesis, so this re-measures it where the paper says the signal lives.

The result gates two roadmap items at once:

  - pass@n ~= greedy  -> errors really are systematic. CSC has nothing to
    select between, and GRPO/RFT is also dead, because GRPO's advantage is
    computed *within* a sampled group: if every completion is wrong the
    advantage is zero and there is no gradient.
  - pass@n >> greedy  -> the writer can produce the right query and doesn't
    return it. CSC's merge-revision becomes the right tool, and RFT is viable.

Everything except the sampling matches the production pipeline exactly (same
schema linking, same EXPLORE, same generation prompt, same deterministic
repair layer), so the numbers are comparable to the 40.9% n=88 baseline rather
than to a differently-configured run.

Both backbones must be serving first:
    scripts/serve_orchestrator.sh   # GPU 0, port 8001
    scripts/serve_writer.sh         # GPU 1, port 8000

Example:
    uv run python scripts/measure_diversity.py --n 8 --temperature 0.8
    uv run python scripts/measure_diversity.py --n 8 --temperature 0.2 --run-name diversity_t02
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.harness.scoring import score  # noqa: E402
from eval.harness.types import Question  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from scripts.run_stratified import (  # noqa: E402
    COLLECTION,
    INDEX_DIR,
    SQLITE_ROOT,
    stratified_sample,
)
from src.execution.base import SQLExecutor  # noqa: E402
from src.execution.schema_introspection import DatabaseSchema, introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import LLMClient, VLLMClient, call_json, parse_json_response  # noqa: E402
from src.orchestrator.schema_linking import retrieval_only_schema, run_schema_linking  # noqa: E402
from src.repair.hallucination import autofix_hallucinations, fix_misquoted_identifiers  # noqa: E402
from src.schema_index.embedding_index import SchemaEmbeddingIndex  # noqa: E402
from src.writer import prompts  # noqa: E402
from src.writer.guidance import retrieve_guidance  # noqa: E402
from src.writer.loop import _extract_sql, _result_signature, _value_docs, explore  # noqa: E402


def link_schema(
    mode: str,
    orchestrator_client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: Question,
    index: SchemaEmbeddingIndex,
    retrieval_top_k: int,
) -> dict[str, list[str]]:
    """Same three modes as src.pipeline.make_predict_fn, inlined because this
    script needs the linked schema itself rather than a finished prediction."""
    if mode == "orchestrator":
        return run_schema_linking(
            client=orchestrator_client,
            executor=executor,
            schema=schema,
            question=question.question,
            evidence=question.evidence,
            embedding_index=index,
        ).final_schema
    if mode == "retrieval":
        return retrieval_only_schema(
            schema=schema,
            question=question.question,
            evidence=question.evidence,
            embedding_index=index,
            top_k=retrieval_top_k,
        )
    return {t.name: [c.name for c in t.columns] for t in schema.tables}


def repair(sql: str, schema: DatabaseSchema, final_schema: dict[str, list[str]]) -> str:
    """The production deterministic repair layer, so a candidate here is judged
    on the same footing as a candidate in a normal eval run."""
    sql, _ = fix_misquoted_identifiers(sql, schema)
    sql, _ = autofix_hallucinations(sql, schema, final_schema)
    return sql


def evaluate_candidates(
    sqls: list[str],
    executor: SQLExecutor,
    question: Question,
    gold_result,
) -> list[dict]:
    """Executes each sampled SQL once and records its result signature and
    whether it would score. Grouping is by *executed result* (not SQL text),
    which is both CSC's grouping rule and BIRD's equality rule -- so two
    syntactically different but semantically identical queries reinforce each
    other instead of splitting the vote."""
    seen: dict[str, dict] = {}
    out = []
    for sql in sqls:
        if sql in seen:
            out.append(seen[sql])
            continue
        result = executor.execute(sql, db_id=question.db_id)
        entry = {
            "sql": sql,
            "executed": result.success,
            "signature": _result_signature(result) if result.success else None,
            "correct": bool(result.success and score("bird", result, gold_result)),
        }
        seen[sql] = entry
        out.append(entry)
    return out


def vote(candidates: list[dict]) -> list[tuple[tuple, int, dict]]:
    """Vote groups, largest first. Non-executing candidates never form a group,
    so a query that errors can never win. Ties break toward the group whose
    first member was sampled earliest."""
    order: dict[tuple, int] = {}
    counts: Counter = Counter()
    rep: dict[tuple, dict] = {}
    for i, c in enumerate(candidates):
        if not c["executed"]:
            continue
        sig = c["signature"]
        counts[sig] += 1
        if sig not in rep:
            rep[sig] = c
            order[sig] = i
    return [(sig, n, rep[sig]) for sig, n in sorted(counts.items(), key=lambda kv: (-kv[1], order[kv[0]]))]


def measure_question(
    question: Question,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    final_schema: dict[str, list[str]],
    writer_client: LLMClient,
    n: int,
    temperature: float,
) -> dict:
    gold_result = executor.execute(question.gold_sql, db_id=question.db_id)

    guidance_tips = retrieve_guidance(question.question, question.evidence)
    value_docs = _value_docs(schema)
    exploration_summary, _ = explore(
        writer_client, executor, schema.db_id, question.question, question.evidence,
        final_schema, value_docs,
    )
    messages = prompts.sql_generation_prompt(
        question.question, question.evidence, final_schema, guidance_tips,
        exploration_summary, None, value_docs,
    )

    # Greedy reference decode: this is what the production pipeline returns on
    # round 1, and 8 of 9 correct answers on the stratified 44 came from round
    # 1 -- so greedy, not SC@n, is the number the sampling metrics must beat.
    greedy_parsed, _ = call_json(writer_client, messages, temperature=0.0)
    greedy_sql = repair(_extract_sql(greedy_parsed), schema, final_schema)
    greedy_result = executor.execute(greedy_sql, db_id=question.db_id) if greedy_sql else None
    greedy_correct = bool(
        greedy_result and greedy_result.success and score("bird", greedy_result, gold_result)
    )

    response = writer_client.chat(
        messages, temperature=temperature, max_tokens=1536, json_mode=True, n=n
    )
    sampled_sqls = []
    for text in response.texts:
        try:
            parsed = parse_json_response(text)
        except Exception:
            continue
        sql = _extract_sql(parsed)
        if sql:
            sampled_sqls.append(repair(sql, schema, final_schema))

    candidates = evaluate_candidates(sampled_sqls, executor, question, gold_result)
    groups = vote(candidates)

    return {
        "qid": question.qid,
        "db_id": question.db_id,
        "difficulty": question.difficulty,
        "n_parsed": len(sampled_sqls),
        "n_executed": sum(c["executed"] for c in candidates),
        "n_distinct_sql": len({c["sql"] for c in candidates}),
        "n_groups": len(groups),
        "group_sizes": [size for _, size, _ in groups],
        "unanimous": len(groups) == 1,
        "greedy_correct": greedy_correct,
        "sc_correct": bool(groups and groups[0][2]["correct"]),
        "major_top2_correct": any(g[2]["correct"] for g in groups[:2]),
        "pass_correct": any(c["correct"] for c in candidates),
        # The question CSC exists to answer: the top group is wrong, but the
        # runner-up is right. These are exactly the questions merge-revision
        # could convert, and nothing else in the pipeline can.
        "recoverable_by_merge": bool(
            groups and not groups[0][2]["correct"] and any(g[2]["correct"] for g in groups[1:2])
        ),
        "candidate_sqls": [c["sql"] for c in candidates],
        "greedy_sql": greedy_sql,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-db", type=int, default=8, help="88 questions total across 11 dev databases")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=8, help="parallel samples per question")
    parser.add_argument("--temperature", type=float, default=0.8, help="CSC-SQL's chosen setting")
    parser.add_argument("--schema-mode", choices=["orchestrator", "full", "retrieval"], default="orchestrator")
    parser.add_argument("--retrieval-top-k", type=int, default=25)
    parser.add_argument("--run-name", default="diversity")
    parser.add_argument("--writer-url", default="http://localhost:8000")
    parser.add_argument("--orchestrator-url", default="http://localhost:8001")
    args = parser.parse_args()

    sample = stratified_sample(args.per_db, args.seed)
    db_ids = sorted({q.db_id for q in sample})
    print(f"{len(sample)} questions across {len(db_ids)} databases")
    print(f"n={args.n} samples at temperature={args.temperature}, schema_mode={args.schema_mode}\n")

    executor = SQLiteExecutor(SQLITE_ROOT)
    index = SchemaEmbeddingIndex(persist_dir=INDEX_DIR, collection_name=COLLECTION)
    schemas: dict[str, DatabaseSchema] = {}
    for db_id in db_ids:
        schemas[db_id] = introspect(executor, db_id)
        index.index_schema(schemas[db_id])

    writer_client = VLLMClient(base_url=args.writer_url, model="writer")
    orchestrator_client = VLLMClient(base_url=args.orchestrator_url, model="orchestrator")

    run_dir = RESULTS_ROOT / f"{args.run_name}_bird_n{args.n}_t{args.temperature}"
    run_dir.mkdir(parents=True, exist_ok=True)
    records_path = run_dir / "diversity.jsonl"
    records_path.write_text("")

    records = []
    started = time.time()
    for i, question in enumerate(sample, 1):
        schema = schemas[question.db_id]
        final_schema = link_schema(
            args.schema_mode, orchestrator_client, executor, schema, question,
            index, args.retrieval_top_k,
        )
        record = measure_question(
            question, executor, schema, final_schema, writer_client, args.n, args.temperature
        )
        records.append(record)
        with records_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        (run_dir / "status.json").write_text(
            json.dumps({"status": "running", "n_done": i, "n_total": len(sample)}, indent=2)
        )
        print(
            f"[{i:3d}/{len(sample)}] {question.db_id:24s} groups={record['n_groups']} "
            f"greedy={'Y' if record['greedy_correct'] else '.'} "
            f"sc={'Y' if record['sc_correct'] else '.'} "
            f"top2={'Y' if record['major_top2_correct'] else '.'} "
            f"pass={'Y' if record['pass_correct'] else '.'}",
            flush=True,
        )

    total = len(records)
    summary = {
        "n_questions": total,
        "n_samples": args.n,
        "temperature": args.temperature,
        "schema_mode": args.schema_mode,
        "greedy_accuracy": sum(r["greedy_correct"] for r in records) / total,
        "sc_accuracy": sum(r["sc_correct"] for r in records) / total,
        "major_top2_accuracy": sum(r["major_top2_correct"] for r in records) / total,
        "pass_accuracy": sum(r["pass_correct"] for r in records) / total,
        "unanimous_rate": sum(r["unanimous"] for r in records) / total,
        "mean_groups": sum(r["n_groups"] for r in records) / total,
        "mean_distinct_sql": sum(r["n_distinct_sql"] for r in records) / total,
        "n_recoverable_by_merge": sum(r["recoverable_by_merge"] for r in records),
        "elapsed_seconds": time.time() - started,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "status.json").write_text(json.dumps({"status": "complete", "n_done": total, "n_total": total}, indent=2))

    print(f"\n=== {run_dir.name} ===")
    print(f"greedy (production):  {summary['greedy_accuracy']:.1%}")
    print(f"SC@{args.n}:               {summary['sc_accuracy']:.1%}")
    print(f"major_top2@{args.n}:       {summary['major_top2_accuracy']:.1%}   <- CSC's ceiling")
    print(f"pass@{args.n}:             {summary['pass_accuracy']:.1%}   <- ceiling for any selection")
    print(f"\nunanimous:            {summary['unanimous_rate']:.1%} of questions")
    print(f"mean vote groups:     {summary['mean_groups']:.2f}")
    print(f"mean distinct SQL:    {summary['mean_distinct_sql']:.2f}")
    print(f"recoverable by merge: {summary['n_recoverable_by_merge']}  (top-1 wrong, top-2 right)")

    headroom = summary["pass_accuracy"] - summary["greedy_accuracy"]
    print(f"\nheadroom (pass - greedy): {headroom:+.1%}")
    if headroom < 0.05:
        print("  -> errors are systematic. CSC has nothing to select between, and")
        print("     GRPO has no within-group reward variance to learn from.")
    else:
        print("  -> the writer generates the right query and fails to return it.")
        print("     CSC merge-revision and RFT are both viable from here.")

    by_difficulty: dict[str, list] = {}
    for r in records:
        by_difficulty.setdefault(r["difficulty"] or "unknown", []).append(r)
    print("\nBy difficulty:")
    for level in ("simple", "moderate", "challenging", "unknown"):
        rs = by_difficulty.get(level)
        if not rs:
            continue
        print(
            f"  {level:12s} n={len(rs):3d}  greedy={sum(r['greedy_correct'] for r in rs)/len(rs):5.1%}"
            f"  pass@{args.n}={sum(r['pass_correct'] for r in rs)/len(rs):5.1%}"
        )


if __name__ == "__main__":
    main()
