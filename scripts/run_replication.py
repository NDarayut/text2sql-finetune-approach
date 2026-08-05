"""Replicates CSC-SQL's published baseline configuration, deliberately using
none of our pipeline, to find out whether our 40.9% is a harness problem or a
slice problem.

CSC-SQL (arXiv:2505.13271) reports 58.34% (SC@4) to 64.45% (SC@64) on BIRD dev
for an *untrained* Qwen2.5-Coder-7B-Instruct -- the same weights our writer
serves. We score 40.9% on our stratified 88 with a five-stage schema linker, an
SFT adapter and a deterministic repair layer on top. That gap is the whole
reason this script exists.

What it runs, and what it deliberately omits:

    schema      full database as CREATE TABLE DDL with types, PK/FK, column
                descriptions and representative values (src.writer.ddl_prompt)
    generation  <think> reasoning, then <answer> SQL -- no JSON mode
    weights     writer-base, i.e. WITHOUT our SFT adapter, because the paper's
                baseline is the raw instruct model and our adapter was trained
                on our prompt format
    omitted     orchestrator/H-V loop, EXPLORE, guidance tips, REFINE, CONFIRM,
                deterministic repair

Nothing of ours is layered in, so the result is attributable. This is a
control, not a proposed pipeline.

Reading the result on the stratified 88:

  ~60%  our harness is net-negative by ~20 points, and the project should be
        rebuilt from this baseline rather than patched
  ~41%  our slice is simply harder than BIRD dev average, the gap is largely
        illusory, and our stack is roughly par
  <41%  the paper's format does not transfer to our slice/quantization, and
        the gap needs a different explanation

Both backbones must be serving first (only the writer is used):
    scripts/serve_writer.sh         # GPU 1, port 8000

Example:
    uv run python scripts/run_replication.py --per-db 8 --n 8 --temperature 0.8
    uv run python scripts/run_replication.py --per-db 8 --n 1 --model writer
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.harness.scoring import score  # noqa: E402
from eval.runner import RESULTS_ROOT  # noqa: E402
from scripts.measure_diversity import evaluate_candidates, vote  # noqa: E402
from scripts.run_stratified import SQLITE_ROOT, stratified_sample  # noqa: E402
from src.execution.schema_introspection import DatabaseSchema, introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import VLLMClient, parse_json_response  # noqa: E402
from src.writer import prompts  # noqa: E402
from src.writer.ddl_prompt import (  # noqa: E402
    collect_distinct_values,
    ddl_sql_prompt,
    format_schema_ddl,
    parse_think_answer,
)
from src.writer.loop import _extract_sql, _value_docs  # noqa: E402


def json_sql_prompt(question: str, evidence: str | None, schema_text: str) -> list[dict]:
    """Our output format -- one JSON object, no reasoning -- over an
    already-rendered schema string, so schema rendering and output format vary
    independently across the 2x2 instead of being welded together."""
    evidence_line = f"\nHint/evidence: {evidence}" if evidence else ""
    user = f"""Question: {question}{evidence_line}

Schema (only use these tables/columns):
{schema_text}

Write a single SQLite SELECT query that answers the question.

Respond as JSON: {{"sql": "SELECT ..."}}"""
    return [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_json_sql(text: str) -> str:
    try:
        return _extract_sql(parse_json_response(text))
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-db", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=8, help="parallel samples; 1 = greedy only")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--model", default="writer-base",
                        help="writer-base = no SFT adapter (the paper's setting); writer = with adapter")
    parser.add_argument("--max-tokens", type=int, default=2048, help="reasoning needs room, unlike JSON mode")
    parser.add_argument("--sample-values", type=int, default=3)
    # The 2x2 that attributes the gap. Our 40.9% differs from the paper in four
    # ways at once (schema format, output format, pipeline, adapter); running
    # only the all-four-changed arm cannot say which one mattered. Every arm
    # here holds pipeline=none and model=base, so the two flags below are the
    # only things that vary.
    parser.add_argument("--schema-format", choices=["ddl", "bullet"], default="ddl",
                        help="ddl = CREATE TABLE with types/PK/FK/values; bullet = our prompts.format_schema")
    parser.add_argument("--output-format", choices=["think", "json"], default="think",
                        help="think = <think>/<answer> reasoning; json = our response_format={'sql':...}")
    parser.add_argument("--run-name", default="replication")
    parser.add_argument("--writer-url", default="http://localhost:8000")
    args = parser.parse_args()

    sample = stratified_sample(args.per_db, args.seed)
    db_ids = sorted({q.db_id for q in sample})
    print(f"{len(sample)} questions across {len(db_ids)} databases")
    print(f"model={args.model} n={args.n} temperature={args.temperature}")
    print(f"config: schema={args.schema_format} output={args.output_format}, "
          "full schema, no orchestrator/explore/repair\n")

    executor = SQLiteExecutor(SQLITE_ROOT)
    schemas: dict[str, DatabaseSchema] = {}
    rendered: dict[str, str] = {}
    for db_id in db_ids:
        schemas[db_id] = introspect(executor, db_id)
        distinct = collect_distinct_values(executor, schemas[db_id], max_values=args.sample_values)
        if args.schema_format == "ddl":
            rendered[db_id] = format_schema_ddl(schemas[db_id], None, distinct)
        else:
            # our format, over the same full schema, so schema *scope* is held
            # constant and only the rendering differs
            full = {t.name: [c.name for c in t.columns] for t in schemas[db_id].tables}
            rendered[db_id] = prompts.format_schema(full, _value_docs(schemas[db_id]))
    print(f"schema rendered for {len(rendered)} databases\n")

    client = VLLMClient(base_url=args.writer_url, model=args.model)

    run_dir = RESULTS_ROOT / (
        f"{args.run_name}_{args.model}_{args.schema_format}_{args.output_format}"
        f"_n{args.n}_t{args.temperature}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    records_path = run_dir / "predictions.jsonl"
    records_path.write_text("")

    use_json = args.output_format == "json"
    build_prompt = json_sql_prompt if use_json else ddl_sql_prompt
    parse_sql = parse_json_sql if use_json else parse_think_answer

    records = []
    started = time.time()
    for i, question in enumerate(sample, 1):
        gold_result = executor.execute(question.gold_sql, db_id=question.db_id)
        messages = build_prompt(question.question, question.evidence, rendered[question.db_id])

        greedy_text = client.chat(
            messages, temperature=0.0, max_tokens=args.max_tokens, json_mode=use_json
        ).text
        greedy_sql = parse_sql(greedy_text)
        greedy_result = executor.execute(greedy_sql, db_id=question.db_id) if greedy_sql else None
        greedy_correct = bool(
            greedy_result and greedy_result.success and score("bird", greedy_result, gold_result)
        )

        record = {
            "qid": question.qid,
            "db_id": question.db_id,
            "difficulty": question.difficulty,
            "greedy_sql": greedy_sql,
            "greedy_parsed": bool(greedy_sql),
            "greedy_executed": bool(greedy_result and greedy_result.success),
            "greedy_correct": greedy_correct,
        }

        if args.n > 1:
            response = client.chat(
                messages, temperature=args.temperature, max_tokens=args.max_tokens,
                json_mode=use_json, n=args.n,
            )
            sqls = [s for s in (parse_sql(t) for t in response.texts) if s]
            candidates = evaluate_candidates(sqls, executor, question, gold_result)
            groups = vote(candidates)
            record.update({
                "n_parsed": len(sqls),
                "n_executed": sum(c["executed"] for c in candidates),
                "n_groups": len(groups),
                "sc_correct": bool(groups and groups[0][2]["correct"]),
                "major_top2_correct": any(g[2]["correct"] for g in groups[:2]),
                "pass_correct": any(c["correct"] for c in candidates),
            })

        records.append(record)
        with records_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        (run_dir / "status.json").write_text(
            json.dumps({"status": "running", "n_done": i, "n_total": len(sample)}, indent=2)
        )
        flags = f"greedy={'Y' if greedy_correct else '.'}"
        if args.n > 1:
            flags += f" sc={'Y' if record['sc_correct'] else '.'} pass={'Y' if record['pass_correct'] else '.'}"
        print(f"[{i:3d}/{len(sample)}] {question.db_id:24s} {flags}", flush=True)

    total = len(records)
    summary = {
        "n_questions": total,
        "model": args.model,
        "n_samples": args.n,
        "temperature": args.temperature,
        "config": f"schema={args.schema_format}, output={args.output_format}, full schema, no pipeline",
        "parse_rate": sum(r["greedy_parsed"] for r in records) / total,
        "execute_rate": sum(r["greedy_executed"] for r in records) / total,
        "greedy_accuracy": sum(r["greedy_correct"] for r in records) / total,
        "elapsed_seconds": time.time() - started,
    }
    if args.n > 1:
        summary.update({
            "sc_accuracy": sum(r["sc_correct"] for r in records) / total,
            "major_top2_accuracy": sum(r["major_top2_correct"] for r in records) / total,
            "pass_accuracy": sum(r["pass_correct"] for r in records) / total,
        })
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "status.json").write_text(
        json.dumps({"status": "complete", "n_done": total, "n_total": total}, indent=2)
    )

    print(f"\n=== {run_dir.name} ===")
    print(f"parsed an SQL:   {summary['parse_rate']:.1%}")
    print(f"executed:        {summary['execute_rate']:.1%}")
    print(f"greedy EX:       {summary['greedy_accuracy']:.1%}")
    if args.n > 1:
        print(f"SC@{args.n} EX:        {summary['sc_accuracy']:.1%}   (paper: 62.18% on full BIRD dev)")
        print(f"major_top2@{args.n}:   {summary['major_top2_accuracy']:.1%}")
        print(f"pass@{args.n}:         {summary['pass_accuracy']:.1%}")
    print(f"\nour pipeline on this same slice: 40.9%")


if __name__ == "__main__":
    main()
