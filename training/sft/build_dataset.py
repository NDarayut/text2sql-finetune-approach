"""Builds the Phase 5 SFT corpus from BIRD-train.

Design constraint that drives everything here: **a training example must look
exactly like what the pipeline sends at inference time.** The writer is
fine-tuned to answer `prompts.sql_generation_prompt`, so that same function
renders the training prompt -- schema block, guidance tips, exploration
summary, value docs, JSON response contract and all. Training on a
hand-rolled "question + schema -> SQL" format would optimize a prompt shape
the pipeline never sends and leave the gain on the floor.

What the training signal targets (from the Phase 4 failure taxonomy): **60%
of failures are relational-structure errors, the largest bucket a missing
JOIN.** The model answers from whatever single table sits closest to the
question rather than traversing to the one holding the answer column, and
recurrently returns a foreign key where the gold query joins for the
human-readable name. `--min-tables 2` and `--multi-table-ratio` exist to
weight the corpus toward exactly that.

Three choices worth stating, since each could reasonably have gone the other
way:

1. **Schema is gold-complete plus sampled distractors**, not the
   orchestrator's real output. Running the H-V loop over the train split
   would reproduce the inference schema distribution faithfully, but it
   costs GPU-hours and bakes the *current* orchestrator's recall failures
   into the training targets -- teaching the writer to produce gold SQL from
   a schema that lacks the columns that SQL needs, which is unlearnable
   noise. Distractors preserve the select-the-right-column pressure without
   the contradiction. Phase 4 established a complete schema is necessary but
   not sufficient, so the writer's deficit is reachable from here.

2. **Exploration results are real but deterministically generated.** EXPLORE
   is mandatory at inference, so every inference prompt carries an
   "Exploratory query results:" block; omitting it at training would be a
   format mismatch. Rather than spend an LLM call per example to invent the
   probes, this runs `SELECT DISTINCT <col> ... LIMIT` for the columns the
   gold query compares against literals -- which is what a well-behaved
   EXPLORE stage would have asked anyway.

3. **The target is the JSON envelope**, `{"sql": ...}`, not bare SQL, because
   that is what `_extract_sql` parses at inference.

Usage:
    uv run python -m training.sft.build_dataset --out data/sft/bird_train.jsonl
    uv run python -m training.sft.build_dataset --min-tables 2 --limit 2000
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from eval.harness.loaders import load_bird
from eval.harness.types import Question
from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema, introspect
from src.execution.sql_analysis import extract_referenced_tables_columns
from src.execution.sqlite_adapter import SQLiteExecutor
from src.writer import prompts
from training.sft.guidance import retrieve_guidance

TRAIN_DIR = "data/bird/train"
TRAIN_SQLITE_ROOT = "data/bird/train/train_databases"
EXPLORE_ROW_LIMIT = 10
MAX_EXPLORE_QUERIES = 2
# DISTINCT over a whole column is a full table scan, which is free on BIRD-dev
# (largest db ~300MB) and ruinous on BIRD-train (several databases exceed 4GB;
# a single probe ran for minutes). Probing a bounded prefix instead keeps corpus
# generation tractable and costs nothing that matters: the point of the block is
# to show the model what a column's stored values *look like* -- 'F'/'T' rather
# than 'Yes'/'No' -- and a 50k-row prefix answers that as well as a full scan.
EXPLORE_SCAN_LIMIT = 50_000


def gold_schema(gold_sql: str, schema: DatabaseSchema) -> dict[str, list[str]]:
    """Tables/columns the gold query actually references, resolved against the
    real schema so casing matches what the writer will be shown."""
    referenced = extract_referenced_tables_columns(gold_sql)
    by_table_lower = {t.name.lower(): t for t in schema.tables}
    columns_by_lower = {
        t.name.lower(): {c.name.lower(): c.name for c in t.columns} for t in schema.tables
    }

    out: dict[str, list[str]] = {}
    for table, column in referenced:
        if column in ("", "*"):
            continue
        real_table = by_table_lower.get(table.lower()) if table else None
        if real_table is None:
            # unqualified column: attribute it to whichever table defines it
            for t in schema.tables:
                if column.lower() in columns_by_lower[t.name.lower()]:
                    real_table = t
                    break
        if real_table is None:
            continue
        real_column = columns_by_lower[real_table.name.lower()].get(column.lower())
        if real_column is None:
            continue
        out.setdefault(real_table.name, [])
        if real_column not in out[real_table.name]:
            out[real_table.name].append(real_column)
    return out


def add_distractors(
    final_schema: dict[str, list[str]], schema: DatabaseSchema, n_distractors: int, rng: random.Random
) -> dict[str, list[str]]:
    """Adds columns the gold query doesn't need, so the model still has to
    choose. Drawn preferentially from tables already in scope (the realistic
    confusion -- a sibling column on the right table) and otherwise from
    neighbouring tables, mirroring what the orchestrator hands over: a
    plausible neighbourhood, not the whole database."""
    out = {t: list(cols) for t, cols in final_schema.items()}
    in_scope = set(out)

    pool: list[tuple[str, str]] = []
    for table in schema.tables:
        chosen = set(out.get(table.name, []))
        for col in table.columns:
            if col.name in chosen:
                continue
            # same-table distractors twice as likely as foreign-table ones
            weight = 2 if table.name in in_scope else 1
            pool.extend([(table.name, col.name)] * weight)

    rng.shuffle(pool)
    for table, column in pool[:n_distractors]:
        out.setdefault(table, [])
        if column not in out[table]:
            out[table].append(column)
    for table in out:
        out[table].sort()
    return out


def _literal_compared_columns(gold_sql: str, final_schema: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Columns the gold query compares to a string literal -- the ones whose
    stored encoding a writer would otherwise have to guess (`Virtual = 'Yes'`
    when the real encoding is 'F'). These are what EXPLORE should be asking
    about, so they're what the synthetic exploration block covers."""
    hits: list[tuple[str, str]] = []
    # the identifier alternatives matter: BIRD column names routinely contain
    # spaces and parentheses and are therefore backtick- or bracket-quoted
    # (`District Name` = '...'), which a bare-word pattern silently misses
    pattern = re.compile(
        r"(?:`([^`]+)`|\[([^\]]+)\]|\"([^\"]+)\"|([A-Za-z_]\w*))\s*(?:=|LIKE|IN)\s*[('\s]*'",
        re.IGNORECASE,
    )
    for match in pattern.finditer(gold_sql):
        name = next(g for g in match.groups() if g).split(".")[-1].strip()
        for table, columns in final_schema.items():
            for column in columns:
                if column.lower() == name.lower() and (table, column) not in hits:
                    hits.append((table, column))
    return hits


def _fallback_explore_columns(
    final_schema: dict[str, list[str]], schema: DatabaseSchema
) -> list[tuple[str, str]]:
    """Low-cardinality text columns in scope, used when the gold query compares
    nothing to a literal. EXPLORE is mandatory at inference and fires on every
    question, so a corpus where most prompts carry no exploration block would
    train a format the pipeline never sends -- this keeps the block present at
    a comparable rate rather than leaving it to whether gold happened to filter
    on a string."""
    by_name = {(t.name, c.name): c for t in schema.tables for c in t.columns}
    out = []
    for table, columns in final_schema.items():
        for column in columns:
            col = by_name.get((table, column))
            if col is None or not col.sample_values:
                continue
            if all(isinstance(v, str) for v in col.sample_values if v is not None):
                out.append((table, column))
    return out


def build_exploration_summary(
    executor: SQLExecutor, db_id: str, gold_sql: str, final_schema: dict[str, list[str]],
    schema: DatabaseSchema | None = None,
) -> str:
    """Mirrors writer.loop.explore's output format exactly, so the trained
    model sees at training time the block shape it will see at inference."""
    targets = _literal_compared_columns(gold_sql, final_schema)
    if not targets and schema is not None:
        targets = _fallback_explore_columns(final_schema, schema)
    targets = targets[:MAX_EXPLORE_QUERIES]
    lines = []
    for table, column in targets:
        # the displayed query is the one actually executed -- the training block
        # must not show the model a probe that wasn't run
        query = (
            f"SELECT DISTINCT `{column}` FROM "
            f"(SELECT `{column}` FROM `{table}` LIMIT {EXPLORE_SCAN_LIMIT}) "
            f"LIMIT {EXPLORE_ROW_LIMIT}"
        )
        result = executor.execute(query, db_id=db_id, row_limit=EXPLORE_ROW_LIMIT)
        if result.success:
            lines.append(f"`{query}` -> {result.rows}")
    if not lines:
        return "(no exploration performed)"
    return "Exploratory query results:\n" + "\n".join(lines)


def build_example(
    q: Question, schema: DatabaseSchema, executor: SQLExecutor, n_distractors: int, rng: random.Random
) -> dict | None:
    core = gold_schema(q.gold_sql, schema)
    if not core:
        return None  # gold SQL we can't resolve against the schema; skip rather than train on noise

    final_schema = add_distractors(core, schema, n_distractors, rng)
    value_docs = {
        (t.name.lower(), c.name.lower()): c.value_description
        for t in schema.tables
        for c in t.columns
        if c.value_description
    }
    exploration = build_exploration_summary(executor, q.db_id, q.gold_sql, final_schema, schema)
    tips = retrieve_guidance(q.question, q.evidence)

    messages = prompts.sql_generation_prompt(
        q.question, q.evidence, final_schema, tips, exploration, None, value_docs
    )
    target = json.dumps({"sql": " ".join(q.gold_sql.split())})

    return {
        "qid": q.qid,
        "db_id": q.db_id,
        "messages": messages + [{"role": "assistant", "content": target}],
        "n_gold_tables": len(core),
        "difficulty": q.difficulty,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/sft/bird_train.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="cap examples (after filtering)")
    parser.add_argument("--distractors", type=int, default=6, help="extra non-gold columns per example")
    parser.add_argument("--min-tables", type=int, default=1,
                        help="drop examples whose gold SQL touches fewer tables than this")
    parser.add_argument("--multi-table-ratio", type=float, default=None,
                        help="if set, downsample single-table examples to this fraction of the corpus")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    questions = load_bird(TRAIN_DIR, "train")
    print(f"loaded {len(questions)} BIRD-train questions across "
          f"{len({q.db_id for q in questions})} databases")

    executor = SQLiteExecutor(TRAIN_SQLITE_ROOT)
    schemas: dict[str, DatabaseSchema] = {}

    examples, skipped = [], 0
    for i, q in enumerate(questions, start=1):
        try:
            if q.db_id not in schemas:
                schemas[q.db_id] = introspect(executor, q.db_id)
            ex = build_example(q, schemas[q.db_id], executor, args.distractors, rng)
        except Exception:
            ex = None
        if ex is None or ex["n_gold_tables"] < args.min_tables:
            skipped += 1
        else:
            examples.append(ex)
        if i % 500 == 0:
            print(f"  {i}/{len(questions)} processed, {len(examples)} kept, {skipped} skipped", flush=True)

    if args.multi_table_ratio is not None:
        multi = [e for e in examples if e["n_gold_tables"] >= 2]
        single = [e for e in examples if e["n_gold_tables"] < 2]
        target_single = int(len(multi) * (1 - args.multi_table_ratio) / max(args.multi_table_ratio, 1e-6))
        rng.shuffle(single)
        examples = multi + single[:target_single]
        rng.shuffle(examples)

    if args.limit:
        examples = examples[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_multi = sum(1 for e in examples if e["n_gold_tables"] >= 2)
    print(f"\nwrote {len(examples)} examples to {out_path}")
    print(f"  multi-table (the Phase 4 failure bucket): {n_multi} ({n_multi / max(len(examples),1):.0%})")
    print(f"  skipped: {skipped}")


if __name__ == "__main__":
    main()
