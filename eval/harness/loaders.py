"""Per-benchmark loaders. Each returns a flat list[Question] regardless of the
benchmark's native JSON layout, so everything downstream (runner, scoring,
dashboard) is benchmark-agnostic.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.harness.types import Question


def load_bird(data_dir: str | Path, split: str = "dev") -> list[Question]:
    """
    Expects BIRD's standard layout after scripts/download_bird.sh:
      data/bird/dev_20240627/dev.json
      data/bird/dev_20240627/dev_databases/<db_id>/<db_id>.sqlite
    """
    data_dir = Path(data_dir)
    json_path = next(data_dir.glob(f"**/{split}.json"))
    with open(json_path) as f:
        raw = json.load(f)

    questions = []
    for item in raw:
        questions.append(
            Question(
                qid=str(item.get("question_id", len(questions))),
                db_id=item["db_id"],
                question=item["question"],
                gold_sql=item["SQL"],
                evidence=item.get("evidence") or None,
                difficulty=item.get("difficulty"),
                benchmark="bird",
            )
        )
    return questions


def load_spider1(data_dir: str | Path, split: str = "dev") -> list[Question]:
    """
    Expects Spider 1.0's standard layout after scripts/download_spider1.sh:
      data/spider1/spider/dev.json (or train_spider.json)
      data/spider1/spider/database/<db_id>/<db_id>.sqlite
    """
    data_dir = Path(data_dir)
    filename = "dev.json" if split == "dev" else "train_spider.json"
    json_path = next(data_dir.glob(f"**/{filename}"))
    with open(json_path) as f:
        raw = json.load(f)

    questions = []
    for item in raw:
        questions.append(
            Question(
                qid=str(len(questions)),
                db_id=item["db_id"],
                question=item["question"],
                gold_sql=item["query"],
                evidence=None,
                difficulty=None,  # Spider 1.0 doesn't ship per-question difficulty in the raw json
                benchmark="spider1",
            )
        )
    return questions


def load_spider2_snow(data_dir: str | Path) -> list[Question]:
    """
    Expects the xlang-ai/Spider2 repo layout under data/spider2-snow/spider2/spider2-snow/,
    per scripts/setup_spider2_snow.md. The exact filenames should be confirmed against
    that repo's README once cloned; this loader assumes a `spider2-snow.jsonl` manifest
    with fields {instance_id, db (as "DATABASE.SCHEMA"), question, sql} based on the
    upstream repo's documented format, and should be adjusted if the repo's layout differs.
    """
    data_dir = Path(data_dir)
    manifest_path = next(data_dir.glob("**/spider2-snow.jsonl"))

    questions = []
    with open(manifest_path) as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            questions.append(
                Question(
                    qid=item.get("instance_id", str(len(questions))),
                    db_id=item["db"],
                    question=item["question"],
                    gold_sql=item.get("sql", ""),  # gold SQL may be withheld for some instances
                    evidence=None,
                    difficulty=None,
                    benchmark="spider2-snow",
                )
            )
    return questions


def load_spider2_lite_local(data_dir: str | Path) -> list[Question]:
    """The 135-question **local-SQLite subset** of Spider2-Lite's 547 total
    instances -- the only slice runnable with zero external (BigQuery/Snowflake)
    accounts. See scripts/run_spider2_lite_local.py's module docstring for the
    full context on why this split exists and how it's scored.

    Expects data/spider2/spider2-lite/ (the xlang-ai/Spider2 spider2-lite
    checkout): spider2-lite.jsonl (all 547 instances, {instance_id, db,
    question, external_knowledge}) and resource/databases/<db>.sqlite (flat,
    unlike BIRD/Spider1's one-subfolder-per-db_id layout -- callers must use
    their own db_path_template, not the {db_id}/{db_id}.sqlite BIRD/Spider1
    assume).

    Local instances are identified by instance_id prefix "local" (vs "bq"/
    "sf"/"local_sqlite... in principle, but in practice this prefix alone
    exactly matches the local-SQLite subset -- verified against the 135 count
    in this module's own docstring and the runner's).

    gold_sql is shipped for only ~24/135 of these (evaluation_suite/gold/sql/
    <instance_id>.sql); the rest score against evaluation_suite/gold/exec_result/
    instead (see scripts/run_spider2_lite_local.py's score_against_gold), so
    gold_sql is "" rather than absent for those -- exact_match_ex-style scoring
    would be blind on them regardless of whether this field is populated.
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir / "spider2-lite.jsonl"
    gold_sql_dir = data_dir / "evaluation_suite" / "gold" / "sql"

    questions = []
    with open(manifest_path) as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            instance_id = item["instance_id"]
            if not instance_id.startswith("local"):
                continue
            gold_path = gold_sql_dir / f"{instance_id}.sql"
            gold_sql = gold_path.read_text().strip() if gold_path.exists() else ""
            questions.append(
                Question(
                    qid=instance_id,
                    db_id=item["db"],
                    question=item["question"],
                    gold_sql=gold_sql,
                    evidence=None,
                    difficulty=None,
                    benchmark="spider2-lite-local",
                )
            )
    return questions


LOADERS = {
    "bird": load_bird,
    "spider1": load_spider1,
    "spider2-snow": load_spider2_snow,
    "spider2-lite-local": load_spider2_lite_local,
}
