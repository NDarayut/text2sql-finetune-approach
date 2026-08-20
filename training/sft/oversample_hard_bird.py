"""Duplicates the structurally hardest rows of the BIRD merge-revision corpus,
to be added as an extra --corpus source alongside the untouched originals when
building the combined BIRD+Spider1 reviser SFT set.

Why: the first BIRD+Spider1 combined reviser (see docs/handoff.md and the
leaderboard artifact) regressed BIRD by -1.1pp overall, concentrated almost
entirely in the challenging bucket (45.5% -> 40.7%, -4.8pp) while moderate held
flat and simple dipped only -1.1pp. Diluting BIRD 1,389:2,859 with Spider1 rows
plausibly under-weighted exactly the examples the reviser most needs practice
on. Rather than reweighting by BIRD's own difficulty label -- BIRD-train ships
no difficulty field at all, only dev does -- this scores each row's gold_sql
by structural complexity (joins, nesting, aggregation, set ops), the same
axes BIRD's own difficulty split correlates with per their paper. A rule-based
score, not a model's opinion of difficulty: consistent with this project's one
validated principle (see [[text2sql-design-principle]]) -- mechanism over
judgement.

Usage:
    uv run python -m training.sft.oversample_hard_bird
    # then rebuild the combined corpus with the extra copies mixed in:
    uv run python -m training.sft.build_reviser_dataset \\
        --corpus data/grpo/merge_revision_corpus.jsonl \\
                 data/grpo/merge_revision_corpus_bird_hard_x2.jsonl \\
                 data/grpo/merge_revision_corpus_spider1.jsonl \\
        --out data/sft/reviser_train_combined_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CORPUS = Path("data/grpo/merge_revision_corpus.jsonl")
OUT = Path("data/grpo/merge_revision_corpus_bird_hard_x2.jsonl")

JOIN_RE = re.compile(r"\bJOIN\b", re.IGNORECASE)
SELECT_RE = re.compile(r"\bSELECT\b", re.IGNORECASE)
AGG_RE = re.compile(r"\b(COUNT|SUM|AVG|MAX|MIN)\s*\(", re.IGNORECASE)
GROUPBY_RE = re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE)
HAVING_RE = re.compile(r"\bHAVING\b", re.IGNORECASE)
SETOP_RE = re.compile(r"\b(UNION|INTERSECT|EXCEPT)\b", re.IGNORECASE)
CASE_RE = re.compile(r"\bCASE\b", re.IGNORECASE)


def complexity(sql: str) -> int:
    """Higher = structurally harder. Not calibrated against BIRD's own
    difficulty labels (BIRD-train ships none) -- calibrated against the axes
    BIRD's paper describes those labels as tracking: join count, subquery
    nesting, aggregation, and set operations."""
    n_joins = len(JOIN_RE.findall(sql))
    n_selects = len(SELECT_RE.findall(sql))
    n_subqueries = max(0, n_selects - 1)  # every SELECT beyond the first is a nested query
    n_aggs = len(AGG_RE.findall(sql))
    has_groupby = 1 if GROUPBY_RE.search(sql) else 0
    has_having = 1 if HAVING_RE.search(sql) else 0
    n_setops = len(SETOP_RE.findall(sql))
    has_case = 1 if CASE_RE.search(sql) else 0
    return n_joins + 2 * n_subqueries + n_aggs + has_groupby + has_having + 2 * n_setops + has_case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out", default=str(OUT))
    # BIRD dev's own challenging bucket is 145/1534 = 9.5% -- match that
    # proportion on the train-side proxy score rather than picking an
    # arbitrary cut, so this oversamples a comparably-sized "hard" slice.
    ap.add_argument("--top-fraction", type=float, default=0.095)
    ap.add_argument("--extra-copies", type=int, default=2,
                     help="how many additional copies of each hard row to emit "
                          "(2 -> hard rows get 3x total weight once mixed with the original)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.corpus).read_text().splitlines() if l.strip()]
    scored = sorted(rows, key=lambda r: complexity(r["gold_sql"]), reverse=True)
    n_hard = max(1, round(len(scored) * args.top_fraction))
    hard = scored[:n_hard]

    scores = [complexity(r["gold_sql"]) for r in scored]
    print(f"{len(rows)} rows scored; complexity range {min(scores)}-{max(scores)}")
    print(f"top {args.top_fraction:.1%} = {n_hard} rows, complexity >= {complexity(hard[-1]['gold_sql'])}")
    print(f"emitting {args.extra_copies} extra cop{'y' if args.extra_copies == 1 else 'ies'} each "
          f"-> {n_hard * args.extra_copies} extra rows")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for _ in range(args.extra_copies):
            for row in hard:
                fh.write(json.dumps(row) + "\n")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
