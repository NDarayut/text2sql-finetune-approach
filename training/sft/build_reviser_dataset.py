"""Builds an SFT corpus for the merge-reviser from one or more GRPO-style
corpus files -- originally just BIRD-train's, now also Spider1-train's
(training/grpo/build_corpus_spider1.py), so the reviser trains across both
benchmarks' schemas instead of pattern-matching BIRD-train's 68 databases.
Pass multiple --corpus paths and they're combined into one output file.

`training/grpo/train.py` argues there is no gold *revision* to imitate --
true, there is no human-written "here is how you reconcile these two
candidates" text. But every row in `data/grpo/merge_revision_corpus.jsonl`
already carries `gold_sql`, the correct final answer, plus the two candidate
SQLs and their vote counts. That is enough to build a supervised target: it is
not a revision to imitate, but it is an *outcome* to imitate, which SFT can
learn from directly, the same way Phase 5's writer SFT did (29.5% -> 38.6% EX)
while two rounds of GRPO on this reviser showed no learning signal at all. Try
the cheap thing this project has already validated before another RL run.

Target construction, per kept row:

1. Execute `gold_sql` and both candidates against the row's BIRD-train db,
   using the exact same digest/comparison the GRPO reward uses (imported, not
   reimplemented -- two definitions of "correct" drifting apart would be a
   silent bug).
2. If a candidate's result matches gold's: the answer is that candidate's SQL,
   **unchanged**, not gold's text. The prompt's own instructions allow this
   ("It may be one of the candidates unchanged"), and it grounds the target in
   a query the writer already produced and executed successfully on the real
   schema, rather than in gold SQL's possibly different style. This also
   narrows the schema-hallucination risk Phase 5 found (SFT invents tables
   from other BIRD databases) -- most targets here are schema-valid by
   construction, not by imitation.
3. Otherwise (neither candidate matches): the answer is `gold_sql`, since nothing
   already generated was right.

The <think> block is a short, deterministically-derived note, not synthesized
reasoning -- there is no gold reasoning trace, and the GRPO reward never scored
<think> content either (only well-formedness), so there is no evidence a richer
fabricated trace would help and some reason (Phase 5's over-imitation finding)
to think a longer invented trace would just be more text to overfit.

Usage:
    uv run python -m training.sft.build_reviser_dataset --out data/sft/reviser_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import training.grpo.train as grpo_train  # noqa: E402  -- module, not names: TRAIN_DBS gets swapped per row below
from training.grpo.train import execute, results_match  # noqa: E402

CORPUS = Path("data/grpo/merge_revision_corpus.jsonl")
OUT = Path("data/sft/reviser_train.jsonl")

# Which real database directory a row's db_id lives under, keyed by the qid
# prefix build_corpus_spider1.py stamps ("spider1-N") vs plain BIRD qids ("N").
# execute()/_conn() in training.grpo.train read TRAIN_DBS as a bare module
# global at call time, so reassigning it here before each call is enough to
# point the same digest/comparison logic at either benchmark's databases --
# safe because this script is single-threaded, unlike the corpus builders.
DB_ROOTS = {
    "bird": Path("data/bird/train/train_databases"),
    "spider1": Path("data/spider1/spider/database"),
}
# execute()'s connection cache is keyed by db_id alone, not (root, db_id) --
# safe only because BIRD-train's 69 db_ids and Spider1-train's 146 share zero
# names (verified before this was written). Adding a third source needs the
# same check, or the cache will silently serve one benchmark's connection
# under another's db_id.


def db_root_for(row: dict) -> Path:
    return DB_ROOTS["spider1"] if str(row["qid"]).startswith("spider1-") else DB_ROOTS["bird"]


def build_example(row: dict) -> dict | None:
    db_id = row["db_id"]
    gold_sql = row["gold_sql"]
    candidates = row["candidates"]
    grpo_train.TRAIN_DBS = db_root_for(row)

    gold_digest = execute(db_id, gold_sql)
    if gold_digest is None:
        return None  # gold itself didn't execute on this db copy -- skip, don't guess

    matched_i = None
    for i, cand in enumerate(candidates, 1):
        if results_match(execute(db_id, cand["sql"]), gold_digest):
            matched_i = i
            break

    if matched_i is not None:
        answer_sql = candidates[matched_i - 1]["sql"]
        other = 2 if matched_i == 1 else 1
        think = (
            f"Candidate {matched_i}'s result matches what the question asks for; "
            f"Candidate {other}'s does not. Keeping Candidate {matched_i} unchanged."
        )
    else:
        answer_sql = gold_sql
        think = (
            "Neither candidate's result set matches what the question asks for -- "
            "checking the join path, filters, and aggregation and writing a "
            "corrected query."
        )

    # The prompt's user turn ends with a bare "<think>" as a textual nudge, but
    # the assistant turn is a fresh chat turn (add_generation_prompt=True at
    # both GRPO-rollout and inference time), so the completion must open its
    # own <think> tag rather than continuing the user text raw -- confirmed by
    # GRPO's format_reward, which greps the *completion alone* for a matched
    # <think>...</think> pair and scored positively on trained rollouts.
    assistant = f"<think>\n{think}\n</think>\n\n<answer>\n{answer_sql}\n</answer>"
    messages = row["prompt"] + [{"role": "assistant", "content": assistant}]
    return {
        "qid": row["qid"],
        "db_id": db_id,
        "matched_candidate": matched_i,
        "messages": messages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", nargs="+", default=[str(CORPUS)],
                     help="one or more GRPO-style corpus files, combined into one output")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    # Measured on this corpus: median 2.7k tokens, p90 6.3k, p99 10k, max 21k --
    # two full DDL schema renders plus both candidates' returned rows push this
    # far past the writer corpus's p99 of ~1.2k. 8192 matches GRPO's own
    # --max-prompt-tokens budget (training/grpo/train.py) and keeps 96% of rows.
    # Dropping rather than truncating: SFTTrainer would truncate the *end* of
    # the sequence, i.e. into the assistant's own <answer> tag -- training on a
    # cut-off target is worse than not training on that row at all.
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    args = ap.parse_args()

    rows = []
    for path in args.corpus:
        source_rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        print(f"{len(source_rows)} candidate rows in {path}")
        rows.extend(source_rows)
    print(f"{len(rows)} total")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base_model)

    def total_tokens(messages: list[dict]) -> int:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return len(tok(text)["input_ids"])

    kept = 0
    matched = 0
    skipped = 0
    too_long = 0
    with out_path.open("w") as fh:
        for row in rows:
            ex = build_example(row)
            if ex is None:
                skipped += 1
                continue
            if total_tokens(ex["messages"]) > args.max_prompt_tokens:
                too_long += 1
                continue
            if ex["matched_candidate"] is not None:
                matched += 1
            fh.write(json.dumps(ex) + "\n")
            kept += 1
            if kept % 100 == 0:
                print(f"  {kept}/{len(rows)}", flush=True)

    print(f"\n=== corpus ===")
    print(f"  kept                {kept:5d}")
    print(f"  matched a candidate {matched:5d}  ({matched / max(1, kept):.0%})")
    print(f"  needed correction   {kept - matched:5d}  ({(kept - matched) / max(1, kept):.0%})")
    print(f"  gold didn't execute {skipped:5d}  (skipped)")
    print(f"  over {args.max_prompt_tokens} tokens {too_long:5d}  (dropped)")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
