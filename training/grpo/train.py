"""GRPO on the merge-revision model.

What is being trained and why. On BIRD dev the system scores ~56% EX while a
correct query sits somewhere in its own candidate set ~70% of the time. That
~14-point gap is a *selection* failure, and merge revision is the component that
selects. It is the only untrained part of the pipeline, and CSC-SQL's Table 2
shows an untrained reviser is where their gains come from too.

Why reinforcement learning rather than SFT. There is no gold "correct revision"
to imitate -- the target is not a string, it is an outcome: does the emitted
query return the rows the question asked for. That is checkable but not
differentiable, which is the shape GRPO is for. Our earlier SFT on gold SQL also
taught schema priors the model over-applied (inventing tables that exist in
*other* BIRD databases), and more imitation of gold text plausibly worsens that.

Reward, following the paper:

    R = R_EX + 0.1 * R_format

    R_EX      1 if the generated SQL's execution result equals gold's, else 0
    R_format  1 if the output is well-formed <think>...</think><answer>...</answer>

The format term is small on purpose: it should tidy up parsing, not compete with
correctness. A model that emits perfectly-formatted wrong SQL scores 0.1.

Model size. A 3B reviser paired with the 7B generator -- the paper's own
configuration (their Table 2 reports 3B and 7B revisers; 3B is competitive). It
also fits: QLoRA training on one 16GB card, with rollout generation on the other.

    # GPU 0 serves rollouts, GPU 1 trains
    CUDA_VISIBLE_DEVICES=1 uv run python training/grpo/train.py
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

CORPUS = Path("data/grpo/merge_revision_corpus.jsonl")
TRAIN_DBS = Path("data/bird/train/train_databases")
BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
OUT_DIR = Path("out/grpo-reviser")

ROW_CAP = 500_000

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_answer(text: str) -> str:
    m = _ANSWER.search(text)
    if m:
        return m.group(1).strip()
    # the parser at inference time falls back the same way, so the reward must
    # too -- otherwise we would train against a stricter contract than we serve
    m = re.search(r"(SELECT\b.*)", text, re.S | re.I)
    return m.group(1).strip() if m else ""


def format_reward(text: str) -> float:
    return 1.0 if (_THINK.search(text) and _ANSWER.search(text)) else 0.0


# --- execution reward -------------------------------------------------------
# Runs in a separate short-lived process. A generated query can be a cartesian
# product over million-row tables; without a hard wall that stalls training the
# way it stalled the benchmark run at question 101. A timeout inside the same
# process cannot interrupt a blocking sqlite3 C call, so it has to be a process.

def _result_digest(rows) -> str:
    """Order-independent fingerprint of a result set.

    Sent back from the child instead of the rows themselves. A query can return
    thousands of rows and pickling those through a pipe was the dominant cost of
    the reward function -- and we never need the rows, only whether two results
    are equal.

    Rows are keyed by repr and sorted as strings: sorting the tuples directly
    raises TypeError the moment a column mixes NULL with text, which any LEFT
    JOIN can produce. Counting first preserves multiset semantics, which is the
    equality BIRD's scorer uses.
    """
    import hashlib
    from collections import Counter

    counts = Counter(repr(tuple(r)) for r in rows)
    blob = f"n={len(rows)}\n" + "\n".join(f"{n}x{row}" for row, n in sorted(counts.items()))
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


def _run_sql(conn_path: str, sql: str, q: mp.Queue) -> None:
    import sqlite3

    try:
        conn = sqlite3.connect(conn_path)
        conn.execute("PRAGMA query_only = ON")
        cur = conn.execute(sql)
        # Bounded: a join that returns millions of rows can finish inside the
        # timeout and then OOM the child materialising them. BIRD answers are
        # small, so a query at the cap is not a plausible answer anyway; the
        # row count goes into the digest so a capped result never compares equal
        # to an uncapped one.
        rows = cur.fetchmany(ROW_CAP)
        q.put(("ok", _result_digest(rows)))
        conn.close()
    except Exception as exc:
        q.put(("err", str(exc)))


def execute(db_id: str, sql: str, timeout: float = 30.0) -> str | None:
    """Digest of the query's result set, or None if it failed or timed out.

    The timeout is generous (30s, matching SQLiteExecutor) because a reward that
    depends on machine load is a reward that injects noise into training: a query
    which passes when run alone and times out when twelve run at once would flip
    its own label. Anything still running after 30s is not a usable answer.
    """
    if not sql.strip():
        return None
    path = TRAIN_DBS / db_id / f"{db_id}.sqlite"
    if not path.exists():
        return None
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_run_sql, args=(str(path), sql, q), daemon=True)
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(1)
        return None
    if q.empty():
        return None
    kind, payload = q.get()
    return payload if kind == "ok" else None


def results_match(a, b) -> bool:
    """Digest equality. None means the query failed, and a failure never matches
    anything -- including another failure."""
    return a is not None and b is not None and a == b


def build_reward(gold_cache: dict, workers: int = 12, cache_cap: int = 200_000):
    pred_cache: dict = {}

    def rows_for(db: str, sql: str):
        key = (db, sql)
        if key not in pred_cache:
            if len(pred_cache) >= cache_cap:
                pred_cache.clear()  # bounded; a long run must not grow without limit
            pred_cache[key] = execute(db, sql)
        return pred_cache[key]

    def reward_fn(completions, db_id, gold_sql, **kwargs) -> list[float]:
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]

        # gold first and sequentially: one query per distinct (db, gold), and
        # they are shared across every completion in the group
        for db, gold in zip(db_id, gold_sql):
            if (db, gold) not in gold_cache:
                gold_cache[(db, gold)] = execute(db, gold)

        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(texts)))) as pool:
            pred = list(pool.map(
                lambda t: rows_for(t[0], extract_answer(t[1])),
                list(zip(db_id, texts)),
            ))

        out = []
        for text, db, gold, pred_rows in zip(texts, db_id, gold_sql, pred):
            r_ex = 1.0 if results_match(pred_rows, gold_cache[(db, gold)]) else 0.0
            out.append(r_ex + 0.1 * format_reward(text))
        return out

    return reward_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--num-generations", type=int, default=8,
                    help="GRPO group size; the advantage is computed within a group, "
                         "so this must be >1 or there is no gradient signal")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=768)
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192,
                    help="drop longer prompts. GRPO holds num_generations sequences "
                         "per prompt, so peak memory scales with prompt length; the "
                         "corpus tail reaches ~21k tokens and would OOM a 16GB card. "
                         "8192 keeps 96%% of rows.")
    ap.add_argument("--reward-workers", type=int, default=12,
                    help="concurrent SQL executions when scoring a batch")
    ap.add_argument("--vllm-url", default=None,
                    help="e.g. http://localhost:8002 to generate rollouts on the other GPU")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    rows = [json.loads(l) for l in Path(args.corpus).read_text().splitlines() if l.strip()]
    print(f"{len(rows)} merge-revision situations")

    # Length filter. Prompt length is dominated by the DDL schema, which varies
    # by two orders of magnitude across BIRD-train: median ~2.6k tokens but a
    # tail past 21k. GRPO keeps num_generations sequences in flight per prompt,
    # so the tail is what decides whether training fits in 16GB, not the median.
    # Dropping rather than truncating: a truncated schema silently removes the
    # table the candidates disagree about, which would teach the reviser to
    # choose between two answers it can no longer check.
    tok_probe = AutoTokenizer.from_pretrained(args.base_model)

    def prompt_tokens(msgs) -> int:
        text = tok_probe.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        return len(tok_probe(text)["input_ids"])

    before = len(rows)
    rows = [r for r in rows if prompt_tokens(r["prompt"]) <= args.max_prompt_tokens]
    dropped = before - len(rows)
    if dropped:
        print(f"dropped {dropped} rows over {args.max_prompt_tokens} prompt tokens "
              f"({dropped/before:.0%}); {len(rows)} remain")

    data = Dataset.from_list([
        {"prompt": r["prompt"], "db_id": r["db_id"], "gold_sql": r["gold_sql"]}
        for r in rows
    ])
    split = data.train_test_split(test_size=args.eval_frac, seed=0)
    print(f"train {len(split['train'])}  eval {len(split['test'])}")

    tok = tok_probe

    cfg = GRPOConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_tokens,
        max_completion_length=args.max_completion_tokens,
        temperature=0.8,          # match inference; rollouts must look like serving
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=100,
        report_to=[],
        use_vllm=bool(args.vllm_url),
        **({"vllm_server_base_url": args.vllm_url} if args.vllm_url else {}),
    )

    trainer = GRPOTrainer(
        model=args.base_model,
        args=cfg,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        processing_class=tok,
        reward_funcs=[build_reward({}, workers=args.reward_workers)],
        peft_config=LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
        model_init_kwargs={
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            "dtype": torch.bfloat16,
        },
    )
    trainer.train()
    trainer.save_model(args.out)
    print(f"\nadapter -> {args.out}")


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
