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
import hashlib
import json
import re
import sqlite3
import sys
import threading
import time
from collections import Counter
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

    Only equality matters, never the rows themselves, so the reward compares
    digests. Rows are keyed by repr and sorted as strings: sorting the tuples
    directly raises TypeError the moment a column mixes NULL with text, which
    any LEFT JOIN produces. Counting first preserves the multiset semantics
    BIRD's scorer uses, and the row count is folded in so a capped result never
    matches an uncapped one.
    """
    counts = Counter(repr(tuple(r)) for r in rows)
    blob = f"n={len(rows)}\n" + "\n".join(f"{n}x{row}" for row, n in sorted(counts.items()))
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


# One sqlite connection per (thread, database). Connections belong to the thread
# that opened them, and the reward scores a batch across a thread pool.
_local = threading.local()


def _conn(db_id: str):
    cache = getattr(_local, "conns", None)
    if cache is None:
        cache = _local.conns = {}
    if db_id not in cache:
        path = TRAIN_DBS / db_id / f"{db_id}.sqlite"
        if not path.exists():
            cache[db_id] = None
        else:
            c = sqlite3.connect(str(path), check_same_thread=False)
            c.execute("PRAGMA query_only = ON")
            cache[db_id] = c
    return cache[db_id]


def execute(db_id: str, sql: str, timeout: float = 30.0) -> str | None:
    """Digest of the query's result set, or None if it failed or timed out.

    Cancellation uses sqlite's progress handler rather than a subprocess. The
    original version forked per query, which Python 3.12 refuses inside a
    threaded process holding file locks ("os.fork is unsafe while filelock is
    changing descriptor ownership") -- and a fork per query was expensive
    anyway. The progress handler is the same mechanism SQLiteExecutor uses, and
    it is the only one that can interrupt a blocking call into the sqlite C
    library from another thread.

    The timeout is generous because a reward that depends on machine load is a
    reward that injects noise into the gradient: a query passing alone and
    timing out under twelve concurrent peers would flip its own label.
    """
    if not sql.strip():
        return None
    conn = _conn(db_id)
    if conn is None:
        return None

    deadline = time.monotonic() + timeout

    def _abort_if_over_budget() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_abort_if_over_budget, 5_000)
    try:
        cur = conn.execute(sql)
        # Bounded: a join returning millions of rows can finish inside the
        # timeout and then exhaust memory materialising them.
        return _result_digest(cur.fetchmany(ROW_CAP))
    except sqlite3.Error:
        return None
    finally:
        conn.set_progress_handler(None, 0)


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
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="CSC-SQL appendix B uses 3e-6, but full fine-tunes on "
                         "4x80GB; LoRA tolerates/wants more than full FT.")
    ap.add_argument("--lr-scheduler", default="cosine",
                    help="CSC-SQL appendix B: cosine. transformers default is linear.")
    ap.add_argument("--warmup-ratio", type=float, default=0.1,
                    help="CSC-SQL appendix B: 0.1. transformers default is 0.0.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=768)
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192,
                    help="drop longer prompts. GRPO holds num_generations sequences "
                         "per prompt, so peak memory scales with prompt length; the "
                         "corpus tail reaches ~21k tokens and would OOM a 16GB card. "
                         "8192 keeps 96%% of rows.")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N corpus rows (smoke tests)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--reward-workers", type=int, default=12,
                    help="concurrent SQL executions when scoring a batch")
    ap.add_argument("--vllm-url", default=None,
                    help="TRL vllm-serve URL for rollouts on a second GPU. Note this "
                         "path syncs weights over NCCL and breaks when "
                         "CUDA_VISIBLE_DEVICES masks the trainer's device.")
    ap.add_argument("--vllm-colocate", action="store_true",
                    help="run vLLM in-process on the training GPU. Avoids the NCCL "
                         "weight-sync entirely; costs KV-cache memory on the same card.")
    ap.add_argument("--generation-batch-size", type=int, default=128,
                    help="completions generated per round. THE throughput knob: measured "
                         "27.2s to generate one prompt's 8 completions versus 2.9s per "
                         "prompt at 16 prompts in flight -- 9.4x, same hardware. Must be "
                         "divisible by both num_generations and the train micro-batch.")
    ap.add_argument("--no-quant", action="store_true",
                    help="train in bf16 instead of 4-bit NF4. bitsandbytes dequantizes on "
                         "every forward AND backward, and the LoRA is merged into 4-bit "
                         "weights each generation round; a 3B in bf16 is 6.2GB and fits "
                         "alongside a small vLLM allocation.")
    ap.add_argument("--vllm-sleep", action="store_true",
                    help="let vLLM release its weights/KV between generation rounds, so "
                         "the training pass can use the whole card")
    ap.add_argument("--no-grad-checkpoint", action="store_true",
                    help="trade memory for ~30%% faster backward")
    ap.add_argument("--vllm-mem", type=float, default=0.28,
                    help="fraction of the card vLLM may take when colocated. The 4-bit "
                         "policy, its LoRA grads and activations need the rest.")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig, TrainerCallback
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

    if args.limit:
        rows = rows[: args.limit]
        print(f"limited to {len(rows)} rows")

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
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.generation_batch_size,
        learning_rate=args.lr,
        # CSC-SQL appendix B trains its merge-revision model with a cosine
        # schedule and a 0.1 warmup ratio; the transformers default is linear
        # with no warmup, which starts at full LR on step 1.
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_tokens,
        temperature=0.8,          # match inference; rollouts must look like serving
        bf16=True,
        gradient_checkpointing=not args.no_grad_checkpoint,
        logging_steps=5,
        save_steps=100,
        report_to=[],
        # TRL 1.9's GRPOConfig has no max_prompt_length: prompts are not
        # truncated by the trainer, so the corpus filter above is the only bound
        # on sequence length -- which is why it drops rather than truncates.
        model_init_kwargs={"dtype": torch.bfloat16},
        use_vllm=bool(args.vllm_url or args.vllm_colocate),
        **(
            {"vllm_mode": "colocate",
             "vllm_gpu_memory_utilization": args.vllm_mem,
             "vllm_enable_sleep_mode": args.vllm_sleep,
             "vllm_max_model_length": args.max_prompt_tokens + args.max_completion_tokens}
            if args.vllm_colocate
            else {"vllm_mode": "server", "vllm_server_base_url": args.vllm_url}
            if args.vllm_url
            else {}
        ),
    )

    class JsonlLogger(TrainerCallback):
        """Trainer.log was not reaching the console at logging_steps, so a
        17-hour run had no visible reward curve. Write it ourselves."""

        def __init__(self, path: Path):
            self.path = path
            path.parent.mkdir(parents=True, exist_ok=True)

        def on_log(self, args_, state, control, logs=None, **kw):
            if not logs:
                return
            rec = {"step": state.global_step, **logs}
            with self.path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            keys = ("reward", "reward_std", "frac_reward_zero_std",
                    "completions/mean_length", "completions/clipped_ratio", "loss")
            shown = "  ".join(f"{k.split('/')[-1]}={logs[k]:.3f}"
                              for k in keys if isinstance(logs.get(k), (int, float)))
            if shown:
                print(f"[step {state.global_step}] {shown}", flush=True)

    trainer = GRPOTrainer(
        model=args.base_model,
        args=cfg,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        processing_class=tok,
        callbacks=[JsonlLogger(Path(args.out) / "metrics.jsonl")],
        reward_funcs=[build_reward({}, workers=args.reward_workers)],
        # TRL 1.9 takes the quantization config on the trainer, not in
        # model_init_kwargs; 4-bit NF4 is what makes a 3B policy plus its
        # rollouts fit one 16GB card.
        quantization_config=None if args.no_quant else BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        peft_config=LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ),
    )
    trainer.train()
    trainer.save_model(args.out)
    print(f"\nadapter -> {args.out}")


if __name__ == "__main__":
    main()
