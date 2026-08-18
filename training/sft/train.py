"""QLoRA SFT for the writer backbone (Qwen2.5-Coder-7B-Instruct).

LitE-SQL's recipe is SFT then execution-feedback RFT; this is the SFT half.
It is QLoRA rather than the paper's full fine-tune because the hardware is
2x RTX 4070 Ti SUPER (16GB each) against the paper's 4xA100 -- 7B bf16
weights alone don't fit one card with optimizer state, let alone activations.

Trains on the *base* checkpoint, not the AWQ one the vLLM servers serve:
AWQ weights are inference-only. The adapter produced here is merged into
bf16 and then quantized for serving (see --merge in this module's CLI and
scripts/serve_writer.sh).

GPU note: both vLLM servers must be stopped first -- they hold ~85% of each
card's memory. `pkill -f "vllm serve"` before running this.

Also used, via --base-model, to train the reviser (Qwen2.5-Coder-3B-Instruct)
on the merge-revision corpus -- same recipe, different backbone and data; see
training/sft/build_reviser_dataset.py for that corpus's shape.

Usage:
    uv run python -m training.sft.train --data data/sft/bird_train.jsonl
    uv run python -m training.sft.train --merge out/sft-adapter --out out/sft-merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"


def load_examples(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no examples in {path}")
    return rows


def train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_examples(args.data)
    n_multi = sum(1 for r in rows if r.get("n_gold_tables", 1) >= 2)
    print(f"{len(rows)} examples, {n_multi} multi-table ({n_multi / len(rows):.0%})")

    # hold out a fixed slice for eval loss; BIRD-dev stays untouched as the
    # real benchmark, so this is only a training-health signal
    dataset = Dataset.from_list([{"messages": r["messages"]} for r in rows]).train_test_split(
        test_size=args.eval_fraction, seed=args.seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # attention + MLP projections: SQL generation is as much a
        # feed-forward-knowledge task (which join reaches which table) as an
        # attention-routing one, so restricting to q/v underfits the target
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,  # warmup_ratio is deprecated in transformers 5.x
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_len,
        packing=False,  # schema-heavy prompts vary a lot in length; packing would
                        # blur example boundaries for little throughput gain here
        report_to=[],
        seed=args.seed,
        # only the assistant turn carries signal -- the prompt is fixed scaffolding
        # the model will always be given, so training on it wastes capacity
        assistant_only_loss=True,
        model_init_kwargs={
            "dtype": torch.bfloat16,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",  # no flash-attn wheel on this box (no nvcc)
        },
    )

    trainer = SFTTrainer(
        model=args.base_model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=peft_config,
        processing_class=tokenizer,
        quantization_config=quant_config,
    )

    # resume automatically if a checkpoint from a killed/crashed run is sitting
    # in --out -- e.g. a mid-run CUDA OOM on one outlier-length example
    # shouldn't throw away the steps already trained
    resume = any(Path(args.out).glob("checkpoint-*")) if Path(args.out).exists() else False
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.out)
    print(f"adapter saved to {args.out}")


def merge(adapter_dir: str, out_dir: str, base_model: str) -> None:
    """Merges the LoRA adapter into bf16 base weights so vLLM can serve it.

    Loads the base in bf16 rather than 4-bit: merging into a quantized base
    bakes in quantization error that a later serving-time quantization would
    compound.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out_dir)
    print(f"merged model written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                        help="e.g. Qwen/Qwen2.5-Coder-3B-Instruct to train the reviser instead of the writer")
    parser.add_argument("--data", default="data/sft/bird_train.jsonl")
    parser.add_argument("--out", default="out/sft-adapter")
    parser.add_argument("--epochs", type=float, default=2.0)
    # measured on one 4070 Ti SUPER at seq 1536: batch 1 = 0.97 samples/s,
    # batch 4 = 1.05, batch 8 = CUDA OOM. The card is compute-bound, not
    # memory-bound, so batch 4 is the top of a very flat curve -- don't expect
    # throughput from raising it.
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    # measured over the built corpus: p99 = 1193 tokens, max = 1404. A 4096 cap
    # would pad/allocate ~3x wider than anything in the data, so this is chosen
    # from the distribution rather than from habit -- re-check if the schema
    # block, guidance library, or exploration budget grows.
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge", metavar="ADAPTER_DIR",
                        help="merge an existing adapter into bf16 base weights and exit")
    args = parser.parse_args()

    if args.merge:
        merge(args.merge, args.out, args.base_model)
    else:
        train(args)


if __name__ == "__main__":
    main()
