# Resume here — 2026-08-07 end of day

Written to be read cold. `docs/architecture.md` describes the system;
`docs/experiments.md` is the full log. This file is only "where we stopped and
what to do next".

Branch: `fix/refine-loop-and-oracle-instrumentation` (not merged to main).
Nothing is running. Both GPUs are free.

**Read section 0 first.** Sections 1-2 are still current. Section 3 is superseded
by 3a/3b. Section 4 is superseded by section 0.

---

## 0. 2026-08-07: GRPO trained, no learning signal, A/B not yet run

### The one thing to do next

**Run the A/B with `out/grpo-reviser/checkpoint-100`.** Serve the 7B writer and
the trained 3B reviser separately, run full dev with `--reviser-url` at the 3B,
and compare to `eval/results/devfull_csc/` with **paired McNemar over all 1,534
questions**. ~1.4h; the baseline arm already exists.

Do this *before* any further hyperparameter work. It is the only instrument that
measures the thing we care about (do we recover any of the 219 questions lost to
selection), and unlike the training reward curve it is immune to the
difficulty-confound described below.

Expectation: small at best. 200 questions of LoRA training against the paper's
~4,500-example full fine-tune is very little. But per their Table 2 an
*untrained* reviser scores **below** plain self-consistency, and our
`devfull_csc` baseline carries one -- so the A/B may show a handicap being
removed even if little was learned.

### What was done

Both blockers from section 3 were resolved, and both were wrong as stated:

1. **"Metrics do not fire" was never real.** `JsonlLogger` works. The smoke test
   that "proved" otherwise never reached `logging_steps=5`.
2. **"Use `--generation-batch-size 128`" was backwards** -- it is 1.8x *slower*
   in colocate (59.9 vs 32.7 s/prompt, monotonic across 8/32/128). The original
   benchmark measured standalone vLLM owning the card. See 3a.
3. **bf16 over 4-bit QLoRA is a real 1.5x** (32.7 vs 47.8 s/it). Gradient
   checkpointing must stay -- without it bf16 OOMs.
4. GPU 0 and GPU 1 are equivalent (196.3 vs 198.6s, identical rewards).

### Two training runs, neither showing learning

| | v2 (kept) | aborted |
|---|---|---|
| dir | `out/grpo-reviser/` | `out/grpo-reviser-aborted-batch1/` |
| config | 2 prompts/update, cosine+warmup 0.1 | 1 prompt/update, linear, no warmup |
| stopped at | step 100 (200 questions), user's call | step 150, killed |
| zero-gradient steps | **30%** | 39% |
| entropy drift | -0.0099 | +0.0025 |
| reward 1st->2nd half | 0.441 -> 0.358 (-1.93 sigma) | 0.429 -> 0.357 (-1.30 sigma) |

The batch-size fix (grad_accum 8 -> 16, from CSC-SQL's effective batch) moved
zero-gradient steps 39% -> 30%, the predicted direction, but 6/20 vs 13/33 is far
from significant. **The diagnosis is unconfirmed.** Reward declined slightly in
both runs.

### Why the reward curve cannot settle this — a harness gap worth fixing

**Every logged reward point covers a different set of questions**, and BIRD
difficulty varies enormously. The series partly measures *which questions were
drawn*, not *how good the policy is*. That is why 6-point "trends" kept appearing
and evaporating.

**No held-out evaluation ran during training.** `eval_dataset` is passed to
`GRPOTrainer` but no `eval_strategy`/`eval_steps` is set on `GRPOConfig`, so the
25 held-out rows were never scored. Fixing that is the single highest-value
change to `training/grpo/train.py`: a fixed eval set scored every N steps gives a
learning curve that is not confounded by question difficulty. Without it, a
training run is not interpretable except through a full A/B.

### For the next training run

- **`--num-generations 6`** to match the paper. We use 8, i.e. 33% more compute
  per prompt for no reason. ~4.7h -> ~3.5h for 500.
- **Add `eval_strategy="steps"` + `eval_steps`** (above).
- Keep: bf16, gradient checkpointing, `--generation-batch-size` at the default,
  `--vllm-sleep --vllm-mem 0.45`, cosine + warmup 0.1, lr 1e-5.
- Do **not** raise the learning rate to 1e-4. An earlier read of 1e-5 as "10x too
  low for LoRA" was wrong; CSC-SQL uses 3e-6.

### Artifacts

| what | where | state |
|---|---|---|
| trained adapter | `out/grpo-reviser/checkpoint-100/` | 229MB, global_step 100, epoch 0.42 |
| its metrics | `out/grpo-reviser/metrics.jsonl` | 20 logged points |
| aborted run | `out/grpo-reviser-aborted-batch1/` | checkpoint-100 + metrics + log |
| throughput probes | `out/grpo-{logcheck,bf16check2,genbatch*,gpu0-control}/` | disposable |

`data/grpo/merge_revision_corpus.jsonl` (1,389 ex) and `eval/results/devfull_csc/`
are unchanged and still must not be regenerated.

---

## 1. The headline result, finished today

Full BIRD dev, all 1,534 questions, `writer-base` (no adapter), CSC writer at
N=8/M=8/top-2, T=0.8. Run dir: `eval/results/devfull_csc/`.

| | |
|---|---|
| **EX** | **54.56%** (837/1534) |
| **Oracle EX** | **68.84%** |
| Lost to selection | **219** (14.3%) |
| Executes | 98.0% |
| Avg LLM calls | 1.59 |

simple 60.8% (n=925) · moderate 46.1% (n=464) · challenging 42.1% (n=145)

Branch split: unanimous 600 (39%, EX 73.5%) · revised 904 (59%, EX 43.8%) ·
nothing executed 30. Revision changed the answer 496 times, kept the leader 408.

**Do not read 73.5% vs 43.8% as revision hurting.** Sample disagreement is
itself a difficulty signal, so those are different populations, not an A/B.

### Why this matters

1. **The stratified 88 was hard; our stack was not 20 points down.** 88 = 40.9%,
   dev average = 54.6%. The gap to CSC-SQL's published CSC@8 (64.28% on these
   exact weights) is **9.7 points**, not 21. The "we cannot interpret our own
   number" problem, open since Phase 3, is closed.
2. **Generation is no longer the constraint. Selection is.** Our oracle (68.84%)
   is *above* their published score. A correct query is in our candidate set on
   69% of questions and we discard it on 219. Every earlier run measured
   `n_lost_to_selection` = 0; that era is over.

That second point is the entire justification for training the reviser.

---

## 2. What is done and safe

| Artifact | Where | State |
|---|---|---|
| Dev baseline (pre-training arm of the A/B) | `eval/results/devfull_csc/` | complete, 1,534 q |
| GRPO corpus | `data/grpo/merge_revision_corpus.jsonl` | 1,389 examples, 68 dbs |
| Distinct-value scan cache | `data/cache/distinct_values_s3.pkl` | warm, gitignored |
| Reward function | `training/grpo/train.py` | verified correct + deterministic |
| Corpus builder | `training/grpo/build_corpus.py` | done, resumable |

Neither expensive artifact needs regenerating. The corpus took ~1 hour of
two-GPU generation; the dev run took ~1.4 hours.

**Corpus is validated end to end**: gold SQL fed in as a completion scores 1.1
on 25/25 rows through the real reward path, so prompts, answer extraction,
execution and comparison all agree.

---

## 3. Fine-tuning: both blockers resolved 2026-08-07 — read 3a first

> **2026-08-07 update. Section 3 below is superseded; keep it for the reasoning
> trail, but take the numbers from 3a.** Blocker 1 was not real. Blocker 2's
> proposed fix was backwards.

### 3a. Measured 2026-08-07 (all on this corpus, 3B, colocate)

**Blocker 1 does not exist.** `JsonlLogger` fires correctly:
`[step 5] reward=0.330 reward_std=0.441 ...` printed and
`out/grpo-logcheck/metrics.jsonl` written. The earlier smoke test simply never
reached `logging_steps=5`. No code change was needed.

**bf16 beats 4-bit QLoRA by 1.5x** — the suspicion in 3.2 was right:

| config | s/it (= 1 prompt) |
|---|---|
| 4-bit QLoRA + grad checkpointing | 47.8 |
| **bf16 + grad checkpointing** | **32.7** |
| bf16, no grad checkpointing | OOM |

bf16 needs `--no-quant --vllm-sleep --vllm-mem 0.45`: policy and vLLM each hold
a bf16 copy (12.4GB of 16GB) before activations. **Gradient checkpointing must
stay on** — removing it OOMs, and at lower `--vllm-mem` vLLM gets no cache blocks.

**`--generation-batch-size 128` is 1.8x SLOWER, not faster. Do not use it.**

| generation-batch | prompts in flight | s/prompt |
|---|---|---|
| **8** | **1** | **32.7** ← optimum |
| 32 | 4 | 49.3 |
| 128 | 16 | 59.9 |

Monotonic and inverted from section 3's conclusion. That conclusion came from
benchmarking standalone vLLM owning the whole card; sharing it at
`--vllm-mem 0.45`, 128 sequences exceed the KV cache and vLLM preempts. The
training steps slow too (43s vs 31s), so it is whole-step memory pressure, not
just generation.

**Why the premise was wrong**: steps that do *no* generation still cost ~27s, so
the backward pass is ~83% of step time. Generation was never the bottleneck —
section 3's other reading ("backward dominates at ~6.5s/completion") was the
correct one, and the five-minute generation benchmark measured a component that
barely matters in colocate. Faster training now requires cutting backward cost
(`num_generations`, completion length), not generation concurrency.

**GPU 0 and GPU 1 are equivalent** — 198.6s vs 196.3s on an identical 6-step run
(1.2%), with byte-identical rewards (0.502, 0.000), which also re-confirms the
reward path is deterministic. Device is not a variable worth controlling for.

**Launch config and cost:**

```
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 uv run python training/grpo/train.py \
  --limit 500 --batch-size 1 --grad-accum 8 --num-generations 8 \
  --generation-batch-size 8 --max-completion-tokens 1024 \
  --vllm-colocate --no-quant --vllm-sleep --vllm-mem 0.45 \
  --out out/grpo-reviser
```

At 32.7 s/prompt: full epoch (1,331) = **~12.1h**; `--limit 500` = **~4.5h**.

### 3b. What CSC-SQL actually does (paper re-read 2026-08-07)

Appendix B + §2. Ours matches on reward (`R_EX + 0.1*R_Format`, verified by gold
scoring 1.1), corpus construction (top-2 voted groups + their executed rows off
BIRD-**train**), top-k group size 2 (their Table 5 measures 2 as best), 8192/1024
length caps, cosine schedule + warmup 0.1, and 1 epoch.

Where we genuinely differ:

| | CSC-SQL | us |
|---|---|---|
| optimization | **full fine-tune** | **LoRA r=32** |
| completions/prompt | **6** | 8 (33% more compute for no reason) |
| learning rate | 3e-6 | 1e-5 (higher is right for LoRA) |
| training examples | ~4,500 est. (all of BIRD-train) | 500 of our 1,389 |
| hardware | 4 x 80GB | 1 x RTX 4070 Ti SUPER 16GB |

"Effective batch size of 12" is ambiguous: TRL counts *completions*, so with 6
generations that is **2 prompts per update — what we now run**. The other reading
(12 prompts = 72 completions) would put us 6x short. Unresolvable from the text.

**The paper reports no training time or GPU-hours anywhere** -- Table 7 is
inference cost only. Estimated hardware gap 20-40x (14-22x raw FLOPs/bandwidth,
plus our gradient checkpointing, colocated vLLM, and 2-prompt batches). Our ~4.7h
for 475 examples is ~8-15 min on their rig. Our runtime is not anomalous.

**Next run: use `--num-generations 6`** to match the paper. Cuts ~25% of compute
per prompt (~4.7h -> ~3.5h for 500). Not worth restarting a healthy run for.

**Their Table 2 is the effect size to expect** (7B generator, G=8):

| reviser | BIRD dev EX |
|---|---|
| none (plain SC) | 61.86 |
| 3B **untrained** | **59.71** -- worse than no reviser at all |
| 3B GRPO-trained | **63.86** |
| 7B GRPO-trained | 63.93 |

So (a) an untrained reviser is a *handicap*, which our `devfull_csc` baseline
carries, and (b) a trained 3B matches a trained 7B. Expect ~+4 points.

Appendix E shows what the trained reviser learns: it sides with the *minority*
group when the evidence supports it (case 82), and diagnoses missing GROUP BY
from duplicate rows in the returned output to emit a query neither candidate
produced (case 232). Not reranking -- diagnosis from executed rows.

### 3 (superseded). Fine-tuning: works, but two things block a real run

The pipeline is **not broken**. The smoke test produced genuine learning signal:

```
reward 0.379   reward_std 0.347   frac_reward_zero_std 0.333
completions/mean_length 524   clipped_ratio 0   loss -0.149
```

Real reward, real variance, nothing truncated. What blocks it is throughput and
visibility.

### BLOCKER 1 — no metrics visibility (fix this first)

The `JsonlLogger` callback in `train.py` **does not fire**. Confirmed: no
`metrics.jsonl` is written and no `[step N] ...` line is printed, even past
step 8 with `logging_steps=5`.

With `save_steps=100` (first checkpoint ~2h in at current speed), a long run is
hours of flying blind — no way to tell learning from silent collapse. Do not
start a long run until a reward number appears on screen.

Suspects, in order: TRL replacing the callback list; `report_to=[]` suppressing
`on_log` entirely; the callback firing on a different event. Cheap check — run
20 steps on `--limit 32` and watch for output.

### BLOCKER 2 — 17 hours per epoch

**Measured** (raw vLLM, 3B, this corpus, no training in the loop):

| prompts in flight | wall | tok/s | per prompt |
|---|---|---|---|
| 1 × 8 gens | 27.2s | 175 | **27.2s** |
| 4 × 8 gens | 35.4s | 500 | 8.8s |
| 16 × 8 gens | 47.0s | 1506 | **2.9s** |

`per_device_train_batch_size=1` with `num_generations=8` generates **one prompt
at a time** — about 12% of achievable throughput. `--generation-batch-size` (now
added, default 128 = 16 prompts) decouples the generation batch from the
training micro-batch.

**But that alone did not fix it.** A 16-prompt round took 881s of which
generation is only ~47s, so the **backward pass dominates at ~6.5s per
completion**. A FLOP estimate puts the floor near 2.5–3h for this workload, so
~5–6x is unaccounted for.

Leading suspect, **untested**: 4-bit QLoRA. bitsandbytes dequantizes on every
forward *and* backward, gradient checkpointing doubles the forward again, and
the LoRA must be merged into 4-bit weights for every generation round (peft
warns about exactly this: *"Unmerge lora module to 4-bit linear may get
different generations due to rounding errors"*). `--no-quant` and
`--no-grad-checkpoint` exist to test it. A 3B in bf16 is 6.2GB and should fit
alongside a small vLLM allocation.

Also known: `per_device_train_batch_size` > 2 OOMs in the backward even with
`--vllm-sleep`.

---

## 4. Tomorrow, in order

**Step 1 — make metrics visible (~30 min).**
```
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 uv run python training/grpo/train.py \
  --limit 32 --max-steps 6 --batch-size 1 --grad-accum 8 --num-generations 8 \
  --generation-batch-size 8 --max-completion-tokens 1024 \
  --vllm-colocate --out out/grpo-logcheck
```
Success = `[step N] reward=... reward_std=...` on stdout and
`out/grpo-logcheck/metrics.jsonl` on disk. Nothing else proceeds until this works.

**Step 2 — settle the backward cost (~15 min).** Same command plus
`--no-quant --no-grad-checkpoint --vllm-mem 0.22`, and compare `s/it` against
the 4-bit baseline (~46s/it at batch 1 / generation-batch 8).

**Step 3 — launch, sized to whatever step 2 gives you.**
- If bf16 gets a full epoch under ~6h, run all 1,331.
- If not, cut the job rather than optimise further: `--limit 500` at ~5h still
  produces a testable adapter, and GRPO signal usually shows early.

~~Whatever the size, keep `--generation-batch-size 128`~~ — **retracted
2026-08-07, see 3a.** It is 1.8x slower in colocate; keep the default 8. Steps 1
and 2 are also done: metrics work, and bf16 is 1.5x over 4-bit.

**Step 4 — the A/B, which is the point of all this.**

Serve the 7B writer and the trained 3B reviser separately, then run full dev with
`--reviser-url` pointing at the 3B. Compare against `eval/results/devfull_csc/`
(same config, untrained reviser) with **paired McNemar over all 1,534
questions**.

This is the first properly powered comparison the project will have run. Every
previous claim died on sample size — SFT at p=0.096, CSC at p=0.18. Full dev now
costs ~1.4h per arm, and there are 14 points of headroom.

`pre_revision_sql` is now recorded per question, so "revision changed the answer"
can be split into fixes and regressions. Without that the A/B gives a score
difference with no explanation.

---

## 5. Environment gotchas that cost time today

- **`VLLM_USE_FLASHINFER_SAMPLER=0` is required.** No `nvcc` on this box, so
  FlashInfer's JIT sampler fails engine init with
  `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`.
- **No `os.fork` in the reward path.** Python 3.12 refuses to fork from a
  threaded process holding file locks. SQL execution uses sqlite's progress
  handler for timeouts instead — the same mechanism `SQLiteExecutor` uses, and
  the only thing that can cancel a blocking sqlite call from another thread.
- **TRL 1.9 API**: no `max_prompt_length` on `GRPOConfig` (so the corpus filter
  is the *only* bound on sequence length); `quantization_config` goes on the
  trainer, not `model_init_kwargs`; `generation_batch_size` must be divisible by
  both `num_generations` and the global train batch.
- **`per_device_train_batch_size` counts completions, not prompts.** With
  `num_generations=8`, batch=1 × grad_accum=8 is *one prompt* per optimizer step.
  This is what made a 1,264-step epoch instead of the 166 I first assumed.
- **Two-GPU server mode fails** with
  `this nccl communicator is created to work on cuda, but the input tensor is on
  cuda:0` when `CUDA_VISIBLE_DEVICES` masks the trainer's device. Colocate mode
  avoids it. Fixing this properly would let generation and training overlap on
  separate cards — the biggest structural win still on the table.
- **Long BIRD-train schemas**: `works_cycles` is 25,696 tokens and fits no
  context; the corpus builder skips it. 58 corpus rows (4%) exceed the 8,192
  prompt-token filter and are dropped at train time.

---

## 6. Process note worth keeping

The generation benchmark that exposed the real bottleneck took **five minutes**
and was run *after* a 17-hour job had already been launched and killed. Measure
achievable throughput before committing to a long run, not after.
