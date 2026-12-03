# Text-to-SQL system — project state

A writer+reviser pipeline for BIRD, Spider 1.0, and Spider 2.0 (Lite local
subset + Snow), built by combining APEX-SQL / Text2SQL-for-Enterprise /
LitE-SQL (see `README.md` and `docs/architecture.md` for the design; this file
is the fast-orientation summary for picking work back up).

**Branch**: `fix/refine-loop-and-oracle-instrumentation` (not `main`). Several
scripts/files are uncommitted on this branch — check `git status` before
assuming a script exists elsewhere; some were restored from the orphan
`public-release` branch mid-session (e.g. `scripts/serve_reviser_sft.sh`).

## The pipeline, in one line

Writer (**Snowflake/Arctic-Text2SQL-R1-7B**, FP8, since Dec 2026; previously
our own Qwen2.5-Coder-7B-Instruct AWQ + SFT) generates 8 candidate SQLs against
a rendered DDL schema; candidates are grouped by executed result and a reviser
(Qwen2.5-Coder-3B-Instruct + LoRA) merges/picks between the top two groups.
Both served via vLLM as `arctic` / `reviser`, talked to through
`src/llm/client.py`.

Serving (default stack, matches the runners' defaults so they need no flags):
```bash
sudo nvidia-smi -i 1 -pl 200          # GPU1 spikes past 80C at its stock 285 W
BENCH=bird scripts/serve_stack.sh     # Arctic GPU0:8000 + out/sft-reviser GPU1:8001
BENCH=spider1 scripts/serve_stack.sh  # ... with out/sft-reviser-combined
uv run python scripts/run_bird_dev.py --run-name <name>
```
Individual servers: `scripts/serve_arctic.sh`, `ADAPTER=out/<dir> GPU=1
scripts/serve_reviser_sft.sh`. The old writer scripts (`serve_writer*.sh`)
hardcode GPUs/ports and are only needed to reproduce pre-Arctic runs (pass
`--writer-model writer --max-tokens 1024` to the runners for those).

### Speed defaults (Dec 2026) and why

| setting | value | evidence |
|---|---|---|
| writer `max_tokens` | 1536 (reviser stays 1024) | Arctic's answers avg ~485 tok; >4K outputs are repetition loops with no `<answer>` that held the batch for minutes |
| vLLM | CUDA graphs (`EAGER=1` to disable) | ~1.6x on top of the token cap |
| `--workers` | 16 | GPU not saturated at 8 |
| exec memo | identical candidate SQL executed once | free |
| adaptive sampling (`--adaptive-k`) | **off** | simulated -28% samples, but the second round adds latency; measured slower at 8 and 16 workers |
| n-gram spec decoding (`SPEC=ngram`) | **off** | 22.7% acceptance, half the throughput under load |

First 200 BIRD q: 8.9 -> 28.4 q/min (3.2x). Full runs vs eager/4096/8 workers:
BIRD 59.32% -> 59.91% (90 fixed / 81 broken, McNemar p=0.54), 118 -> 44 min;
Spider2-Lite 20/135 -> 20/135 (6/6), 36 -> 17 min.
Spider1 official test-suite 79.9% -> 78.2% (36 fixed / 53 broken, p=0.089,
paired per question via eval/vendor/exec_eval.eval_exec_match); in-loop
82.8 -> 82.4 (22/26, p=0.67). Not the token cap: 3/1,034 questions had a
sample without <answer> in both runs. Spider1 run-to-run sigma is unmeasured.

GPU1 heat: with the 200 W cap and 16 workers the reviser GPU still touched
81C once; 4 workers stayed <=76C. Public repo: github.com/netra-ai-lab/
Netra-Text2SQL a0cfdbf carries this config (README, figures, results/). Ladder:
`scripts/experiments/speed_ladder.sh`; GPU temperature guard (software,
insufficient on its own -- peaked 88C): `scripts/gpu_temp_guard.sh`.

## Current best results (as of 20 Aug 2026)

Full leaderboard, kept up to date, with panel notes explaining every number:
**https://claude.ai/code/artifact/6338081f-36fe-4efd-a2e6-685f80f5b628**

| Benchmark | Best system | EX |
|---|---|---|
| BIRD dev (1,534 q) | writer + reviser SFT'd on **BIRD-train only** | 56.1% (challenging 45.5%) |
| Spider1 dev (1,034 q, official test-suite) | writer + reviser SFT'd on **BIRD+Spider1 combined** | 76.2% exec / 43.1% exact-match |
| Spider2-Lite local subset (135 q) | writer + reviser SFT'd on BIRD-train only | 5.93% official EX (oracle 12.6%) |

**No single reviser wins everywhere** — BIRD-only reviser is best on BIRD,
BIRD+Spider1-combined reviser is best on Spider1, trade-off is real and
described in the leaderboard's panel notes.

## Latest experiment (21 Aug) — top_k_groups 2 -> 3: NULL RESULT

Raised `DEFAULT_TOP_K_GROUPS` (now `--top-k-groups` on `run_bird_dev.py`) from
2 to 3 and ran full BIRD dev, plus **a fresh k=2 control in the same session**.

| run | k | EX | oracle | lost-to-selection |
|---|---|---|---|---|
| `reviser_ab_sft` (stored, earlier session) | 2 | 56.13% | 71.06% | 229 |
| `topk2_control` (fresh) | 2 | **54.76%** | 71.38% | 255 |
| `topk3_full` | 3 | 54.43% | 68.64% | 218 |

vs the fresh control: **-0.33pp overall** (115 fixed / 120 broken, McNemar
p=0.79); affected population (>=3 groups, n=572) -1.2pp, p=0.59. Null.

**BIRD dev run-to-run sigma is ~1.4pp.** Two identical-config runs differed by
1.37pp. This is the most reusable finding here: several existing leaderboard
deltas are smaller than this, so *single-run comparisons cannot resolve
differences under ~2pp*. Always run a same-session control before attributing
a 1-2pp delta to an intervention.

**Methodological trap, cost me a wrong interim conclusion.** I first compared
k=3 against the *stored* 56.13% run and read -1.7pp as a real effect, arguing
the byte-identical (<=2-group) "noise floor" was ~0 so the loss had to be
attributable to top_k. That reasoning is invalid: the <=2-group population is
intrinsically low-variance (54% of it is unanimous — one result group, so
revision never fires and there is nothing to be stochastic about), so its
noise floor badly understates variance on exactly the multi-group questions
where top_k acts. A noise floor measured on an unaffected population does not
bound variance on the affected one.

**Two real effects that cancel** — worth carrying forward:

- k=3 *does* reach answers that were unreachable: lost-to-selection 255 -> 218.
- k=3 *also* degrades revision quality: oracle EX 71.38% -> 68.64% against the
  same fresh control. Oracle is computed over `candidate_sqls`, which has
  revisions appended, so the reviser writes **worse SQL** when shown a third
  candidate — not merely mis-picks among three.

Read: the mechanism works, the adapter cannot absorb it. The reviser LoRA was
SFT'd exclusively on two-candidate prompts, so a third block is out of
distribution. The ~128-question upside population is still real; reaching it
needs a reviser trained on **mixed 2- and 3-candidate prompts** — a training
run, not an eval run. Do not re-run the eval-only version of this.

Precondition check that made this experiment worth running (free, from stored
`stage_trace` group counts — no GPU):

| population | has >=3 groups |
|---|---|
| lost to selection (229) | 128 (55.9%) |
| currently correct (861) | 154 (17.9%) |

Risk:upside 1.20:1, vs 3.3:1 for teacher distillation. Correct answers are
disproportionately unanimous and so never reach revision to be broken. This
kind of precondition check costs minutes and should precede any GPU spend.

Tooling added: `--top-k-groups` on `run_bird_dev.py` (recorded into
`summary.json`); `merge_revision_prompt` prose is now count-aware (it
previously hardcoded "Two different SQL queries" / "if both are wrong" while
rendering candidate blocks in a loop — at k=3 the model got three candidates
under text insisting there were two). The n=2 rendering is verified
byte-identical to the pre-change version, so older runs stay comparable.
`scripts/experiments/compare_topk.py` does the paired McNemar comparison.

## Latest experiment (20 Aug) — teacher-distillation ceiling: NO-GO

Before spending GPU time distilling reasoning traces from a frontier teacher
into the reviser, measured whether a frontier model can even do the selection.
`scripts/experiments/teacher_replay.py` replays the cases the reviser lost,
constructing a two-candidate discrimination task from stored `candidate_sqls`
and scoring the teacher's pick by execution.

Result on `deepseek-v4-flash:preview` (BIRD dev, `eval/results/teacher_replay_stage2`):

| | measured |
|---|---|
| Recovery on lost cases | 33/60 = **55.0%** [42.5%, 66.9%] |
| Breakage on working cases | 13/48 = **27.1%** [16.6%, 41.0%] |
| Projected net BIRD EX | **−5.48pp** |

**The control arm is the whole finding.** Recovery alone reads as "+9.6pp, go
build it". But the working population (826) is 3.3x the lost population (254),
so breakage must stay under **16.9%** just to break even at 55% recovery — and
measured breakage's CI *lower bound* is 16.6%. Never measure recovery without
measuring breakage on the same run; a lift number alone is meaningless here.

Two things worth carrying forward:

- **Selection is NOT information-limited.** 55% of the lost accuracy is
  recoverable from the prompt the reviser already gets. The dead end I expected
  (the prompt lacks the information) did not happen.
- **The problem is uniform re-judging.** A model applying judgement to every
  disagreement fixes some cases and destroys others at a similar rate. The
  teacher isn't better at discrimination, just differently biased — it still
  favours the vote leader (70.6% recovery when the correct answer is Candidate
  1 vs 48.8% when it's Candidate 2). Of 13 breakages, 8 were mis-selection and
  5 were the teacher *rewriting* a working query into a broken one (25% of
  control cases got rewritten; 42% of those rewrites broke it).

So the lever is **gating or widening what revision sees**, not making the judge
smarter — a mechanism change, consistent with the principle below.

### Where the 254 lost cases actually go (measured, n=120 sample)

Grouping each lost question's candidates by executed result and finding the
correct group's rank by vote:

| correct answer's result group | share of lost cases |
|---|---|
| inside the top-2 **shown** to the reviser | **68%** (~173 questions) |
| group 3+ — **never shown** (`DEFAULT_TOP_K_GROUPS = 2`) | 32% (~81 questions) |

Two distinct problems, and they need different fixes:

- **32% are unreachable by construction.** `src/writer/ddl_writer.py:59`
  `DEFAULT_TOP_K_GROUPS = 2` means the merge prompt only ever shows the top two
  result groups. No judge — distilled, RL'd or frontier — can pick an answer it
  is not shown. Cheapest test in the whole project: raise it to 3-4 and run
  BIRD dev. One eval run, no training, no API spend. Ceiling is ~+5.3pp, and
  real gain will be less since extra candidates may also confuse currently
  working cases.
- **68% are genuine mis-selection**, where the teacher measured 55% recovery
  against 27% breakage — i.e. not solvable by swapping in a better judge.

**Trap that nearly caused a false claim:** `oracle_rank` in `predictions.jsonl`
indexes *SQL positions* in `candidate_sqls`, NOT result groups, and several
SQLs collapse into one group. By SQL position the split looks like 74%
never-shown; by result group — which is what the prompt actually renders — it
is 32%. Always group before reasoning about what the reviser saw.

Also note `candidate_sqls` has revisions appended back into it
(`ddl_writer.py:384-386`), so any rank computed from it is approximate.

Vote margin was tested as a gating signal and is too weak on its own: lost
cases median margin 2.0 vs 3.0 for correct ones (38% vs 60% at margin>=3).

## Earlier experiment (20 Aug) — hard-BIRD oversampling: negative result

Hypothesis: the BIRD+Spider1 combined reviser regressed BIRD's *challenging*
bucket (45.5%→40.7%) because BIRD rows were diluted 3:1 by Spider1 rows in the
combined SFT corpus. Fix tried: score every training row's `gold_sql` by
structural complexity (joins/nesting/aggregation/set-ops — rule-based, not
model-judged, per the design principle below) and triple-weight the hardest
9.5% of BIRD rows before retraining (`training/sft/oversample_hard_bird.py`).

**Result: made it worse, not better.** Challenging fell further to 38.6%.
Overall BIRD and Spider1 both stayed flat (noise-level). Diagnostic: on this
run oracle EX is 70.4% vs actual EX 53.9% — the reviser already *generates*
the right candidate most of the time, it's failing to *select* it. Reweighting
the SFT corpus is a generation-side lever and can't fix a selection-side gap.
Full writeup and numbers: leaderboard artifact above, `eval/results/
reviser_v2_full/`, `eval/results/spider1_v2_full/`.

**Recommended next step, not yet started**: pull the BIRD challenging-bucket
questions from `eval/results/reviser_v2_full/predictions.jsonl` where a
correct candidate existed but the reviser picked the wrong one
(`lost_to_selection`), and look for a mechanistic pattern (position bias,
SQL-construct confusion, etc.) before trying another training-side fix blind.

## One validated design principle

**Replace model judgement with mechanism.** Every intervention that asked the
model to judge itself (RL/GRPO reward shaping, self-critique) has failed to
show a learning signal on this project, twice. Every deterministic/mechanistic
intervention (SFT on execution-verified outcomes, rule-based complexity
scoring, deterministic identifier repair) has produced a measurable, real
effect — not always positive, but real and interpretable. Weigh new ideas
against this before spending a training run on them.

## Training recipe (SFT, both writer and reviser)

QLoRA: r=32, alpha=64, 4-bit NF4 base, `assistant_only_loss=True`, gradient
checkpointing. `training/sft/train.py --base-model <hf-id> --data <jsonl> --out
<dir> --max-seq-len <n>`. Auto-resumes from the latest `checkpoint-*` in `--out`
if one exists (`save_steps` = `--eval-steps`, default 100, `save_total_limit=2`
— only the last 2 checkpoints are kept). **Known bug, not yet fixed**:
`device_map={"": 0}` is hardcoded, always landing training on physical GPU 0
regardless of which GPU is serving inference — GPU 0 is also the physically-
connected desktop-display GPU and carries ~370-413MB permanent Xorg/
gnome-shell overhead, which caused 2 OOMs this session before this was found.
Pin training to GPU 1 with `CUDA_VISIBLE_DEVICES=1` until this is
parameterized properly.

Reviser SFT corpus: `training/sft/build_reviser_dataset.py --corpus <one or
more GRPO-style jsonl files> --out <path>`. Targets are constructed from
execution outcomes, not imitation of gold SQL text — see the module docstring
for why (SFT beat 2 rounds of GRPO with no learning signal at all).

## Eval harness

`scripts/run_bird_dev.py`, `scripts/run_spider1_dev.py`,
`scripts/run_spider2_lite_local.py` — all resumable, all accept
`--writer-model/--writer-urls` and `--reviser-model/--reviser-urls` (comma-
separated replica URLs). BIRD and Spider2-Lite's own in-loop scoring *is* the
official metric. **Spider 1.0 is not** — its official evaluator is a
test-suite scorer (`scripts/eval_spider1_official.py`, vendored
`taoyds/test-suite-sql-eval` under `eval/vendor/`) that runs predicted SQL
against ~20-30 perturbed DB instances per schema and scores materially lower
than the runner's own single-instance in-loop EX. Always re-score Spider1
through the official evaluator before treating a number as final/comparable.

Screen at 20-50 questions first to sanity-check, confirm with a full run
before drawing conclusions — full BIRD dev is ~1,534 q / ~50-70min at 8
workers, full Spider1 dev ~1,034 q / ~35-40min.

Dashboard: `streamlit run dashboard/app.py` (or see `dashboard/` for the exact
entrypoint) to browse/compare stored runs under `eval/results/`.

## More detail

- `docs/handoff.md` — narrative handoff log of in-progress/recently-finished
  work, written for whoever (human or Claude) picks this up next.
- `docs/architecture.md`, `docs/next_architecture.md` — system design.
- `docs/experiments.md` — what's been tried, including dead ends (e.g. the
  two GRPO runs with no learning signal).
- `docs/papers_summary.md` — what was borrowed/adapted/dropped from each
  source paper and why.
