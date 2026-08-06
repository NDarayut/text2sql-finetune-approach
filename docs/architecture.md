# The system

One path, one or two LLM calls per question. This document is the single source
of truth for what runs. `docs/experiments.md` records how it got here and what each
removed component measured; `docs/papers_summary.md` records what was originally
borrowed from each paper.

Consolidated 2026-08-06. The previous version of this file described the
three-paper design (APEX-SQL orchestrator + Enterprise pipeline shape +
LitE-SQL-trained writer). Most of that is no longer in the code — see "What was
removed". `git show pre-consolidation` has the tree that had it.

## Per question

```
  question + evidence
        |
  [1] introspect ........... tables, columns, dtypes, PK/FK, BIRD column
        |                    descriptions. Cached per database.
        |                    src/execution/schema_introspection.py
        |
  [2] fit to budget ........ render the full DDL, count tokens against a
        |                    10,000-token budget. Fits -> hand over everything.
        |                    Over -> narrow by embedding retrieval + deterministic
        |                    PK/FK injection. src/writer/schema_budget.py
        |
  [3] render DDL ........... CREATE TABLE with dtypes, PRIMARY KEY, FOREIGN KEY,
        |                    descriptions as comments (<=200 chars), <=3 distinct
        |                    sample values per column from a bounded 50k-row scan.
        |                    Cached per database. src/writer/ddl_prompt.py
        |
  [4] generate ............. CSC-SQL corrective self-consistency:
        |                    sample N=8 at T=0.8 -> repair each -> group by
        |                    executed result -> agree? return it (1 call).
        |                    Disagree? hand the top 2 groups, each with the rows
        |                    it returned, to a merge-revision call producing M=8
        |                    candidates, then vote (2 calls).
        |                    src/writer/ddl_writer.py::run_ddl_writer
        |
  [5] repair ............... deterministic, in place: requote misquoted
        |                    identifiers, resolve hallucinated table/column names,
        |                    fix backticked literals. Unambiguous matches only.
        |                    Runs on every sample BEFORE grouping -- otherwise a
        |                    repairable query counts as non-executing and loses
        |                    its vote. src/repair/hallucination.py
        |
  [6] execute + accept
```

Entry point: `src/pipeline.py::make_predict_fn` — no modes; every parameter is a
tuning constant, and none of them switch between architectures.

**Backbone**: Qwen2.5-Coder-7B-Instruct-AWQ served by vLLM on GPU 1, port 8000
(`scripts/serve_writer.sh`). `--writer-model writer` = SFT adapter,
`writer-base` = raw instruct weights. The orchestrator model is no longer
served or needed, which frees GPU 0.

## Where it stands

**40.9% BIRD EX** on the stratified 88 (`writer-base`, no adapter) for the
**single-sample** form of this pipeline (`n_generate=1`) — identical to the
five-stage pipeline it replaced, at 1/7th the LLM calls.

That number is **not yet interpretable**. CSC-SQL reports 58–64% on full dev for
the same base weights. Two independent configurations of ours both landed on
exactly 40.9% on the 88, which makes "our slice is harder than dev average" the
leading hypothesis for the gap — but it is untested. `scripts/run_bird_dev.py`
is what tests it, and nothing downstream should be trusted until it runs.

CSC sampling sits on top of that and is **unmeasured on this stack**. On the
paper's own numbers for our exact backbone (Qwen2.5-Coder-7B-Instruct, no GRPO)
it is worth +2.10 at N=8 and +4.25 at N=64 over plain self-consistency. It is
gated on sampling diversity — if every sample lands in one group, revision never
fires and this is exactly the single-call system at 8x the compute. The
`csc:unanimous:skipped_revision` trace tag counts how often that happens, so the
system reports its own applicability rather than needing a separate experiment.

## Design rule

Every intervention that has worked on this project replaced a model judgement
with a mechanism: deterministic PK/FK injection, regex identifier repair,
removing the EXPLORE opt-out, rendering real DDL. Every intervention that asked
the 7B for a judgement about its own output measured at or near zero. Stages 2,
3 and 5 are all mechanism. Stage 4 is the only judgement call left in the system.

## What was removed, and what retired it

| Removed | Measurement |
|---|---|
| H-V orchestrator (5 stages) | 69% of pipeline compute; never beat handing over a plain schema. Its main output — the FK join graph — is now stated outright by the DDL. |
| REFINE / retry loop | 0% conversion, three separate times (base, post-prompt-fix, post-SFT). `repeated_prior_sql` fired 26×: shown its own rejected query and told not to repeat, the model repeats. |
| CONFIRM | Identical set of 14 questions correct with and without, at 21% more calls and 38% more latency. |
| EXPLORE | Was optional and therefore dead (7B took the opt-out 44/44); forced, worth +1. DDL now carries example values, which plausibly subsumes it. |
| Plain self-consistency (vote on raw samples) | n=3 at T=0.6 scored *below* single-shot; 23 of 42 questions unanimous 3/3 with only 7 correct. Majority voting alone assumes independent random errors, which does not hold here. CSC's merge-revision is a different mechanism — it feeds two *result sets* to a discrimination call rather than counting votes — which is why sampling is back in stage 4 while plain SC is not. |
| Recall safety net | Raised recall, lowered EX at every width (16% @k=15, 12% @k=40). |
| Three schema-selection modes | Collapsed into one budget test. All 11 BIRD-dev databases fit (max 7,988 tok), so narrowing could only lose information. |

Schema linking survives only as `src/schema_index/linking.py`, called when a
schema exceeds the budget. Its role is **fit, not accuracy** — it never earned
the latter in any measurement since Phase 3. On BIRD it never fires; on Spider
2.0-Snow, whose enterprise schemas fit no context, it always will.

## Not the system

`scripts/experiments/` holds unmeasured hypotheses, deliberately outside `src/`
so they cannot quietly become modes:

- `format_ensemble.py` — generate under both DDL and the retired bullet/JSON
  format and vote. Targets the 12-vs-12 disjointness between two configs that
  tie at 36/88, union 54.5%. This one is ours, not a paper's.
- `bullet_format.py` — the retired bullet-list prompt, kept only because
  `format_ensemble` needs a second format to ensemble against.

It gets promoted into the writer if it measures well, or deleted if it does not.
It is not reachable from `src/pipeline.py`. (CSC-SQL lived here until it was
promoted into stage 4 on 2026-08-06.)

## What GRPO would add, and why it is not planned

CSC-SQL post-trains both the generator and the merge-reviser with GRPO. We
implement everything except that. The paper's own numbers argue it is a bad
trade for us: on Qwen2.5-Coder-7B-Instruct, GRPO is worth +2.68 at N=8 but only
**+0.49 at N=64** — *"as the sample size n increases, the benefits of GRPO
training diminish."* Untrained CSC@64 (68.70) even beats GRPO-trained SC@64
(66.15). Buying samples is cheaper than buying training on this hardware, where
GRPO would mean co-resident policy, reference and rollout generation across two
16GB cards.

The caveat from their Table 2: with an *untrained* reviser, M=1 degrades results
(59.65 vs SC 61.86) while M=4 recovers them (63.95). Our M defaults to 8. Do not
lower it below 4.

## Repository layout

```
src/
  pipeline.py                the system, one path
  execution/                 SQLite/Snowflake adapters, schema introspection,
                             BIRD column descriptions
  llm/client.py              vLLM OpenAI-compatible HTTP client
  schema_index/
    embedding_index.py       Chroma + bge-small-en-v1.5
    linking.py               retrieval + PK/FK injection (budget overflow only)
  writer/
    ddl_prompt.py            DDL rendering, <think>/<answer> prompt and parser
    schema_budget.py         fit-or-narrow decision
    ddl_writer.py            the one call, plus deterministic repair wiring
    types.py                 WriterResult
  repair/hallucination.py    identifier repair primitives
eval/                        harness: loaders, scoring, runner
scripts/
  run_bird_dev.py            full 1,534-question dev benchmark, resumable
  run_stratified.py          88-question screening slice
  serve_writer.sh            vLLM, GPU 1, port 8000
  experiments/               unmeasured hypotheses (see above)
training/sft/                QLoRA corpus builder + trainer, keyword guidance
dashboard/app.py             Streamlit run browser
```
