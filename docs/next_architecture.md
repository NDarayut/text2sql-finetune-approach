# Target architecture after the format ablation

Written 2026-08-05, immediately after the 2x2 ablation. Everything here is
grounded in a measurement on the stratified 88; where it is not, it says so.

## What the ablation established

All arms: `writer-base` (no SFT adapter), full schema, greedy, **no pipeline** —
no orchestrator, no EXPLORE, no repair, no retry.

| Arm | Schema | Output | EX | Executes |
|---|---|---|---|---|
| A | bullet list | JSON | 33.0% | 77% |
| B | **DDL** | JSON | 37.5% | 75% |
| C | bullet list | **`<think>`** | 37.5% | 74% |
| D | **DDL** | **`<think>`** | **40.9%** | **83%** |
| — | our full pipeline (7.3 calls/q) | | 40.9% | — |

**The two factors are independent and additive.** DDL is worth +4.5 with JSON
output and +3.4 with reasoning; reasoning is worth +4.5 with the bullet list and
+3.4 with DDL. Interaction term: −1.1%, i.e. zero within noise. Each can be
adopted alone for roughly half the gain.

**Our entire pipeline buys the same +7.9 points as the prompt format, at 7.3 LLM
calls per question instead of 1.** That is the central finding. Phases 3–5 were
not wasted effort in the sense of producing nothing — they produced +7.9 — but
every point of it is available from a prompt change.

### The complementarity finding

Configurations that tie in aggregate disagree heavily per question:

| pair | both | only first | only second | union |
|---|---|---|---|---|
| D vs pipeline | 24 | 12 | 12 | 48/88 = **54.5%** |
| A vs D | 22 | 7 | 14 | 43/88 = 48.9% |
| all five configs | | | | 54/88 = **61.4%** |

Two systems scoring 40.9% each, sharing only 24 of their 36 correct answers, are
not two implementations of the same capability. **Prompt format is a stronger
source of candidate diversity than temperature is.** Phase 4 measured temperature
diversity as near-useless (23/42 unanimous at T=0.6; pass@8 = greedy on the
11-question smoke test), while format diversity is 12-vs-12 disjoint. This
inverts CSC-SQL's assumption and is the most actionable thing the ablation
produced.

Caveat, stated plainly: union figures are oracle ceilings. `n_lost_to_selection`
has been 0 across five runs, so our selection logic has never lost a point — but
it has also never been offered two genuinely different candidate sources. Whether
any of the 13.6-point union gap is harvestable is unmeasured.

## Target architecture

```
  question + evidence
          |
  [1] schema rendering ......... DDL: types, PK, FK, descriptions,
          |                      bounded-scan distinct values
          |                      (full schema when it fits the context)
          |
  [2] schema linking ........... CONDITIONAL -- only when the DDL exceeds a
          |                      token budget. Retrieval + deterministic
          |                      PK/FK injection, not the H-V loop.
          |
  [3] writer ................... <think> reasoning -> <answer> SQL, 1 call
          |
  [4] deterministic repair ..... identifier resolution, quoting, literal fixes
          |                      (mechanism, not judgement)
          |
  [5] execute + accept
```

Five stages, one LLM call. Compare to the current pipeline's five orchestrator
calls plus EXPLORE plus up to three writer rounds.

### What each decision rests on

**[1] DDL rendering — adopt.** +4.5 measured. Already implemented in
`src/writer/ddl_prompt.py`. `introspect()` had always collected dtypes, PKs, FKs,
descriptions and sample values; `prompts.format_schema` discarded all of it. The
model was observed quoting a `FOREIGN KEY` line as its join path — the exact
information the H-V loop and deterministic PK/FK injection existed to supply.

**[2] Schema linking — demote to a scaling mechanism, do not delete.** All 11
BIRD-dev databases fit in 16k context (max 7,988 tokens for
`european_football_2`), so on this benchmark linking buys nothing and full schema
is strictly better. But Spider 2.0-Snow's enterprise schemas will not fit, and
that is the project's stated third benchmark. The honest role for schema linking
is **making large schemas fit**, not improving accuracy — a claim it has failed
to support in every measurement since Phase 3. Retrieval + PK/FK injection
(`retrieval_only_schema`, already built) is the cheap form; the H-V loop is not.

**[3] Reasoning output — adopt.** +4.5 measured, independent of [1]. Also the
best execute rate of any arm (83% vs 74–77%), so reasoning improves
well-formedness, not just semantics. Costs longer generations (~500 tokens vs
~80) and looser parsing; `parse_think_answer` falls back through code fences and
bare SELECT because a 7B drops closing tags.

**[4] Deterministic repair — keep, re-measure.** Every intervention that has
worked on this project replaced a model judgement with a mechanism, and this is
one. But it was measured against the bullet-list format; hallucinated identifiers
should be rarer when the model can read real DDL. Expect its value to shrink;
verify rather than assume.

**[5] What is removed**

- **H-V loop** (69% of pipeline compute) — never beat a plain schema in any
  measurement, and DDL now supplies its main output directly.
- **REFINE / retry loop** — 0% conversion measured three separate times,
  including post-SFT and post-prompt-fix.
- **CONFIRM** — already default-off; scored an identical set of 14 questions with
  and without, at 21% more calls.
- **SFT adapter** — trained on the bullet+JSON format this architecture drops.
  Carrying it onto a DDL prompt is a train/serve mismatch. Retrain on the new
  format or drop; do not carry forward untested.
- **EXPLORE** — undecided. DDL now embeds example values, which may subsume its
  purpose. One ablation settles it.

## Implementation status (code written, nothing re-measured)

| Component | File | State |
|---|---|---|
| DDL rendering + `<think>` prompt + parser | `src/writer/ddl_prompt.py` | done |
| Context-budget schema fitting | `src/writer/schema_budget.py` | done |
| 1-call writer | `src/writer/ddl_writer.py::run_ddl_writer` | done |
| Format ensemble | `src/writer/ddl_writer.py::run_format_ensemble` | done, **unmeasured** |
| Result-signature voting | `src/writer/ddl_writer.py::_pick_by_vote` | done |
| `writer_mode` switch | `src/pipeline.py` | done, defaults to `"ddl"` |
| `--writer-mode` / `--token-budget` / `--temperature` | `scripts/run_stratified.py` | done |
| Table-only hallucination repair | `src/repair/hallucination.py` | done (see below) |
| Result-group dataclass + `group_by_result` | `src/writer/ddl_writer.py` | done |
| CSC-SQL inference (sample → group → merge-revise → vote) | `src/writer/csc.py` | done, **unmeasured** |
| Full BIRD-dev benchmark, resumable | `scripts/run_bird_dev.py` | done, not yet run |

`writer_mode="legacy"` preserves the full APEX-SQL loop so every prior
measurement stays reproducible; nothing was deleted.

### Two defects found while building this

**`_result_signature` crashed on NULLs.** It sorted result rows to form a
multiset key, which raises `TypeError: '<' not supported between instances of
'str' and 'NoneType'` whenever a column mixes NULL with text — any LEFT JOIN,
any sparse column. It survived the 42-question self-consistency run by luck.
Now a `frozenset` of `(row, count)` pairs: the same multiset equality, and it
never compares two rows.

**Table-only hallucinations were invisible to repair.**
`find_hallucinations` works from `extract_referenced_tables_columns`, which
yields (table, column) *pairs* — so `SELECT * FROM members` produced an empty
reference set and passed through unrepaired, even though `resolve_table`
resolves `members → member` confidently. `autofix_hallucinations` now runs a
table-only pass first, which also means the pair loop sees corrected table
names when resolving columns. Verified against aliases, JOINs, already-correct
SQL, and unresolvable names; valid multi-table SQL still passes through
untouched.

Both were latent in code the previous architecture depended on. Neither was
caused by this refactor.

### Deliberate design choices worth recording

**Budget check measures the real prompt, not an approximation.**
`fit_schema_to_budget` takes the caller's renderer as a callback, so the token
count is of the exact DDL text the writer will receive.

**Over-budget with no retriever hands over the full schema anyway**, and says so
in the trace. A silently truncated schema missing the gold table is a worse
failure than an overlong prompt, which at least fails loudly at the server.

**The ensemble's tie-break is a prior, not a measurement.** With two candidates
that disagree, both have one vote; the DDL query wins because it is the stronger
arm standalone (40.9% vs 33.0%). That is the first thing to check if the
ensemble underperforms.

**Self-consistency defaults to n=1.** The machinery is wired, but whether
sampling has headroom at the new baseline is unmeasured, and the one measurement
we have said it does not.

## CSC-SQL, implemented (everything except GRPO)

`src/writer/csc.py`, selected with `--writer-mode csc`. Three stages, the
paper's defaults (N=8, M=8, top-2 groups, T=0.8):

1. Sample N candidates in one vLLM request, repair each, execute, group by
   result signature.
2. **If all samples agree, return immediately** — the paper skips revision when
   candidates are consistent, and with no second group revision could only
   introduce error.
   Otherwise take the top two groups and send both SQLs **with the rows each
   returned** to a merge-revision call producing M candidates.
3. Vote over the M revisions; return the winner.

Two LLM requests total, not N+M round trips — vLLM samples n sequences from one
shared prefill.

### Why this is worth running despite REFINE's 0%

REFINE asks *"here is your wrong SQL, fix it"*: the input is the model's opinion
of its own output, which at 7B carries no information — measured at 0%
conversion three separate times. Merge revision asks *"here are two different
answers and the rows each actually returned, which is right?"*: the input is
external, deterministic evidence, and the task is discrimination, not
self-assessment. Different mechanism, so the REFINE result does not predict it.

### What it is gated on, stated up front

- **Diversity.** The paper's own Limitations section says CSC needs it. If every
  sample lands in one group, stage 2 never runs and `csc` degenerates to `ddl`.
  Our one measurement (n=3, T=0.6, old pipeline) said diversity is low; the
  `csc:unanimous:skipped_revision` trace tag counts exactly how often that
  happens, so the run reports its own applicability.
- **The reviser is untrained.** Their Table 2 shows an *untrained* merge-revision
  model often degrades results; most of their gain comes from GRPO-training it.
  **Expect ~+2 points at 7B from the inference-only version, not the headline
  71.72%.**

### Failure paths, all explicit

| situation | behaviour | trace tag |
|---|---|---|
| all samples agree | return top group, 1 call | `csc:unanimous:skipped_revision` |
| revisions unparseable | keep pre-revision leader | `csc:revision_unparseable:fell_back_to_top1` |
| revisions all fail to execute | keep pre-revision leader | `csc:revisions_unexecutable:kept_top1` |
| nothing executes at all | return first parsed candidate | `csc:no_executable_candidate` |
| revision changes the answer | return revision | `csc:revised:M/N:changed_answer` |

Revision can never replace a working query with a broken one. All six paths
verified against a stub client.

## Benchmarking on full BIRD dev

`scripts/run_bird_dev.py` — the run that makes our numbers comparable to
published ones. Everything measured so far has been the stratified 88, a
screening slice: it says whether a change helps, not where we stand.

**Resumable**, because a full-dev run is hours long and losing it at question
1,200 would cost more than the measurement is worth. Predictions append as they
complete; re-invoking the same `--run-name` skips finished qids. A truncated
final line from a killed run is dropped rather than fatal. A per-question
exception is recorded and stepped over rather than ending the run.

Reports EX, oracle EX, lost-to-selection, execute rate, calls, latency, and
breakdowns by difficulty and by database, against the published reference points.

Extrapolated cost from ~4 q/min on the 88:

| mode | requests/q | full dev (1,534) |
|---|---|---|
| `ddl` | 1 | ~6–7 h |
| `ensemble` | 2 | ~11 h |
| `csc` | 2 (8+8 sequences) | considerably longer — use `--limit` |
| `legacy` | 7.3 calls | ~30 h, not recommended |

**Recommended order:** `ddl` on full dev first — it is the new default, the
cheapest, and it alone answers the question that blocks everything else
(is our stratified 88 simply hard?). Then `csc` and `ensemble` on `--limit 400`,
which separates configurations differing by more than ~4 points at a third of
the cost.

## Ordered next steps

1. **Full BIRD dev, `--writer-mode ddl`.** ~6–7 hours, resumable.
   `uv run python scripts/run_bird_dev.py --writer-mode ddl --run-name devfull_ddl`
   *The highest-value measurement remaining.* Until it runs we cannot tell
   whether 40.9% means "our stack is 20 points down" or "our stratified 88 is 20
   points harder than dev average", and those imply opposite responses.
   Everything below is contingent on it.

   Run it with `--writer-model writer-base` first: the SFT adapter was trained on
   the bullet+JSON format this architecture drops, so the base weights are the
   honest reference for the new path.

2. **`--writer-mode csc --limit 400`.** Reports how often revision even
   triggered (`csc:unanimous:skipped_revision`), which is the diversity
   measurement and the gate on GRPO, obtained as a side effect of running the
   method rather than as a separate experiment.

3. **`--writer-mode ensemble --limit 400`** — the format-diversity idea, which is
   ours rather than the paper's.

4. **EXPLORE and repair ablations** — does data profiling still pay once the
   schema carries example values, and does identifier repair still fire once the
   model reads real DDL? Both expected to shrink; verify rather than assume.

5. **Adapter decision** — retrain on DDL+reasoning, or drop. Contingent on (1).

6. **GRPO** — only if (2) shows the samples disagree usefully. It is the paper's
   largest single gain and the one component not implemented, but it is also
   days of work and it needs within-group reward variance to produce any
   gradient at all.

## What this does not claim

- That 61.4% is reachable. It is an oracle union across five configs.
- That the 21-point gap against the paper is explained. Step 1 tests that.
- That APEX-SQL was a mistake to implement. It produced +7.9 points and, more
  usefully, the instrumentation (oracle-over-candidates, stage traces, stratified
  sampling) that made every finding here measurable. What it did not do is beat a
  well-formatted prompt.
