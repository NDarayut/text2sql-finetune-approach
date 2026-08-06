# Experiment Log

Running record of what's been implemented, what's been run, and decisions made along the way. Update this as each phase's verification gate is passed (see `docs/architecture.md` for the phase list and gates).

## Phase 0 — Environment & data acquisition

- [x] `uv` env created (Python 3.12, chosen over 3.10 because `chromadb`'s `onnxruntime` dependency has no cp310 wheel for the pinned version)
- [x] Dependencies installed (`uv sync`) — verified `torch` (2.11.0+cu130, CUDA available), `transformers`, `vllm`, `streamlit` all import cleanly
- [x] `src/execution/sqlite_adapter.py` + `schema_introspection.py` verified against a synthetic SQLite DB (table/column listing, query execution, sample-value extraction all correct)
- [x] BIRD dev set downloaded (`scripts/download_bird.sh`) — 1,534 questions, 95 databases, 2.1GB. Script updated to auto-extract the nested `dev_databases.zip` and drop the `__MACOSX` artifact.
- [x] Spider 1.0 downloaded (`scripts/download_spider1.sh`) — 1,034 dev questions, 166 databases, 973MB
- [ ] Spider 2.0-Snow: Snowflake account provisioned, sample DBs loaded (`scripts/setup_spider2_snow.md`) — needs your Snowflake credentials, not automatable
- [x] Verify: real end-to-end runs against both BIRD and Spider 1.0 (see Phase 1 below — same verification covers both)

## Phase 1 — Eval harness

- [x] `eval/harness/types.py`, `loaders.py` (BIRD, Spider 1.0, Spider 2.0-Snow), `scoring.py` (exact + relaxed EX)
- [x] `eval/runner.py` with pluggable `predict_fn`, trivial-baseline default
- [x] Verify: end-to-end smoketest against a synthetic DB — trivial baseline (`SELECT 1`) scored 0/2 EX, an oracle predictor (gold SQL echoed back) scored 2/2 EX, confirming loading → prediction → execution → scoring → result-writing all work correctly
- [x] Verify against real data: BIRD-dev (n=20) — oracle 20/20, trivial baseline 2/20 (not a bug: 2 gold answers legitimately evaluate to a single row with value `1`, e.g. a COUNT and a rate, so `SELECT 1` coincidentally matches — confirms scoring compares actual values, not query text). Spider 1.0-dev (n=20) — oracle 20/20, trivial baseline 0/20.
- Note: Spider 2.0-Snow's relaxed-match scorer (`scoring.py::relaxed_match_ex`) is a best-effort reimplementation — replace with the upstream Spider2 repo's official scorer once cloned, per the note in that file.
- Note: `loaders.load_spider2_snow` assumes a `spider2-snow.jsonl` manifest shape that needs confirming against the actual xlang-ai/Spider2 repo layout once cloned.
- Note: Spider 2.0-Snow acquisition (Snowflake account + data loading) is the one piece of Phase 0 still open, and needs you to run through `scripts/setup_spider2_snow.md` yourself since it requires your own credentials.

## Phase 2 — Offline indexing

- [x] `src/schema_index/embedding_index.py` — column embedding index (Chroma + off-the-shelf `BAAI/bge-small-en-v1.5`, LitE-SQL's document/query templates), `example_query_index.py`, `domain_knowledge_index.py`
- [x] `src/execution/sql_analysis.py` — sqlglot-based referenced-table/column extraction, used both for retrieval verification here and (later) the repair loop's hallucination check
- [x] Verify (`src/schema_index/build_and_verify.py`): indexed 11 BIRD databases, retrieval on a 30-question random sample (top-k=25, off-the-shelf embedding model, **no fine-tuning yet**) scored **73.3% Strict Recall Rate** (all gold columns retrieved) and **91.3% mean Non-Strict Recall**. For comparison, LitE-SQL's HN-SupCon-*fine-tuned* retriever reports 96.71% SRR on full BIRD-dev at the same top-25 setting — so there's a real, expected gap to close in Phase 5. Misses were concentrated in a few patterns worth watching: PK/FK-style id columns (`driverid`, `player_api_id`), oddly-named columns (`gsoffered`, `rnp`), and columns needed for filtering that don't share vocabulary with the question (`status`, `birth_date`).
- [x] Example-query index and domain-knowledge index smoke-tested on a 200-question BIRD slice — both retrieve clearly on-topic hits (verified by inspection, not a numeric metric, since there's no "gold" example/evidence-retrieval target to score against)
- Important note recorded in `domain_knowledge_index.py`: BIRD's `evidence` field is already handed to you per-question in the benchmark payload — there's nothing to retrieve for BIRD at inference time. The domain-knowledge index is real infrastructure for Spider 2.0-Snow (which does not hand you evidence and needs its per-project docs indexed instead) and a minor few-shot-phrasing aid elsewhere, not a load-bearing BIRD component.

## Phase 3 — Orchestrator

- [x] `src/llm/client.py` — `VLLMClient`, a thin `requests`-based client against vLLM's OpenAI-compatible `/v1/chat/completions` endpoint (no `openai` SDK dependency added). `parse_json_response` strips markdown code fences before `json.loads`, since instruct models commonly wrap JSON output that way even under `json_mode`.
- [x] `src/orchestrator/{types,prompts,schema_linking}.py` — the full H-V loop: Logical Planning → Dual-Pathway Pruning (separate keep/delete LLM calls, keep wins ties) → Semantic Linking (per-table hypotheses + profiling queries, with a Phase 2 embedding-search hint) → Parallel Data Profiling (real SQL via `SQLiteExecutor`) → Global Synthesis (final table→columns map). Every JSON-producing stage retries once on a parse failure, then falls back to a permissive default (keep the table/columns) rather than an empty result.
- [x] Serving: `scripts/serve_orchestrator.sh` — vLLM on GPU 0, port 8001. Two infra findings worth keeping for Phase 4/5 (writer serving will hit the same issues):
  - The full bf16 Qwen2.5-7B-Instruct (~15.2GB weights) does not fit a 16GB card with any KV cache headroom at all — switched to the official `Qwen/Qwen2.5-7B-Instruct-AWQ` 4-bit checkpoint (~5.3GB weights), leaving ~7.6GB for KV cache at `--gpu-memory-utilization 0.85`. This is why the plan's "QLoRA/quantized-local" framing applies to *serving*, not just training, on this hardware.
  - vLLM's flashinfer sampler JIT-compiles a CUDA kernel on first use and needs a full CUDA toolkit (`nvcc`) that isn't installed (only torch's bundled CUDA runtime is) — set `VLLM_USE_FLASHINFER_SAMPLER=0` to fall back to the default sampler. `--enforce-eager` also needed (skips torch.compile/CUDA-graph autotuning, whose transient memory spike ate the freed-up headroom).
- [x] Verify (`src/orchestrator/verify.py`): ran the full H-V loop over the same 30-question BIRD sample used in Phase 2 (seed 0), reusing the SRR/NSR diagnostic.
  - **First run** (no key-column handling): **33.3% SRR / 69.4% NSR** — materially worse than Phase 2's plain embedding retrieval alone (73.3% SRR / 91.3% NSR). Inspecting the 20 misses: 17 of them were primary/foreign-key ID columns (`id`, `userid`, `player_api_id`, `bond_id`, `postid`, `atom_id`, `uuid`, `gasstationid`, ...) that the LLM stages systematically dropped — Semantic Linking and Global Synthesis both narrow toward "columns needed for SELECT" and don't reliably recognize that a join/filter key is needed even though it never appears in the output.
  - **Fix applied** (per the plan's "simplify the H-V loop" fallback, not upsizing the model): `_schema_key_columns()` reads PK/FK-ness directly from schema introspection (deterministic, no LLM judgment involved) and both `semantic_linking()` and `global_synthesis()` now union those columns into their output unconditionally, regardless of what the model itself decided to keep.
  - **Re-run, same sample**: **63.3% SRR / 87.2% NSR**, ~7.2s and 5 LLM calls/question. Remaining misses (10/30) are genuine semantic-selection gaps, not structural ones — odd/abbreviated column names (`a2`, `colour`, `forename`, `type`) and name-ish columns (`displayname`, `publisher_name`, `player_name`) the model didn't recognize as needed, the same category of miss Phase 2's embedding retriever also struggled with.
  - **Conclusion**: the fixed-up H-V loop (63.3%/87.2%) still trails plain Phase 2 embedding retrieval (73.3%/91.3%) on this sample. At 7B/AWQ scale, the agentic loop's extra reasoning steps are each an additional chance to drop a column, and that cost isn't yet paid back by better recall than a single retrieval pass — consistent with APEX-SQL's own "rich get richer" ablation (weaker backbones gain less, sometimes negative, from exploration versus stronger ones). This is a real, load-bearing finding for the project's central question, not a bug to paper over: it suggests the orchestrator's main value at this model size may end up being *precision* (fewer irrelevant columns reaching the writer) or *robustness on retrieval's blind spots* rather than raw recall, or that Phase 5's fine-tuned retriever narrows the gap on the retrieval side instead. Revisit once Phase 4's writer is wired up and BIRD EX (not just column recall) is measurable end-to-end — a schema subset with lower SRR but also lower noise could still produce comparable or better final SQL.
  - Sample sizes here (n=30) are small; before trusting these numbers for a go/no-go call, rerun on a larger sample (~100+) once Phase 4 makes an end-to-end EX number available to check against.

## Phase 4 — Writer + repair (base backbone)

- [x] `src/writer/{types,guidance,prompts,loop}.py` — guidance retrieval (11 hand-curated, keyword-matched SQL tips, deterministic per APEX-SQL's own design rather than embedded/retrieved) + the EXPLORE (optional disambiguation queries) / SQL (generate) / execute / CONFIRM loop, up to 3 rounds. REFINE is folded into the SQL-generation prompt as feedback text rather than a separate LLM call, to keep latency down at 7B scale.
- [x] `src/repair/hallucination.py` — validate (via `sql_analysis.extract_referenced_tables_columns` against the real schema) → search (queries the Phase 2 embedding index for the real column closest to a hallucinated name) → fix (feeds the suggestion back as REFINE feedback). Concrete implementation of the Enterprise paper's Researcher Agent pattern, our substitute for Trino's `EXPLAIN ... VALIDATE`.
- [x] `src/pipeline.py` — wires retrieval + orchestrator + writer into one `predict_fn` matching `eval/runner.py`'s harness contract (`use_orchestrator=False` also supported, for the Phase 6 writer-only reference point).
- [x] Serving: `scripts/serve_writer.sh` — `Qwen2.5-Coder-7B-Instruct-AWQ` via vLLM, GPU 1, port 8000. Same AWQ/eager/flashinfer-disabled workarounds as the orchestrator (Phase 3 notes) since it's the same 16GB-card constraint.
- [x] `eval/runner.py` updated to write `predictions.jsonl`/`summary.json`/`status.json` incrementally after every question (previously batched at the end) and print a per-question progress line, so both the terminal and `dashboard/app.py` (new: `uv run streamlit run dashboard/app.py`) can show a run live instead of going silent for its full duration.
- [x] **First baseline run**: full pipeline (retrieval → orchestrator → writer → repair), base (untrained) writer, 100 questions from BIRD-dev (first 100 by loader order — spans 2 databases: `california_schools`, `financial`). Run id `baseline_full_pipeline_bird_a6d67082`.
  - **Execution Accuracy: 21% (21/100)**. Avg latency 15.4s/question, avg 9.8 LLM calls/question (5 orchestrator + up to ~3 rounds × ~1-2 writer calls).
  - Of the 79 incorrect: 28 had a real execution error (bad SQL that didn't run), the rest executed but returned a wrong result. 63 of the 79 incorrect answers exhausted all 3 CONFIRM rounds without the writer's own self-check ever accepting them — i.e. the writer largely *knew* it hadn't gotten it right, it just couldn't fix it in the rounds available, rather than being confidently wrong.
  - **Bug found by inspection, not yet fixed**: the writer sometimes wraps a column name with spaces/parentheses (e.g. `Percent (%) Eligible Free (K-12)`, common in BIRD's original column names) in single quotes instead of backticks. SQLite treats single-quoted text as a string literal, not an identifier, so e.g. `MAX('Percent (%) Eligible Free (K-12)')` silently computes the max of a constant string rather than the column — no execution error, just a wrong answer. This is a plausible contributor to the 21%→~doesn't-explain-everything gap and is a clean, mechanical thing to fix via a stronger guidance tip or a repair-loop check (detect an unquoted-as-string reference to a real column name and correct it), before assuming the gap is really about the writer's SQL *reasoning*.
  - This is the number Phase 5's fine-tuned writer needs to beat, holding the rest of the pipeline (retrieval + orchestrator) fixed. Sample size (n=100, 2 databases) is small and not diverse — before trusting 21% as *the* baseline, rerun on a larger, more database-diverse BIRD sample once the quoting bug above is addressed, so the number reflects reasoning quality rather than a fixable formatting bug.
- [x] **Quoting bug fixed**: `src/repair/hallucination.py::fix_misquoted_identifiers` deterministically rewrites a single-quoted string that exactly matches a real column name into a backtick-quoted identifier, applied every round before the hallucination check/execution (regex-based, not an AST rewrite, so the rest of the writer's SQL formatting is untouched). Also added an always-included guidance tip (`src/writer/guidance.py::ALWAYS_TIPS`) spelling out the backtick-vs-single-quote distinction, since it's a schema-formatting issue no question's keywords would hint at. Validated on the exact failing case from the baseline run (`MAX('Percent (%) Eligible Free (K-12)')` → correctly rewritten) and on a 20-question same-sample rerun: 4/20 → 6/20 correct, with the auto-fix observably firing mid-run (`round1:auto_fixed_quoting:['Charter']`).
- [x] **Full BIRD-dev run — started, then killed at 59/1534.** Run id `full_bird_dev_bird_8a599d2e`. Killed deliberately: accuracy was tracking at 14/59 (23.7%), essentially flat against the 21% baseline, so the quoting fix alone clearly wasn't the main lever and burning ~6 more hours to confirm that was not worth it. Diagnosis of that partial run's predictions drove the bug hunt below.

### Bug hunt after killing the full run (validated on a fixed 50-question sample)

All numbers below are **apples-to-apples on the identical first 50 BIRD-dev questions**, so they're directly comparable (not different samples):

| State | BIRD EX (n=50) |
|---|---|
| A — original baseline | 14.0% (7/50) |
| B — + quoting fix (single-quoted identifiers) | 18.0% (9/50) |
| C — + hallucination-hint in-scope prioritization | 18.0% (9/50) |
| D — + tokenizer acronym-split & table-aware tie-break | 20.0% (10/50) |
| E — + best-executed-SQL fallback | 20.0% (10/50) |

Four real bugs found and fixed:

1. **Bare unquoted multi-word identifiers** (`COUNT(School Name)`, `s.School Code`). Distinct failure mode from the single-quote bug fixed above: these aren't silently-wrong, they're outright SQLite syntax errors. `fix_misquoted_identifiers` now also matches bare (non-backticked) occurrences of multi-word/special-char column names, not just single-quoted ones.
2. **Repair hints searched the wrong scope.** When the writer hallucinated `SAT_Math_Score`, `suggest_fix` searched the *entire* embedding index and suggested `AvgScrRead`/`enroll12`/`CDSCode` — while the correct column (`AvgScrMath`) was already in `final_schema`, i.e. already on offer to the writer. Caused 3 consecutive wasted retries. Added `_best_in_scope_match`, which token-overlap-matches against `final_schema` first and only falls back to the unrestricted embedding search. A hallucinated name is usually a paraphrase of an in-scope column, so in-scope should always be checked first.
3. **Tokenizer missed acronym boundaries.** `_tokenize("CDSCode")` produced one token `{"cdscode"}`, so it never matched a hallucinated `cds` — missing an obvious fix. Added an acronym-boundary split rule (`CDS|Code`) alongside the existing camelCase rule. Also added same-table tie-breaking, since `schools.cds` ties on raw token overlap between `schools.CDSCode` and the genuinely different `satscores.cds`.
4. **The loop discarded a better candidate it already had.** On retry exhaustion `run_writer` returned literally the *last* round's SQL, even when an earlier round had executed cleanly and only the final round regressed (e.g. re-hallucinating a column an earlier round had already been warned about — observed directly on qid 18). Now tracks the last SQL that actually executed and falls back to that. **This fired on 6/50 questions and cut hard execution errors 13 → 8, but produced zero EX gain** — the recovered queries executed but were still semantically wrong.

**Conclusion of the bug hunt: the mechanical-bug category is now exhausted.** Of the 40 remaining failures, only 8 are execution errors; 32 execute cleanly and return the wrong answer. Further syntax/repair-path patching cannot move the number much.

**The failures point somewhere specific.** Inspecting them, the writer isn't ignoring required filters, it's *substituting nonsense for them* — e.g. gold filters `Educational Option Type = 'Continuation School'` and the prediction fakes it with `CDSCode LIKE '%Continuation%'`; gold filters `County = 'Amador'` / `County Name = 'Los Angeles'` / `StatusType = 'Active'` and the predictions simply have no such filter. That's the signature of a column the writer *was never given*, not one it chose to ignore. 32/40 failures omit at least one gold column from the prediction entirely, and traces show aggressive pruning (`pruning:2/3 tables survived`, `synthesis:6 columns in final schema`). This is the Phase 3 schema-linking recall regression (63.3% SRR orchestrator vs 73.3% plain retrieval) resurfacing as the **dominant end-to-end EX failure mode** — exactly the "revisit once EX is measurable end-to-end" check flagged in Phase 3.

### Schema linking is the binding constraint (the main result)

Two measurements confirmed it, both on the same fixed 50 questions.

**1. `final_schema` recall almost fully determines EX.** Measured the orchestrator's own SRR (all gold columns present) / NSR (avg per-question gold-column recall), then split EX by whether the required columns actually reached the writer:

| Orchestrator's `final_schema` | share of questions | EX |
|---|---|---|
| contains **all** gold columns | 18/50 | **50.0%** (9/18) |
| missing ≥1 gold column | 32/50 | **3.1%** (1/32) |

A ~17x gap. Overall orchestrator SRR is 36.0% / NSR 72.9% — i.e. it drops a required column on **64% of questions**, and a dropped column is essentially unrecoverable downstream. This is the Phase 3 recall regression resurfacing as the dominant end-to-end failure mode, exactly as that section flagged it might.

**2. Orchestrator A/B — equal EX, different questions, 2.3x the cost.**

| Config | EX | Avg latency | Avg LLM calls |
|---|---|---|---|
| Full pipeline (with H-V loop) | 20.0% | 15.7s | 9.42 |
| `use_orchestrator=False` (writer gets full schema) | 20.0% | 6.7s | 4.56 |

Identical accuracy, but only 3 of the 10 correct answers overlap. Splitting by recall explains the wash: where the orchestrator **kept** all gold columns it beats full-schema **50% vs 28%** (its pruning genuinely helps the writer), and where it **dropped** one it loses **3% vs 16%**. So the H-V loop's precision is real and its recall is the bottleneck — the two effects currently cancel. **If recall were fixed while precision held, ~50% EX is the indicated ceiling vs today's 20%.** Note this also means the orchestrator is not currently earning its 2.3x latency, which matters for the Phase 6 comparison matrix.

### Attacking recall: what worked and what didn't

**Recall safety net (union retrieval's top-k into `final_schema`) — tried, measured, default-disabled.** It raised recall as designed (SRR 36% → 42% at k=15) but *lowered* EX at every width: 20% off, **16% at k=15, 12% at k=40**. Cause: the columns being unioned in came from an untrained retriever whose own top-15 SRR is 8%, so the additions were mostly noise and the writer's precision degraded faster than its recall improved. Kept wired and documented in `_apply_recall_safety_net` (default `recall_safety_top_k=0`) since it's worth re-testing once the retriever is better. **Lesson: recall is only worth buying when the columns bought are precise — "retrieve more" is not a fix.**

**Retriever ablation — the payload was the problem, not the model.** Offline SRR/NSR on the same 50 questions (no LLM calls, so retrieval is isolated). BIRD ships `database_description/*.csv` per database — human-readable column names, prose descriptions, and `value_description` fields enumerating valid values — and **none of it was being indexed**: `ColumnInfo.description` was declared but never populated.

| Config (top-25) | SRR | NSR |
|---|---|---|
| bge-small, no descriptions (previous production) | 14.0% | 59.8% |
| bge-**base** + descriptions | 26.0% | 74.7% |
| bge-**large** + descriptions | 28.0% | 74.1% |
| e5-base + descriptions | 40.0% | 80.8% |
| **bge-small (unchanged) + descriptions** | **46.0%** | **84.4%** |

A later check added `Qwen/Qwen3-Embedding-0.6B` (instruction-tuned, 1024-dim, and the model family LitE-SQL's `Instruct:` query template is actually designed for, making it the most promising candidate on paper): **16.0% SRR at top-25**, the worst of any model tried. Verified it was loaded correctly rather than accepting the number — `pooling_mode=lasttoken`, normalized, 1024-dim, documents left un-prefixed per Qwen's spec — so this is a real result, not a misconfiguration. Note the device is irrelevant to this measurement (CPU vs GPU changes speed, not the vectors), so it needs no GPU time to reproduce.

Plausible explanation for the whole pattern: these documents are 3 lines long. Large instruction-tuned embedders earn their benchmark margins on long passages and complex instructions, while bge-small is trained for exactly this short symmetric matching. Capacity is not the scarce resource — document content is, which is why descriptions beat every model swap.

Upgrading the embedding model was tried first and helped far less — **bge-large scored worse than bge-small** — while adding the descriptions to the same 33M model more than tripled SRR at zero extra inference cost. Column names in BIRD are often opaque abbreviations (`EdOpsName`, `NumTstTakr`, `StatusType`) sharing no tokens with how a question phrases the concept; the description text is what closes that vocabulary gap. Also note the LitE-SQL `Instruct:` query template beat BGE's own native prefix *once descriptions were present* (46% vs 18% SRR at k=25), having lost without them — so the paper's template was right and an early "prefix mismatch" hypothesis was wrong.

Implemented as `src/execution/bird_descriptions.py`, wired into `introspect_sqlite` (populating `description` + a new `value_description` field) and into the indexed document. Production index rebuilt: **SRR 14% → 44%, NSR 59.8% → 83.2%** at top-25.

**But better retrieval alone did not move EX — still 20.0%** (`desc_enriched_bird_330a6f2d`). Consistent with the finding above: the *orchestrator's LLM stages* choose `final_schema`, and improving the hints they're given doesn't change what they choose to keep. The recall loss is happening inside the H-V loop's pruning/synthesis, not in retrieval.

### Second use of the same data: writer value grounding

The `value_description` fields also directly address the EXPLORE gap noted below — BIRD documents that `schools.Virtual` is coded `F = Exclusively Virtual`, which is exactly what the writer was guessing at when it emitted `Virtual = 'Yes'`. `prompts.format_schema` now inlines value docs for in-scope columns (value docs only, not full prose, to keep the prompt short), so the writer is told the encoding rather than having to explore for it.

**This is what finally moved EX: 20.0% → 24.0%** (`desc_plus_valuedocs_bird_7c12b8a8`; 3 questions gained, 1 lost). Worth noting the asymmetry — the *same underlying data* produced a 3x retrieval-recall gain that converted to **zero** EX, and a much smaller prompt change that converted to +4pp. Grounding the writer in what values mean was worth more than giving the orchestrator better candidates to prune, because the pruning stage is where recall is actually being lost.

### Phase 4 state after the bug hunt

Full trajectory on the fixed 50-question sample: **14% → 24%** (7 → 12 correct).

| Change | EX (n=50) |
|---|---|
| original baseline | 14.0% |
| + quoting fix (single-quoted identifiers) | 18.0% |
| + bare-unquoted-identifier fix, repair-hint scoping, tokenizer, tie-break | 20.0% |
| + best-executed-SQL fallback | 20.0% |
| + description-enriched retrieval index | 20.0% |
| + writer value grounding | **24.0%** |

Rejected on measurement (kept in tree, documented, default-off): the recall safety net (16% @k=15, 12% @k=40) and embedding-model upgrades (bge-base/large both worse than description-enriched bge-small).

### Where inside the loop the recall is lost

Per-stage gold-column recall, same 50 questions (`_per_stage_recall`, orchestrator only):

| Stage | NSR | SRR |
|---|---|---|
| retrieval (top-25) | 83.2% | 44.0% |
| after dual-pathway pruning | 94.1% | **84.0%** |
| after semantic linking | 83.1% | **52.0%** |
| after global synthesis | 77.5% | **40.0%** |

**Pruning is not the problem** — it keeps whole tables, so 84% SRR survives it. The loss is in the two column-narrowing stages: semantic linking **−32pp**, global synthesis **−12pp**. The loop reaches the right *tables* nearly always and then discards the right *columns* within them.

**Tested the obvious fix: don't let synthesis narrow columns.** Added `narrow_synthesis_columns` (keeps synthesis's table selection, retains every column semantic linking proposed). Result: **22.0% EX vs 24.0%** narrow — a one-question difference, i.e. noise, and nowhere near the +12pp of recall it recovers. Default left at `True`.

### The equilibrium (why this pipeline is stuck at ~20-24%)

Every attempt this phase to trade precision for recall landed in the same place:

| Intervention | Recall effect | EX |
|---|---|---|
| baseline (after bug fixes + value docs) | SRR 40% | 24% |
| recall safety net @k=15 | SRR 36→42% | 16% |
| recall safety net @k=40 | higher still | 12% |
| description-enriched retrieval | retrieval SRR 14→44% | 20% (no change) |
| no synthesis column-narrowing | SRR 40→52% | 22% |
| no orchestrator at all | recall 100% by construction | 20% |

Recall can be bought at will and **none of it converts**. That rules out the whole tradeoff-tuning space: the limitation is not where the precision/recall operating point sits, it's the *quality of the linking decision itself* — a 7B model deciding which columns a question needs. Widening its output just adds noise; narrowing it drops answers.

### Stratified validation across all 11 BIRD-dev databases

Every number above came from the first 50 BIRD questions, which are all `california_schools`. Re-ran on a stratified sample (4 questions × 11 databases, seed 0; `run_benchmark` gained a `questions=` parameter since `sample_size` takes a prefix and therefore a single database).

**20.5% EX (9/44)**, against 24% on `california_schools` alone — the headline generalizes, and 20-24% is the honest current range. Accuracy is strikingly flat per database (1/4 on eight of eleven), which marks this as a systematic pipeline limit rather than a few pathological schemas. The three scoring 0/4 (`card_games`, `financial`, `formula_1`) are among the widest.

**This corrected a conclusion drawn from the single-database sample.** Per-stage recall on the stratified sample:

| Stage | SRR (california_schools) | SRR (11 DBs) |
|---|---|---|
| retrieval | 44.0% | 63.6% |
| after pruning | 84.0% | **88.6%** |
| after semantic linking | 52.0% | **79.5%** |
| after global synthesis | 40.0% | **38.6%** |

Pruning is genuinely innocent — it survives even 14-table schemas (`formula_1`) at 88.6% SRR, so an initial worry that it was over-pruning wide databases was unfounded. But the dominant loss **moves**: semantic linking costs 32pp on `california_schools` and only 9pp across the spread, while global synthesis costs 12pp there and **41pp** across the spread. On the representative sample, synthesis is the single biggest destroyer of recall.

That made the earlier `narrow_synthesis_columns=False` result (22% vs 24%, dismissed as noise) worth rerunning, since it had been measured on the one database where synthesis wasn't the main problem. Rerun on the stratified sample: **9/44 both ways** (one question gained, one lost). Even where synthesis destroys 41pp of recall, not narrowing converts to zero EX.

### Why the score is low: the loop is effectively single-shot

Trace analysis over the stratified 44 (this is the sharpest diagnostic of Phase 4):

| | |
|---|---|
| exhausted all 3 rounds | 27/44 (61%) |
| **correct among those 27** | **0** |
| correct among the 17 that confirmed | 9 |
| confirmed on round 1 | 8 of the 9 correct answers |

**Every retry, repair and refine path has a 0% conversion rate.** If the writer doesn't get it right on the first attempt it never recovers, and all the agentic machinery is decoration on top of first-shot generation quality.

This resolves the paradox above — why six independent ways of raising schema recall all converted to nothing. Extra columns cannot help when the failure mode is first-shot generation and the recovery loop is inert. It also means **the writer, not schema linking, is the binding constraint**, which corrects the framing earlier in this section: the 50%-vs-3% recall split is confounded by question difficulty (linking succeeds on easy questions), and the cleaner evidence is that handing the writer a complete schema (`use_orchestrator=False`, perfect recall by construction) still yields 20%. A complete schema is necessary but not sufficient.

### APEX-SQL fidelity audit

Faithful: all five H-V stages; dual-pathway pruning is genuinely dual (separate keep/delete passes, keep wins ties); the orchestrator reasons over the full schema rather than a pre-filtered top-k.

Deviations, and their cost:
1. **EXPLORE was optional — and therefore dead.** The prompt offered "if you're already confident, propose zero queries", and the 7B writer took that opt-out on **44/44 questions**. Verified it wasn't a JSON-parsing failure: the model genuinely returns `{"queries": []}`. APEX-SQL assumes a backbone that calibrates its own uncertainty; a 7B simply always claims confidence. Fixed by making exploration mandatory and naming the reason (stored values are often codes, not the question's words). It now fires 44/44 and asks the right things (`SELECT DISTINCT Virtual FROM schools`, which returns F/V/N/P and would have prevented the `Virtual = 'Yes'` guess). **Measured on the same 44: 20.5% → 22.7%, one question gained, none lost — within noise.** Kept because it restores a paper stage at no cost and no regressions, not because it is a win.
2. **REFINE is folded into the SQL prompt** rather than a separate call — deliberate, halves per-round latency at 7B.
3. **Guidance library is 11 tips, not APEX-SQL's ~49.**
4. **"Verification" is weaker than the name.** Profiling executes hypothesis queries and passes results to synthesis as text, but nothing ever *rejects* a hypothesis — it is evidence-gathering feeding a final LLM judgement, not hypothesis elimination.
5. **7B AWQ backbone** vs the paper's frontier-scale validation.

### Adapting the loop for a 7B backbone

Every Phase 4 failure has the same shape: **the pipeline asks the 7B for a judgement it cannot make.** "Explore only if unsure" → always claims sure. "Is your own answer right?" → CONFIRM rejects, then never recovers. "Fix your previous attempt" → re-emits a variant of the same wrong query. Conversely, the three changes that helped were all deterministic replacements for model judgement (PK/FK auto-injection, regex identifier repair, removing the EXPLORE opt-out). Working principle: **strip judgement calls, replace with mechanism.**

Two structural experiments followed from that, both on the same stratified 44 with EXPLORE forced:

| Config | EX | Avg LLM calls |
|---|---|---|
| 3-round refine loop (current default) | 22.7% (10/44) | 9.39 |
| single round (no retries) | 18.2% (8/44) | 7.66 |
| self-consistency, n=3 samples voted by executed result | 16.7% (7/42, partial) | 8.57 |

**The refine loop is weakly positive** (+2 questions for ~23% more compute) — not the pure waste the 0/27 exhaustion figure suggested in isolation, since that figure only counts questions that *reached* exhaustion.

**Self-consistency did not help, and the reason is the important part.** Voting 3 independent samples (temperature 0.6) on their executed result — `src/writer/loop.py::self_consistent_sql`, which votes on the row multiset, the same equality BIRD's scorer uses — scored 7/42 against the refine loop's 8/42 on identical questions. The diagnostic is the vote spread: **23 of 42 questions were unanimous 3/3**, and only 7 of those 23 were correct.

That is the key structural fact about this backbone: **its errors are systematic, not stochastic.** The model does not sample its way to the right answer and then get outvoted — it is confidently and repeatably wrong in the same way. Self-consistency, majority voting, and reranking all assume errors are random and independent; none of them can work here. It also explains, retrospectively, why *every* inference-time intervention this phase converted to roughly nothing: six ways of improving schema recall, wider/narrower schemas, better retrieval, more rounds, fewer rounds, sampling. The pipeline is not leaving accuracy on the table through a fixable orchestration mistake.

**This is the strongest available argument for Phase 5.** The remaining levers are (a) making the models better at this specific decision (LitE-SQL fine-tuning — note the retriever training alone won't do it, since retrieval recall is already not the limiter; the *writer* and the linking decision are what need it), and (b) better semantic-linking prompting, which is cheap to try but unlikely to yield 2x. The pipeline scaffolding is now measured, debugged, and at its ceiling for untrained 7B backbones.

**Open and now well-characterized: `final_schema` recall inside the H-V loop.** With 50% EX available on questions where recall is complete and 3% where it isn't, and retrieval recall now demonstrably *not* the limiter, the loss is in the loop's own pruning/synthesis stages deciding to drop columns. That, rather than any further writer-side work, is the highest-leverage target — and it's a per-stage recall measurement, not a guess, that should drive the next change. Phase 5's HN-SupCon retriever training remains motivated but is now known to be insufficient on its own for this failure mode.

Caveat carried forward: n=44-50 is a small sample; treat these numbers as directional. The full 1,534-question run is worth doing once, as a headline figure, after Phase 5 training — not before, since the last attempt was killed for showing no movement.

### Framework defects found by code audit (the 0% retry conversion was partly plumbing)

Before starting Phase 5, re-read the refine loop against the "retries convert at 0%" measurement. Three defects, none of which are backbone limitations:

1. **The retry never saw its own previous query.** `prompts.sql_generation_prompt` accepted a `feedback` string but had no parameter for the previous SQL, so round 2's prompt was byte-identical to round 1's plus one sentence ("Your previous attempt had a problem: …"). Combined with `call_json`'s `temperature=0.0`, a near-identical prompt greedily decoded reproduces a near-identical query. **"The 7B re-emits a variant of the same wrong query" is the expected output of that setup for any model at any scale** — we attributed to the backbone what the plumbing was causing.
2. **No attempt history.** `feedback` was overwritten each round, so round 3 knew only round 2's complaint, and nothing recorded or forbade already-rejected queries.
3. **The loop could discard a correct answer.** `best_executed_sql` was overwritten on every clean execution, so "best" was really "last". With 8 of 9 correct answers confirming on round 1, a CONFIRM false-rejection of a correct round-1 query was unrecoverable: a later, worse-but-executable query silently replaced it.

Fixes: the full `(sql, why_it_failed)` history is now rendered into the refine prompt with an explicit instruction not to repeat a prior attempt (`prompts.format_previous_attempts`); rounds after the first sample at `retry_temperature=0.3` while round 1 stays greedy; the exhausted-rounds fallback is configurable (`exhausted_fallback`, default `"first"`) and a repeated query is logged as `round{n}:repeated_prior_sql` so the fix is measured rather than assumed.

**New instrumentation — oracle-over-candidates.** `WriterResult.candidate_sqls` carries every SQL any round produced; `eval/runner.py` scores each one and reports `oracle_execution_accuracy` and `n_lost_to_selection` next to EX. This separates two failures the single EX number conflates: never generating a correct query, versus generating one and returning something else. Verified with a synthetic predict_fn (gold placed second among candidates → EX 20%, oracle 100%, 4 lost to selection) and 4-element predict_fns still run unchanged.

**Reproducibility**: the stratified sample existed only as in-session code; it is now `scripts/run_stratified.py` (4 questions × 11 dev DBs, seed 0, per-database seeding so changing `--per-db` doesn't reshuffle). Note its draw is not guaranteed identical to the earlier in-session sample, so the pre-fix baseline should be re-run through the script rather than compared against 22.7% directly.

### Result: selection is not the bottleneck, and the fixes hold up

Measured on the scripted stratified 44 (`scripts/run_stratified.py`, seed 0):

| Config | EX | Oracle EX | Lost to selection | Avg calls | Latency |
|---|---|---|---|---|---|
| 3-round refine (fixed) | 31.8% (14/44) | 31.8% | **0** | 9.50 | 15.3s |
| single round | 29.5% (13/44) | 29.5% | **0** | 7.70 | 11.0s |

**`n_lost_to_selection` is 0 in every run.** There is not one question where the pipeline generated a correct query and returned a different one. The hypothesis that motivated this work — that selection logic was discarding accuracy — is **false**, and the oracle instrumentation is what settles it rather than leaving it to inference. First-scoring-candidate position was `{1: 13, 2: 1}`: of 14 correct answers, 13 were correct at round 1 and the retry path contributed exactly one.

**Do not compare 31.8% to the earlier 22.7%.** The scripted sampler does not reproduce the earlier in-session draw, and single-round — whose round 1 is untouched by these fixes — also scores ~30% on it, so this draw is simply easier. The honest measure of the fixed refine loop is its delta over single-shot on identical questions: **+1 question for 23% more compute**, i.e. the same weakly-positive-to-noise result Phase 4 reported, now measured on a loop that can actually refine.

**What did change**: retries are no longer structurally dead (24 questions exhausted all rounds, 2 correct, against 0/27 pre-fix), and traces show genuine `round1:confirm_rejected → round2:confirmed` recoveries. But `repeated_prior_sql` fired **26 times** — shown its own rejected queries verbatim and instructed not to repeat them, the model repeats them anyway. That is now a clean measurement of the backbone rather than an artifact of a broken prompt, and it corroborates the self-consistency finding by an independent route.

**Rejected: deterministic identifier repair for hallucinated columns.** 10 of 44 questions never produce an executable query, 9 of them tripping the hallucination check. Since `_best_in_scope_match` already locates the right column, auto-rewriting instead of hinting looked like the project's "replace judgement with mechanism" principle applied again. Measured offline over the stored candidates: an unambiguous token-set rename (`release_date` → `releaseDate`) makes 3 queries execute and converts **0** to correct. The naming error was a symptom — that question needed a JOIN to `set_translations` the model never wrote. Not implemented.

### CONFIRM is dead weight — now off by default

| Config | EX | Correct set | Avg calls | Latency |
|---|---|---|---|---|
| 3-round + CONFIRM | 31.8% (14/44) | — | 9.50 | 15.3s |
| 3-round, no CONFIRM | 31.8% (14/44) | **identical 14 questions** | 7.55 | 11.1s |
| single round | 29.5% (13/44) | subset of the same 14 | 7.70 | 11.0s |

Not merely the same score — the *same set of questions*, so CONFIRM changed no outcome whatsoever while costing 21% more LLM calls and 38% more latency. This is the fourth APEX-SQL judgement stage to measure as inert at 7B (after optional EXPLORE, hypothesis "verification" that never rejects, and self-correction), and it fits the standing pattern: asked "is your own answer right?", the model's answer carries no information. `use_confirm` now defaults to `False`; the stage is kept behind the flag rather than deleted so it can be re-tested against a trained writer in Phase 6, where its calibration may differ.

Note what this does to the loop's shape: without CONFIRM, rounds only continue on a hard failure (hallucinated identifier or execution error), so exhaustion drops from 24/44 to 10/44. The refine loop is now a *mechanical* error-recovery path rather than a self-assessment one — which is the only form of it that has ever paid.

### Failure taxonomy (30 failures on the stratified 44)

Enabled by `candidate_sqls` persistence; no GPU or new runs needed.

| Category | Count | Share |
|---|---|---|
| Missing a JOIN the gold query requires | 10 | 33% |
| Does not execute at all | 8 | 27% |
| Right tables and columns, wrong logic | 7 | 23% |
| Wrong/missing column, same tables | 4 | 13% |
| Omits a table gold uses | 1 | 3% |

**60% of failures are relational-structure failures.** The model answers from whatever single table sits closest to the question rather than traversing to the one holding the column asked for: `MIN(EdOpsCode)` from `schools` alone where gold joins `frpm` for `` `Low Grade` `` (it aggregated the *filter* column because the answer column was one join away); `sets` alone where gold joins `set_translations`; `league_id` returned where gold joins `League` for the name. That last shape recurs — **returning the foreign key instead of joining for the human-readable value.**

### Pre-training baseline: 29.5% BIRD EX (n=88)

`uv run python scripts/run_stratified.py --per-db 8 --run-name rebaseline88` — 8 questions × 11 dev databases, seed 0, on the settled config (description-enriched retrieval, H-V orchestrator, 3-round mechanical refine, CONFIRM off, deterministic identifier repair, mandatory EXPLORE).

| | |
|---|---|
| **EX** | **29.5% (26/88)** |
| Oracle EX | 29.5% |
| Lost to selection | **0** |
| Avg LLM calls | 7.56 |
| Avg latency | 11.2s |

**This is the number Phase 5 must beat.** It supersedes both the 22.7% stratified-44 figure (different draw, pre-fix loop) and the 31.8% figure from the smaller sample. `n_lost_to_selection` = 0 replicates a fourth time, now at double the sample size.

Round-1 dominance holds at scale: first-scoring-candidate position `{1: 25, 2: 1}`, and of the 19 questions that exhausted all rounds, **0** were correct. The refine loop contributes one question in 88 — worth its 3% compute overhead only because the mechanical error-recovery path occasionally rescues a hard failure, not because iteration improves answers.

## Phase 4 → Phase 5 handoff

> **Superseded — kept for the reasoning, not the numbers.** The 22.7% below was measured on a different sample draw *and* on a refine loop that could not refine (see the framework-defects section above). The current figures are **29.5% pre-training / 38.6% post-SFT on the stratified 88**; see Phase 5.

**Current state: 22.7% BIRD EX** (stratified 44 across all 11 dev databases; 20.5% before EXPLORE was made mandatory). Config: description-enriched retrieval, H-V orchestrator with narrowing synthesis, 3-round refine writer with mandatory EXPLORE, deterministic identifier repair.

**What is settled, and should not be re-litigated without new evidence:**
- Retrieval is not the limiter (6 experiments). Bigger embedding models lose to description-enriched bge-small (5 models tried, incl. Qwen3-Embedding).
- Schema recall is necessary but not sufficient — a complete schema still yields ~20%.
- Inference-time orchestration is at its ceiling; the backbone's errors are systematic, so voting/sampling/reranking cannot rescue them.
- The writer is the binding constraint.

**Phase 5 plan, revised from the original by the above:**
1. Train the **writer**, not the retriever (the original plan's retriever-first ordering is contraindicated by the recall results).
2. SFT on BIRD train split through the existing pipeline, then execution-feedback RFT/DPO — the executor and scorer already exist to generate the reward signal.
3. ~~The specific capability to target is what the loop demonstrably lacks: turning an execution error or a wrong result into a *materially different* query rather than a variant of the same one.~~ **Corrected by the failure taxonomy above.** Error-recovery is at most 23% of failures, and the retry path converts ~1 question out of 44 however it is built. The dominant trainable deficit is **multi-table join-path construction** (60% of failures are relational-structure errors, the largest single bucket being a missing JOIN). SFT on BIRD-train targets this directly, since its gold queries are join-heavy — train that first and measure before adding execution-feedback RFT, which targets the capability the data ranks least important.
4. Re-measure the orchestrator A/B after training. It currently costs 2.3x latency for no net EX, and that trade may change against a trained writer — it is a Phase 6 matrix cell, not a settled question.

- [x] ~~**Separate, unaddressed finding — EXPLORE is being skipped.**~~ Fixed: EXPLORE is mandatory as of the fidelity audit above and now fires 44/44. Original note kept for history: Nearly every trace shows `explore:skipped`, so the writer guesses categorical encodings instead of checking them (e.g. `Virtual = 'Yes'` when the real encoding is likely `'T'`/`'F'`). This is a reasoning/grounding gap rather than a mechanical bug, deliberately not patched during the bug hunt above. Likely a real source of wrong-but-executes-cleanly answers, and a candidate lever once the schema-linking issue above is resolved.

## Phase 5 — LitE-SQL fine-tuning

**Headline: 29.5% → 38.6% BIRD EX (n=88), +9.1pp / +31% relative, from one epoch of QLoRA SFT on BIRD-train.** Suggestive but *not* statistically established (McNemar p = 0.096) — see the caveats below, which matter as much as the number.

### Data acquisition

BIRD-train was never downloaded (Phases 0-4 needed only dev), so `scripts/download_bird_train.sh` was added: 9,428 questions, 69 databases, 39GB extracted.

The origin throttles **per connection**, not in aggregate — a single stream sustained ~240 KiB/s (>9h for the 8.9GB file) while eight parallel byte-range requests sustained ~4 MiB/s (~35 min). The server advertises `Accept-Ranges: bytes` and answers 206, so the script downloads in parallel ranges with per-chunk resume and a size check before unzipping.

### Corpus (`training/sft/build_dataset.py`)

**9,391 examples (37 skipped as unresolvable against their schema), 77% multi-table** — already dominated by the Phase 4 failure bucket without needing `--multi-table-ratio`.

The controlling design constraint: **a training example must look exactly like what the pipeline sends at inference.** Prompts are rendered through the same `prompts.sql_generation_prompt` — schema block, guidance tips, exploration summary, value docs, JSON contract. Training a hand-rolled "question + schema → SQL" format would optimize a prompt shape the pipeline never sends.

Three judgement calls, each defensible the other way:

1. **Schema is gold-complete plus weighted distractors**, not the orchestrator's real output. Running the H-V loop over the train split would match the inference distribution but bakes the *current* orchestrator's recall failures into the targets — teaching the writer to produce gold SQL from a schema lacking the columns that SQL needs, which is unlearnable noise.
2. **Exploration blocks are real query results, generated deterministically.** EXPLORE is mandatory at inference so every inference prompt carries one; omitting it at training would be a format mismatch. Probes run `SELECT DISTINCT` on the columns gold compares against literals.
3. **Target is the `{"sql": ...}` envelope**, since that is what `_extract_sql` parses.

Two bugs found by checking rather than assuming, both of which would have silently degraded the corpus:

- **The literal-detection regex missed backticked columns.** BIRD column names routinely contain spaces (`` `District Name` = '...' ``), so the first pattern found filter columns in only 4/20 examples — meaning 80% of training prompts would carry no exploration block while 100% of inference prompts do. Fixed to 20/20.
- **`DISTINCT` over a full column is a full table scan.** Free on BIRD-dev (largest db ~300MB), ruinous on BIRD-train where several databases exceed 4GB — a single probe ran for minutes and stalled the build below 500 examples. Probes now scan a bounded 50k-row prefix; the displayed query is the one actually executed, so the block never shows the model a probe that wasn't run.

### Training (`training/sft/train.py`)

QLoRA (4-bit NF4, r=32, α=64, dropout 0.05) on `Qwen2.5-Coder-7B-Instruct` — the **base** checkpoint, since AWQ weights are inference-only and cannot be trained against. LoRA targets attention *and* MLP projections: which join reaches which table is as much feed-forward knowledge as attention routing, so q/v-only would underfit the target.

Sized from measurement, not habit:

- **max_seq_len 1536**, from the corpus token distribution (p50 709, p99 1193, max 1404). The reflexive 4096 would have allocated 3x wider than anything in the data.
- **batch 4**, from a benchmark: batch 1 = 0.97 samples/s, batch 4 = 1.05, batch 8 = CUDA OOM. The card is compute-bound (model sits at 6.2GB of 16GB), so this is the top of a very flat curve.
- **1 epoch, not 2.** Training and evaluation cannot share the GPUs, so 2 epochs means 5 hours before any EX number exists. A measured result at 2.5h that informs the second-epoch decision beats an unmeasured one at 5h.

| Checkpoint | eval_loss | Token accuracy |
|---|---|---|
| step 100 | 0.2328 | 96.5% |
| step 200 | 0.2229 | 96.6% |
| step 288 (final) | **0.2187** | 96.7% |

Final train_loss 0.2168 against eval 0.2187 — no overfitting gap. **The curve flattened well before the end of epoch 1** (−4%, then −2%), which is the first argument against a second epoch.

*Bookkeeping note*: transformers reports `train_batch_size` 8 (per_device 4 × `_n_gpu` 2) while DataParallel is skipped for the quantized model, so all 8 samples land on GPU 0 — effective batch 32, 288 steps. Pin `CUDA_VISIBLE_DEVICES=0` in future runs so configured == actual.

### Serving

The adapter is served as a **LoRA over the existing AWQ base** (`scripts/serve_writer_sft.sh`), exposed as model name `writer` so `src/llm/client.py` needs no change; the base stays available as `writer-base` for A/B. Merging was rejected: the merged model is bf16 ~15GB and does not fit a 16GB card with any KV cache, which is why this project serves AWQ at all — merging would force a re-quantization pass (no autoawq installed) or tensor-parallel across both cards, leaving no GPU for the orchestrator.

*Caveat*: the adapter was trained against an NF4-quantized base and is served against an AWQ one. Both approximate the same bf16 weights and this is standard practice, but it is not numerically identical to merging. If a future result comes back suspiciously flat, rule this out via bf16 merge + `tensor-parallel-size 2` before concluding the training didn't take.

The adapter demonstrably changed behaviour — on a two-table join question the base emits markdown-fenced JSON with `L`/`M` aliases, the tuned model emits bare JSON in BIRD gold style (`T1`/`T2`, `INNER JOIN`).

### Result and its three caveats

| | Baseline | After SFT |
|---|---|---|
| **EX** | 29.5% (26/88) | **38.6% (34/88)** |
| Oracle EX | 29.5% | 38.6% |
| Lost to selection | 0 | 0 |
| Avg LLM calls | 7.56 | 7.28 |
| Avg latency | 11.2s | 19.2s |
| Exhausted all rounds | 19/88 | 10/88 |

**1. Not statistically significant at n=88.** Paired: 13 gains, 5 regressions, 18 discordant, **McNemar exact p = 0.096**. The direction is clear and the effect large, but this sample cannot rule out chance at the conventional bar. Confirming at n=176 is the highest-priority next step, because every downstream decision rests on this comparison.

**2. Five questions regressed.** The gain is 13 forward and 5 back, not a uniform lift.

**3. The taxonomy does not confirm the targeting thesis.** The corpus was weighted to fix missing JOINs (77% multi-table) and that bucket barely moved:

| Category | Base | SFT | Δ |
|---|---|---|---|
| Does not execute | 15 | 10 | −5 |
| Missing a JOIN | 23 | 21 | **−2** |
| **Omits a table** | 1 | 7 | **+6** |
| Wrong/missing column | 10 | 7 | −3 |
| Wrong logic, right structure | 13 | 9 | −4 |
| **Total failures** | 62 | 54 | −8 |

The wins came from executability and logic, consistent with the model learning BIRD's gold *style* and output format rather than relational reasoning as such. **The intervention worked; the stated mechanism did not.**

### The most important finding: SFT taught schema priors it now over-applies

Inspecting the 10 questions that never produce executable SQL: 3 invent a table that **does not exist anywhere in the target database** — `movies` in card_games, `Diagnosis` (a column, not a table) in thrombosis_prediction, `members` in student_club where the real table is `member`. These are table names that recur across BIRD-train's 69 databases. The model is generating remembered relational structure instead of reading the schema in front of it, which also explains `omits a table` going 1 → 7.

**This argues against both a second epoch and RFT**: more training on gold SQL plausibly strengthens exactly the priors causing these failures. It is the strongest evidence produced today and it points away from more training, not toward it.

### Deterministic identifier repair (departs from APEX-SQL deliberately)

APEX-SQL's REFINE hands the writer a description of its error and asks for a corrected query. **Measured here that path converts at 0%** — 15 questions entered a retry post-SFT, none came out correct, and `repeated_prior_sql` fired 14 times (the model re-emits its own rejected query even when shown it and told not to). Every intervention that has worked in this project replaced a model judgement with a mechanism, so identifier repair now rewrites in place rather than describing:

- **`resolve_table`** — plural-insensitive token matching, `members` → `member`. `_best_in_scope_match` only ever resolved *columns*, leaving hallucinated tables entirely to the model.
- **`fix_backticked_literals`** — the mirror of an existing fix: that one handles a column name wrongly wrapped in single quotes; this handles a string literal wrongly wrapped in backticks (`` = `RA` `` → `= 'RA'`).

Only unambiguous matches are applied — a wrong rewrite is worse than none, since it converts a loud failure into a silently incorrect answer. Unresolvable hallucinations still fall through to `build_repair_hint`.

**A bug worth recording**: the first version of the literal fix checked the backticked token against columns in the *whole database*. `RA` **is** a real column — on `Laboratory`, which the query never references — so the check protected an identifier that could not resolve and left the query broken. The candidate set must be the columns of the tables the query actually references. The naive version looks correct and silently does nothing.

Measured offline over stored candidates: **+2 questions correct, 0 previously-correct broken**, valid SQL passes through untouched. This addresses 2 of the 10 unexecutable questions; the other 8 are inventions no token match can rescue, and are better left failing loudly.

### Open, and deliberately not yet decided

1. **Confirm at n=176.** Everything rests on p = 0.096.
2. **Re-run the orchestrator A/B against the trained writer** — flagged in the Phase 4 handoff as a Phase 6 matrix cell whose answer may change with a trained writer. It currently costs 2.3x latency for no net EX.
3. **Epoch 2 and RFT: currently argued against**, by the flattened loss curve and by the schema-prior finding. Not to be started without evidence from (1) and (2).

## Phase 6 — Comparative evaluation

### CSC-SQL and the harness-validation gap

CSC-SQL (arXiv:2505.13271) matters here for one reason: **its base model is ours**, Qwen2.5-Coder-7B-Instruct, served through vLLM. Its numbers are therefore directly comparable rather than analogically comparable.

Their *untrained* 7B, with no schema-linking pipeline, on full BIRD dev:

| n | SC | CSC |
|---|---|---|
| 4 | 58.34 | 59.63 |
| 8 | 62.18 | 64.28 |
| 64 | 64.45 | 68.70 |

We score **40.9%** on the stratified 88 with the same weights plus an SFT adapter, a five-stage schema linker and a deterministic repair layer. A ~21-point gap on identical weights is not a model problem.

**The real finding is that we cannot interpret our own number.** This project has never validated its harness against a published result, so "40.9%" has no absolute meaning — we do not know whether our stratified 88 is representative of BIRD dev, or whether our scorer agrees with theirs. Replicating a published configuration is the missing control, and it should have been run before any of Phases 3–5.

### Why CSC's correction step is not our REFINE

Worth recording, because the distinction is the design principle in action:

- **Our REFINE** asks *"here is your wrong SQL, fix it"* — the input is the model's opinion of its own output. Measured 0% conversion, three separate times.
- **CSC merge-revision** hands over two SQLs from two different vote groups **with each one's execution result**, and asks which is right. The input is external, deterministic evidence. It is a discrimination task, not self-assessment.

So CSC is not ruled out by our REFINE result. It is gated on something else: the paper's own Limitations section notes CSC needs sampling diversity, and Phase 4 rejected that at n=3 / T=0.6 — under-powered, given their Figure 3 shows diversity is strongly temperature-dependent (pass@64 moves ~10 points from T=0.2 to T=0.8) and they sample at 0.8.

### What our prompt format was discarding

`introspect()` already collects dtype, primary keys, foreign keys, column descriptions and sample values. `prompts.format_schema` renders `- schools(CDSCode, District, ...)` and **throws all of it away**, keeping only names and BIRD value descriptions. Our generation call additionally forces `response_format={"sql": ...}`, which suppresses chain-of-thought entirely.

In a single-question test of the DDL format, the model's reasoning read: *"Since the `frpm` table has a foreign key `CDSCode` that references the primary key `CDSCode` in the `schools` table, we can join these two tables."* It took the join path straight off the `FOREIGN KEY` line — the information our deterministic PK/FK injection exists to supply. **Hypothesis worth testing, not yet a conclusion: some of our machinery may exist to solve problems our own prompt format created.**

### The 2x2 attribution ablation

Our 40.9% differs from the paper in four ways at once — schema format, output format, pipeline, adapter — so a single all-changed replication arm cannot attribute the gap. All arms hold pipeline=none, model=`writer-base`, full schema, greedy:

| Arm | Schema | Output | Isolates | EX (n=88) |
|---|---|---|---|---|
| A | bullet list | JSON | our format, no pipeline — **the missing control** | **33.0%** (exec 77%) |
| B | DDL | JSON | schema format alone | **37.5%** (exec 75%) |
| C | bullet list | `<think>` | reasoning alone | **37.5%** (exec 74%) |
| D | DDL | `<think>` | the paper's config | **40.9%** (exec 83%) |

**Fully additive, no interaction.** DDL: +4.5 with JSON, +3.4 with reasoning. Reasoning: +4.5 with bullets, +3.4 with DDL. Interaction −1.1%, zero within noise. Each factor is adoptable alone for about half the gain.

**Our full pipeline buys the same +7.9 points as the prompt format, at 7.3 LLM calls per question instead of 1.** See `docs/next_architecture.md` for the resulting design.

Arm A vs. our 40.9% measures what the entire pipeline is worth. Arm D vs. A measures what the paper's format is worth.

Reading guide fixed before the run: **D ≫ A** → rebuild the writer around DDL + reasoning and retrain the adapter (it was trained on a format we would be dropping). **A ≈ 40.9%** → the pipeline adds nothing regardless of format. **All ≈ 41%** → the format is not the gap; suspect our slice or AWQ quantization, and test against a random BIRD-dev slice next.

### Arm D result: 40.9%, identical to the full pipeline

The paper's configuration, with **none** of our machinery — no schema linker, no SFT adapter, no repair layer, no retry loop — scores **36/88, exactly the same as our full pipeline**. Everything built in Phases 3–5 nets to zero against a plain writer given a well-formatted prompt.

But the two configurations are not solving the same questions:

| | count |
|---|---|
| both correct | 24 |
| **only the paper's format** | **12** |
| **only our full pipeline** | **12** |
| neither | 40 |
| union | **48/88 = 54.5%** |

A perfectly symmetric split. The identical score is a coincidence of two systems with different strengths, not two routes to the same answers — and their union is 13.6 points above either. That reframes the next move: the question is no longer "which config is better" (they are equal) but **what each one knows that the other does not**, and whether it can be combined.

This is also the first result that makes our 40.9% interpretable. Two independent configurations landing on the same number makes "our stratified 88 is simply harder than BIRD dev average" the leading explanation for the gap against the paper's published 62.18%, ahead of any defect in our pipeline. That is a testable claim: run the same config on a random BIRD-dev slice and compare to their number directly. **Until that is run, the 21-point gap remains unattributed.**

Caveat: 12 vs 12 on n=88 is a small-sample split; the symmetry is likely partly luck, and the union figure is an oracle ceiling, not an achievable score without a selection mechanism that has never worked here (`n_lost_to_selection` = 0 across five runs means our selection has never been the binding constraint — but it has also never had two genuinely different candidate sources to choose between).

### A latent crash found on the way

`_result_signature` sorted result rows to build a multiset key, which raises `TypeError: '<' not supported between instances of 'str' and 'NoneType'` the moment a column mixes NULL with text — any LEFT JOIN, any sparse column. It never fired in the 42-question self-consistency run by luck. Set equality is the multiset equality actually intended and never compares two rows.

### Planned comparison matrix

| Writer | Orchestrator | BIRD-dev EX | Spider 1.0-dev EX | Spider 2.0-Snow EX | Avg latency |
|---|---|---|---|---|---|
| base | none (Tier 0 only) | | | | |
| base | full H-V loop | 29.5% (n=88) | | | 11.2s |
| LitE-SQL-tuned | none (Tier 0 only) | | | | |
| LitE-SQL-tuned | full H-V loop | 38.6% (n=88) | | | 19.2s |

The two blank orchestrator-off cells are next: the Phase 4 handoff flagged that the orchestrator's 2.3x latency for no net EX "may change against a trained writer", and that is now testable.


## Full BIRD dev, 2026-08-06 — the harness-validation control

`devfull_csc`, all **1,534** questions, `writer-base` (no adapter), CSC writer
N=8/M=8/top-2 at T=0.8. This is the run Phase 6 has needed since Phase 3: the
first time our numbers are comparable to a published result rather than to
themselves.

| | |
|---|---|
| **EX** | **54.56%** (837/1534) |
| **Oracle EX** | **68.84%** |
| Lost to selection | **219** (14.3%) |
| Executes | 98.0% |
| Avg LLM calls | 1.59 |
| Avg latency | 30.8s |

| difficulty | n | EX |
|---|---|---|
| simple | 925 | 60.8% |
| moderate | 464 | 46.1% |
| challenging | 145 | 42.1% |

### What it settles

**The stratified 88 was hard; our stack was not 20 points down.** The 88 scored
40.9%; dev average is 54.6%. The hypothesis that has hung over every measurement
since Phase 3 — "we cannot interpret our own number" — is resolved. The real gap
to CSC-SQL's published CSC@8 on these exact weights (64.28%) is **9.7 points**,
not 21.

**Generation is no longer the constraint. Selection is.** Our oracle EX of
68.84% is *above* their published CSC@8. A correct query is already in our
candidate set on 69% of questions, and we discard it on 219 of them. Every prior
run in this project measured `n_lost_to_selection` = 0 — generation was always
the binding constraint. It no longer is, because CSC finally produces a
candidate pool worth choosing from. This is what the GRPO reviser targets.

### The branch, at full scale

| branch | n | share | EX |
|---|---|---|---|
| unanimous (1 call) | 600 | 39% | 73.5% |
| revised (2 calls) | 904 | 59% | 43.8% |
| nothing executed | 30 | 2% | 0.0% |

Revision fired on 59% of questions and **changed the answer on 496** of them,
keeping the sample leader on 408. The diversity gate CSC is conditioned on is
comfortably open — the earlier 11-question probe that found `pass@8 == greedy`
was measuring the retired bullet/JSON format and does not describe this system.

**Do not read the 73.5%-vs-43.8% split as revision hurting.** Disagreement among
samples is itself a difficulty signal: the model agrees with itself on easy
questions. The two buckets are not comparable populations.

### The gap this exposed, and why it blocks the A/B

We cannot currently answer *"does merge-revision help?"* from stored data. The
record keeps the final SQL and the full candidate list, but not **which
candidate led the vote before revision ran**. So of the 496 answers revision
changed, we cannot say how many it fixed and how many it broke.

That is precisely the quantity tomorrow's base-vs-trained comparison needs to
attribute, so `pre_revision_sql` is now recorded (see below).

A related signal in the meantime: among the 219 questions lost to selection, the
correct candidate was the **first-sampled** one 55 times. Sampling order carries
no authority, but it does mean a correct answer was present from the very first
draw and the machinery moved away from it.

### Worst databases

| db | n | EX |
|---|---|---|
| thrombosis_prediction | 163 | 40.5% |
| debit_card_specializing | 64 | 42.2% |
| california_schools | 89 | 44.9% |
| formula_1 | 174 | 47.7% |

`california_schools` at 44.9% is worth noting: every screening measurement
before this run was drawn from it or weighted toward it, and it is
roughly 10 points below dev average.

### Two defects found by this run

**`SQLiteExecutor` had no query timeout.** The run stalled at 1,526/1,534 with
both GPUs idle and vLLM reporting zero requests: five worker threads were
blocked inside sqlite3 forever on generated cartesian products over
`european_football_2` and `codebase_community`. Fixed with sqlite's progress
handler (30s default) — `signal.alarm` fires only on the main thread and a
thread-side timeout cannot interrupt a blocking call into the sqlite C library.

**The runner was sequential and left the GPUs idle.** Measured at 0% utilisation
for 30-second stretches with one request in flight. Now `--workers` threads
across one vLLM replica per GPU: **2.0 → 17.5 q/min**, ETA 12.2h → 1.4h. Full
dev is now a routine measurement rather than an expedition, which is what makes
a properly powered A/B possible at all.

## Phase 7 — Dashboard

(not started)

## Phase 8 — Documentation

(not started — this file, `architecture.md`, and `papers_summary.md` are living documents updated throughout, not a final step)
