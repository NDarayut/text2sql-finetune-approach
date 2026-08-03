# Text-to-SQL System: APEX-SQL + Enterprise Pipeline Shape, LitE-SQL-Trained Writer

## Context

The goal is a Text-to-SQL system evaluated across BIRD, Spider 1.0, and (first) Spider 2.0-Snow, that is efficient/deployable by default but competitive on hard cases. Three papers were ingested to inform the design:

- **APEX-SQL**: a training-free agentic hypothesis-verification loop (logical planning → dual-pathway pruning → semantic linking → parallel data profiling → global synthesis, then an EXPLORE/REFINE/SQL/CONFIRM generation loop) that verifies schema semantics against *real executed data* instead of trusting schema metadata alone.
- **Text2SQL-for-Enterprise (LinkedIn)**: a four-stage pipeline shape (retrieve context → rank context → write query → fix query) backed by persistent indexes (table/column metadata, example queries, domain knowledge), plus a hallucination-repair loop (validate → search → fix).
- **LitE-SQL**: a training *recipe*, not a system — a schema retriever fine-tuned with a hard-negative contrastive loss, and a SQL-writer model fine-tuned in two stages (SFT, then DPO-based execution-feedback reinforcement).

Decision made in conversation: build the **pipeline** from APEX-SQL + Enterprise (they compose naturally — Enterprise's cross-database clustering doesn't apply since every benchmark question already targets one given database, but its retrieve/rank/write/fix shape and index types do). Use **LitE-SQL's training technique** to produce one of two interchangeable backbones for the pipeline's writer role, and empirically compare it against a base (untuned) instruct model in the exact same pipeline. This isolates what LitE-SQL's fine-tuning actually buys, rather than assuming it.

Hardware available: 2x RTX 4070 (16GB each), 62GB RAM, 72 cores, ~420GB free disk. This rules out full fine-tuning at the paper's original 4xA100 scale — the plan uses QLoRA and quantized local inference throughout. Orchestrator and writer backbones both run locally (no API dependency), confirmed by user preference. Both roles are capped at **7B parameters** per user preference — this keeps the whole system within a single 16GB GPU per role (one GPU serving the orchestrator, one running the writer/training), and keeps the deployability story honest (no larger model quietly doing the real work). The two roles use different 7B models from the same Qwen2.5 family, matched to what each role actually needs: the **writer** is code-specialized (Qwen2.5-Coder-7B-Instruct, matching what LitE-SQL itself fine-tunes), while the **orchestrator** is the general-purpose Qwen2.5-7B-Instruct — its job is logical planning, structured JSON pruning decisions, and role reasoning, with only simple exploratory SQL (`SELECT DISTINCT ... LIMIT 10`-style profiling queries) along the way, so general instruction-following matters more than code specialization there. This does mean the orchestrator is smaller than anything APEX-SQL's own experiments validate, so Phase 3's verification step (does pruning/profiling actually preserve gold columns) is the first real signal on whether a 7B model can carry the agentic loop, not an assumption. Interface is a local Streamlit dashboard for launching benchmark runs and browsing/comparing results. Datasets are not yet downloaded — acquisition is part of the plan.

## Architecture

```
                 ┌─────────────── Offline, per-database ───────────────┐
                 │ Table/column embedding index  (schema linking)      │
                 │ Example-query index  (from train split gold SQL)    │
                 │ Domain-knowledge index  (BIRD evidence, where avail)│
                 └───────────────────────────────────────────────────┘
                                        │
Question ──▶ Retrieve Context (embedding search over indexes)
                                        │
                     ▼ ORCHESTRATOR (local 7B general model, Qwen2.5-7B-Instruct — not the Coder variant)
             Logical Planning → Dual-Pathway Pruning → Semantic Linking
             → Parallel Data Profiling (executes real exploratory SQL)
             → Global Synthesis  ⇒ confirmed schema subset
                                        │
                     ▼ WRITER (swappable: base Qwen2.5-Coder-7B-Instruct, or LitE-SQL-finetuned)
             Guidance Retrieval (SQL tip library) → EXPLORE/REFINE/SQL/CONFIRM loop
                                        │
                     ▼ REPAIR (shared, both backbones)
             Execute → hallucination check (schema-index validation, since SQLite/Snowflake
             lack Trino's EXPLAIN VALIDATE) → APEX-SQL-style semantic confirm → retry
                                        │
                                  Final SQL
```

Two backbone roles are cleanly separated on purpose: the orchestrator needs open-ended planning/JSON-structured reasoning (never trained by LitE-SQL), the writer needs exactly what LitE-SQL trains for (question+schema+evidence → SQL, and error→corrected-SQL). This lets the base-vs-finetuned comparison swap only the writer while holding everything else fixed.

## Repository layout (new)

```
data/            downloaded datasets (bird/, spider1/, spider2-snow/) — gitignored
configs/         yaml: per pipeline-variant / backbone / benchmark run configs
src/
  schema_index/  embedding index + example-query index + domain-knowledge index builders
  orchestrator/  logical planning, dual-pathway pruning, semantic linking, profiling, synthesis
  writer/        guidance retrieval + EXPLORE/REFINE/SQL/CONFIRM loop, backbone-agnostic
  repair/        hallucination validation + confirm + retry loop (shared)
  llm/           unified backbone client interface; vLLM-backed local model adapter
  execution/     DB adapters: sqlite (BIRD, Spider 1.0), snowflake (Spider 2.0-Snow)
  pipeline.py    wires the above into one run given a config
training/
  retriever/     HN-SupCon contrastive fine-tuning for the schema embedding index
  sft/           LitE-SQL SFT stage (data prep + QLoRA training script)
  rft/           LitE-SQL RFT/DPO stage (candidate generation, preference pairs, DPO training)
eval/
  harness/       per-benchmark loaders + correct EX scoring rules per benchmark
  runner.py      runs (pipeline config, backbone, benchmark, split, N) → structured results
  results/       one folder per run id: per-question predictions + aggregate metrics
dashboard/
  app.py         Streamlit: launch runs, browse per-question results, compare runs
docs/
  architecture.md      full design writeup (this plan's content, kept current)
  papers_summary.md    condensed per-paper notes: what was borrowed/adapted/dropped and why
  experiments.md       running experiment log
scripts/
  download_bird.sh, download_spider1.sh, setup_spider2_snow.md
README.md
```

## Build phases

**Phase 0 — Environment & data.** `uv`-managed venv; install transformers/peft/trl/bitsandbytes/vllm, chromadb or similar for the vector index, streamlit, sqlite3 (stdlib), snowflake-connector-python. Script BIRD and Spider 1.0 download (both freely downloadable, SQLite-based). Document Spider 2.0-Snow setup as a manual step (needs a Snowflake trial account or their provided sample environment — not something to blindly automate). *Verify:* execute one trivial query against a BIRD SQLite db and a Spider 1.0 db.

**Phase 1 — Eval harness (built before any pipeline code).** Per-benchmark loaders (question, db_id, gold SQL, evidence where present) and correct EX scoring per benchmark (BIRD/Spider 1.0: exact result-set match; Spider 2.0: relaxed match tolerating extra output columns, per the updated-vs-original scoring split APEX-SQL notes). `eval/runner.py` takes a config and produces structured per-question + aggregate results. *Verify:* a trivial "always predict `SELECT 1`" baseline scores correctly (near-zero, no crashes) on a small BIRD sample.

**Phase 2 — Offline indexing.** Table/column embedding index per database; example-query index from each benchmark's train split; domain-knowledge index from BIRD's evidence field (sparse/absent for Spider 1.0/2.0, documented as a known gap). Start with an off-the-shelf embedding model (upgraded in Phase 5). *Verify:* spot-check that top-k retrieval surfaces the gold columns on a handful of BIRD questions.

**Phase 3 — Orchestrator.** Implement the APEX-SQL H-V loop stages (planning, dual-pathway pruning, semantic linking, parallel data profiling — which actually executes exploratory SQL against the target DB, using the Phase 0 execution adapters — and global synthesis), adapting the paper's prompt templates. Serve the orchestrator backbone locally via vLLM (Qwen2.5-7B-Instruct, general-purpose not Coder, one GPU dedicated to it, the other free for the writer/training). *Verify:* run the orchestrator alone on a BIRD/Spider 2.0-Snow sample and check the final pruned schema subset actually contains the gold columns (reusing APEX-SQL's own SRR/NSR/NSF diagnostic) — since a 7B orchestrator is untested territory, if this diagnostic is weak, fall back options are noted in `docs/experiments.md` (e.g. distilling/prompt-simplifying the H-V loop, or reducing loop complexity for a 7B budget) rather than silently upsizing the model.

**Phase 4 — Writer + repair, base backbone first.** Guidance retrieval (adapt APEX-SQL's ~49-tip keyword-matched library) and the EXPLORE/REFINE/SQL/CONFIRM loop, backed initially by the base instruct model. Shared repair loop: execute → check referenced tables/columns against the schema index (our SQLite/Snowflake substitute for Trino's `EXPLAIN ... VALIDATE`) → APEX-SQL-style semantic confirm → retry. *Verify:* full pipeline runs end-to-end on a small BIRD subsample with the base writer, producing executable SQL for the happy path.

**Phase 5 — LitE-SQL fine-tuning (produces the alternate writer).** Optionally upgrade the Phase 2 embedding index with HN-SupCon contrastive fine-tuning. Build SFT training data from BIRD-train/Spider 1.0-train using LitE-SQL's exact input template, QLoRA-tune Qwen2.5-Coder-7B-Instruct (rank sized for 16GB VRAM). Then generate candidates, label by execution success, build DPO preference pairs, and run the RFT/DPO stage on top. *Verify:* reproduce the paper's qualitative ablation pattern (SFT beats base, RFT beats SFT) on a BIRD-dev subsample before trusting the checkpoint.

**Phase 6 — Comparative evaluation.** Run the full pipeline with writer = base model, and again with writer = LitE-SQL-finetuned, across BIRD-dev, Spider 1.0-dev, and the Spider 2.0-Snow subset. Also run each writer standalone (no orchestrator) as a reference point to quantify what the orchestrator adds in accuracy vs. cost (LLM calls, latency). All results saved under `eval/results/<run-id>/`.

**Phase 7 — Dashboard.** Streamlit app over `eval/results/`: a run launcher (pick backbone/pipeline-variant/benchmark/sample size, stream progress), a results browser (per-question: question, gold vs. predicted SQL, execution diff, pass/fail, latency, which stage changed the answer), and a comparison view (EX/latency/cost side-by-side across runs). *Verify:* launch locally against Phase 6 results, confirm all views render.

**Phase 8 — Documentation.** `docs/architecture.md` (this design, kept current), `docs/papers_summary.md` (what was borrowed/adapted/dropped from each paper and why — e.g., Enterprise's cross-DB clustering dropped, `EXPLAIN VALIDATE` substituted), `docs/experiments.md` (running log), and a top-level `README.md` with setup + run instructions.

## Verification summary

Each phase has its own gate above (executes without crashing + produces the expected sanity-check signal) before moving to the next. The end-to-end verification is Phase 6 + 7: the dashboard should be able to display, for BIRD/Spider 1.0/Spider 2.0-Snow, an EX comparison between (base writer, finetuned writer) × (with orchestrator, without orchestrator), which directly answers the question this whole project is organized around.
