# Paper Notes: What Was Borrowed, Adapted, or Dropped

## LitE-SQL (Piao, Lee, Park — EACL Findings 2026)

**What it is**: a training recipe for a small fine-tuned model, not an agentic system. Two components:
1. A schema retriever: column embeddings in a vector DB, fine-tuned with a hard-negative supervised contrastive loss (HN-SupCon) that specifically penalizes confusing semantically-similar-but-irrelevant columns.
2. A SQL generator: Qwen2.5-Coder, fine-tuned in two stages — SFT on (question, schema, evidence) → SQL, then RFT (DPO-based) using execution feedback, where failed/succeeded candidate SQL become dispreferred/preferred pairs.

Results: 72.10% EX on BIRD-dev, 88.45% on Spider 1.0-test, with a 7B model — competitive with 175B-200B in-context-learning baselines, at ~25s/query. **No Spider 2.0 evaluation.**

**What we use**: the exact two-stage training recipe (SFT input template, DPO/RFT loss with execution-labeled preference pairs) to produce our **writer** backbone. The HN-SupCon retriever idea seeds our offline embedding index (Phase 2/5).

**What we don't use as-is**: LitE-SQL's inference loop is a single-shot generate + at-most-a-few-retries self-correction. Our system replaces this with the fuller APEX-SQL writer loop (EXPLORE/REFINE/SQL/CONFIRM) — LitE-SQL's contribution is isolated to *how the writer backbone is trained*, not the surrounding pipeline.

## APEX-SQL (Cao, Liao, Sun, Fang, Li, Lam — KDD '26)

**What it is**: a training-free agentic framework built on a hypothesis-verification (H-V) loop, applied twice:
- **Schema linking**: Logical Planning (schema-agnostic abstract plan) → Dual-Pathway Pruning (parallel delete-obviously-irrelevant / keep-obviously-relevant passes) → Semantic Linking (hypothesize each table's functional role) → Parallel Data Profiling (execute real exploratory SQL to verify hypotheses against actual data) → Global Synthesis (final connected schema subset).
- **SQL generation**: Deterministic Guidance Retrieval (keyword-matched library of ~49 SQL best-practice tips) → an EXPLORE/REFINE/SQL/CONFIRM agentic loop, executing candidate SQL and revising based on real errors/results.

Results: 70.7% EX on BIRD-dev, 53.0% EX on Spider 2.0-Snow, using strong backbones (GPT-4o, DeepSeek-V3.2/R1, Claude-4.5-Sonnet, GPT-5). Own ablations show gains scale with backbone capability ("rich get richer") — weaker backbones (GPT-4o) gain ~5 EX points from exploration, stronger ones (DeepSeek-V3.2) gain ~18.

**What we use**: the entire H-V loop structure for our **orchestrator** (schema linking) and the guidance-retrieval + EXPLORE/REFINE/SQL/CONFIRM loop for our **writer**, and its `[CONFIRM]` semantic-fidelity check as half of our unified repair loop.

**What we adapt**: APEX-SQL was only validated with large/frontier backbones; we're running the orchestrator on a 7B general-purpose model (Qwen2.5-7B-Instruct) per hardware/deployability constraints — this is genuinely untested territory, which is why Phase 3 has an explicit verification gate (does pruning/profiling still preserve gold columns at 7B scale) rather than assuming the paper's results transfer down in size.

## Text2SQL-for-Enterprise (Chen et al., LinkedIn — AAE '25)

**What it is**: an industrial system paper (not a BIRD/Spider/Spider2.0 benchmark paper — evaluated on an internal 133-question benchmark). Two main pieces:
1. A **knowledge graph** built from table/column metadata, historical query logs, wikis, code, and domain knowledge, organized via ICA-based user/table clustering across millions of tables, so the system can first narrow "which of our many databases/tables is even relevant to this user."
2. A **Query Writer Agent**: retrieve context → rank context (LLM re-ranks candidate tables/columns) → write query → fix query (a Researcher Agent detects hallucinated tables/columns via Trino's `EXPLAIN ... VALIDATE`, searches the knowledge graph for the right replacement, and feeds a recommendation to a query-fixer LLM).

**What we use**: the four-stage pipeline *shape* (retrieve → rank → write → fix), the idea of multiple retrieval indexes beyond raw schema (example queries, domain knowledge), and the Researcher-Agent hallucination-repair pattern (validate → search-for-replacement → fix) as the other half of our unified repair loop.

**What we deliberately drop**: the ICA-based cross-database/user clustering. That machinery solves "which of millions of tables is relevant to this specific user" — a problem none of our three target benchmarks have, since every BIRD/Spider 1.0/Spider 2.0-Snow question already specifies its one target database. We also can't replicate the knowledge graph's query-log/wiki/user-access inputs, since none of that metadata ships with these benchmarks; our domain-knowledge index instead uses BIRD's evidence field (the closest available equivalent) and is sparse-to-absent for Spider 1.0/2.0.

## Net design decision

The **pipeline** (retrieve → orchestrator H-V loop → write (EXPLORE/REFINE/SQL/CONFIRM) → unified repair) is assembled from APEX-SQL + Enterprise. The **writer backbone** is trained with LitE-SQL's recipe and evaluated head-to-head against a base instruct model inside that same fixed pipeline (see `docs/experiments.md`), rather than assumed to be strictly better — none of the three papers validate this specific combination.
