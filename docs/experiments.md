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

(not started)

- Open question to resolve empirically here: does a 7B general-purpose orchestrator (Qwen2.5-7B-Instruct) preserve gold columns through the pruning/profiling stages at a rate comparable to APEX-SQL's paper (which only validates 7B+ *frontier-tier* backbones)? If SRR is materially worse, options to try before upsizing the model: simplify the H-V loop's prompt complexity, reduce the number of dual-pathway pruning batches, or add few-shot examples to the JSON-structured steps.

## Phase 4 — Writer + repair (base backbone)

(not started)

## Phase 5 — LitE-SQL fine-tuning

(not started)

## Phase 6 — Comparative evaluation

(not started)

Planned comparison matrix once runnable:

| Writer | Orchestrator | BIRD-dev EX | Spider 1.0-dev EX | Spider 2.0-Snow EX | Avg latency |
|---|---|---|---|---|---|
| base | none (Tier 0 only) | | | | |
| base | full H-V loop | | | | |
| LitE-SQL-tuned | none (Tier 0 only) | | | | |
| LitE-SQL-tuned | full H-V loop | | | | |

## Phase 7 — Dashboard

(not started)

## Phase 8 — Documentation

(not started — this file, `architecture.md`, and `papers_summary.md` are living documents updated throughout, not a final step)
