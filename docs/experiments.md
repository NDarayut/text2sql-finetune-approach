# Experiment Log

Running record of what's been implemented, what's been run, and decisions made along the way. Update this as each phase's verification gate is passed (see `docs/architecture.md` for the phase list and gates).

## Phase 0 — Environment & data acquisition

- [ ] `uv` env created (Python 3.12, chosen over 3.10 because `chromadb`'s `onnxruntime` dependency has no cp310 wheel for the pinned version)
- [ ] Dependencies installed (`uv sync`)
- [ ] BIRD dev set downloaded (`scripts/download_bird.sh`)
- [ ] Spider 1.0 downloaded (`scripts/download_spider1.sh`)
- [ ] Spider 2.0-Snow: Snowflake account provisioned, sample DBs loaded (`scripts/setup_spider2_snow.md`)
- [ ] Verify: trivial query executes against one BIRD db and one Spider 1.0 db

## Phase 1 — Eval harness

- [x] `eval/harness/types.py`, `loaders.py` (BIRD, Spider 1.0, Spider 2.0-Snow), `scoring.py` (exact + relaxed EX)
- [x] `eval/runner.py` with pluggable `predict_fn`, trivial-baseline default
- [ ] Verify: trivial baseline (`SELECT 1`) run against a BIRD sample scores near-0% EX with no crashes
- Note: Spider 2.0-Snow's relaxed-match scorer (`scoring.py::relaxed_match_ex`) is a best-effort reimplementation — replace with the upstream Spider2 repo's official scorer once cloned, per the note in that file.
- Note: `loaders.load_spider2_snow` assumes a `spider2-snow.jsonl` manifest shape that needs confirming against the actual xlang-ai/Spider2 repo layout once cloned.

## Phase 2 — Offline indexing

(not started)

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
