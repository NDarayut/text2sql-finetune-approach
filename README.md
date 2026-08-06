# Text-to-SQL System

A Text-to-SQL system targeting BIRD, Spider 1.0, and Spider 2.0-Snow, built by combining:

- **Pipeline shape**: [APEX-SQL](research_framework/APEX-SQL.pdf)'s agentic hypothesis-verification loop (schema linking + SQL generation, both grounded by executing real exploratory SQL) and [Text2SQL-for-Enterprise](research_framework/Text2SQL-For-Enterprise.pdf)'s retrieve→rank→write→fix pipeline structure and index types.
- **Writer training**: [LitE-SQL](research_framework/LitE-SQL.pdf)'s two-stage fine-tuning recipe (SFT + DPO-based execution-feedback reinforcement), applied to produce one of two interchangeable "writer" backbones (base vs. fine-tuned), so the fine-tuning's actual contribution can be measured empirically inside a fixed pipeline rather than assumed.

See `docs/architecture.md` for the full design and `docs/papers_summary.md` for what was borrowed/adapted/dropped from each paper and why.

## Setup

```bash
# Python env (uv-managed)
uv sync

# Datasets
bash scripts/download_bird.sh
bash scripts/download_spider1.sh
# Spider 2.0-Snow requires manual Snowflake setup: see scripts/setup_spider2_snow.md
```

## Project layout

| Path | Purpose |
|---|---|
| `src/execution/` | DB execution adapters (SQLite for BIRD/Spider 1.0, Snowflake for Spider 2.0-Snow) |
| `src/schema_index/` | Offline embedding / example-query / domain-knowledge indexes |
| `src/pipeline.py` | The system: one path, one LLM call per question (see `docs/architecture.md`) |
| `src/writer/` | DDL rendering, schema-budget fit, the generation call |
| `src/repair/` | Deterministic identifier repair |
| `scripts/experiments/` | Unmeasured hypotheses, deliberately outside `src/` |
| `src/llm/` | Unified local-model client interface (vLLM-backed) |
| `training/` | LitE-SQL retriever/SFT/RFT fine-tuning scripts |
| `eval/` | Benchmark loaders, EX scoring, run harness, stored results |
| `dashboard/` | Streamlit app for launching runs and browsing/comparing results |

## Running a benchmark

The harness and both SQLite-backed benchmarks (BIRD, Spider 1.0) are verified working end to end. There's no real prediction pipeline yet (Phases 2-5), so for now `eval/runner.py` only supports a trivial or oracle `predict_fn` for sanity-checking — real model-backed predictions land as later phases complete.

```python
from eval.runner import run_benchmark, trivial_baseline
from src.execution.sqlite_adapter import SQLiteExecutor

ex = SQLiteExecutor("data/bird/dev_20240627/dev_databases")
run_id = run_benchmark("bird", "data/bird", ex, predict_fn=trivial_baseline, sample_size=20)
```

Results land in `eval/results/<run_id>/` as `predictions.jsonl` (per-question) and `summary.json` (aggregate EX/latency).

## Dashboard

```bash
uv run streamlit run dashboard/app.py
```

(Filled in as Phase 7 lands.)
