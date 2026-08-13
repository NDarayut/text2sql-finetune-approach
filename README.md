# Text-to-SQL: writer-base + SFT reviser

A two-model Text-to-SQL pipeline: a 7B writer generates SQL against a
deterministically-derived schema, a 3B reviser (SFT-trained) resolves
disagreement when the writer's own samples don't agree on an answer.

- **Full write-up, current benchmark numbers**: [`docs/artifacts/leaderboard.html`](docs/artifacts/leaderboard.html)
- **What the model actually receives at inference time** (literal prompt, DDL derivation): [`docs/artifacts/system_overview.html`](docs/artifacts/system_overview.html)

## How it works

Per question:

1. **Introspect** the target SQLite database — tables, columns, dtypes,
   primary/foreign keys — via `PRAGMA` queries. Cached per database.
   (`src/execution/schema_introspection.py`)
2. **Render DDL**: `CREATE TABLE` statements with dtypes, `PRIMARY KEY`,
   `FOREIGN KEY`, column descriptions as comments, and up to 3 distinct
   sample values per column from a bounded scan. Cached per database.
   (`src/writer/ddl_prompt.py`)
3. **Fit to budget**: if the rendered DDL exceeds the token budget, narrow it
   by embedding retrieval plus deterministic PK/FK injection; otherwise hand
   over the full schema. (`src/writer/schema_budget.py`)
4. **Generate** (CSC-style corrective self-consistency): the writer samples
   N candidate queries, each is executed and grouped by result. If every
   sample agrees, that's the answer — one LLM call. If they disagree, the
   two largest disagreeing groups (each with the rows it actually returned)
   go to the **reviser**, which picks or merges a final answer — a second
   call. (`src/writer/ddl_writer.py`)
5. **Repair**, deterministically: requote misquoted identifiers, resolve
   hallucinated table/column names against the real schema, fix backticked
   literals — unambiguous matches only, applied before grouping so a
   repairable query doesn't lose its vote for a cosmetic mistake.
   (`src/repair/hallucination.py`)
6. **Execute** and return.

Entry point: `src/pipeline.py::make_predict_fn(writer_client, reviser_client, ...)`.

## Setup

```bash
uv sync
```

You need two local model servers (this project targets 2x16GB GPUs; see the
serve scripts for the exact vLLM flags used):

```bash
# Writer: Qwen2.5-Coder-7B-Instruct-AWQ, GPU 1, port 8000
bash scripts/serve_writer.sh

# Reviser: Qwen2.5-Coder-3B-Instruct + SFT LoRA adapter, GPU 0, port 8001
ADAPTER=/path/to/sft-reviser-adapter bash scripts/serve_reviser_sft.sh
```

The reviser script expects an `adapter_config.json` at `$ADAPTER` (default
`out/sft-reviser`) — that adapter isn't shipped in this repo; train your own
or point `ADAPTER` at wherever you keep one.

## Usage

```python
from src.llm.client import LLMClient
from src.execution.sqlite_adapter import SQLiteExecutor
from src.pipeline import make_predict_fn
from eval.harness.types import Question

writer = LLMClient(base_url="http://localhost:8000/v1", model="writer-base")
reviser = LLMClient(base_url="http://localhost:8001/v1", model="reviser")

predict_fn = make_predict_fn(writer_client=writer, reviser_client=reviser)

executor = SQLiteExecutor("/path/to/your.sqlite")
question = Question(qid="q1", db_id="your_db", question="How many rows are in the orders table?", gold_sql="")

sql, num_calls, num_rounds, trace, candidates, pre_revision_sql = predict_fn(question, executor)
print(sql)
```

## Project layout

| Path | Purpose |
|---|---|
| `src/pipeline.py` | Entry point — wires the stages above into `predict_fn` |
| `src/execution/` | Schema introspection + SQLite/Snowflake execution adapters |
| `src/writer/` | DDL rendering, schema-budget fit, the generation call |
| `src/repair/` | Deterministic identifier repair |
| `src/schema_index/` | Embedding-based schema retrieval (only used when a schema exceeds the token budget) |
| `src/llm/` | vLLM-backed client |
| `scripts/serve_writer.sh`, `scripts/serve_reviser_sft.sh` | Model serving |
