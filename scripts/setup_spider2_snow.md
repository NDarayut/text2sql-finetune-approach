# Setting up Spider 2.0-Snow

Spider 2.0-Snow is the Snowflake-dialect subset of Spider 2.0 (the benchmark APEX-SQL evaluates on). Unlike BIRD and Spider 1.0, it is **not** a self-contained SQLite drop-in — questions are answered against real (sample) Snowflake warehouses, so execution requires an actual Snowflake connection. This cannot be safely scripted end-to-end because it needs your own credentials; follow these steps manually.

## 1. Get the benchmark repo and data

```bash
cd data
git clone https://github.com/xlang-ai/Spider2.git spider2
```

The Snow subset lives under `spider2/spider2-snow/` — it includes the question set, gold SQL, and per-database documentation/metadata (check `resource/documents/` in that repo for what's available; this determines how much of the Enterprise-paper-style domain-knowledge index we can actually populate for this benchmark).

## 2. Get Snowflake access

You need a Snowflake account that can host/read the sample databases Spider 2.0-Snow references:

- Sign up for a [Snowflake free trial](https://signup.snowflake.com/) (30 days, includes credits) if you don't have an account.
- Follow the data-loading instructions in `spider2/spider2-snow/README.md` to populate the sample databases referenced by the benchmark (the repo provides scripts/instructions for this — do not improvise a different loading process, since column/table names must match the benchmark's gold SQL exactly).

## 3. Store credentials

Create `data/spider2-snow/.env` (already gitignored) with:

```
SNOWFLAKE_ACCOUNT=<account_identifier>
SNOWFLAKE_USER=<username>
SNOWFLAKE_PASSWORD=<password>
SNOWFLAKE_WAREHOUSE=<warehouse_name>
SNOWFLAKE_ROLE=<role>
```

`src/execution/snowflake_adapter.py` (Phase 0/1 execution layer) reads these via `python-dotenv` — do not hardcode credentials in configs or commit them.

## 4. Scope for first pass

Per the plan, start with the same reduced subset APEX-SQL itself evaluates on (their BIRD-Dev-style 120-147 case subsamples) rather than the full Spider 2.0-Snow set (547 cases) — full-set runs are expensive in both Snowflake compute and LLM calls, and should only happen after the pipeline is validated on the small subset.

## 5. Verify

Once loaded, confirm connectivity and one gold query execution:

```bash
uv run python -c "
from src.execution.snowflake_adapter import SnowflakeExecutor
ex = SnowflakeExecutor()
print(ex.execute('SELECT CURRENT_VERSION()'))
"
```

(This script is created in Phase 0/1 alongside the SQLite execution adapters for BIRD/Spider 1.0.)
