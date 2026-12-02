"""Arctic-Text2SQL-R1's own inference recipe, as a predict_fn for our runners.

Purpose: a reference arm for "Arctic swapped into our harness". If Arctic scores
X inside our pipeline, this tells us whether X is the model or the harness --
i.e. what the model does when driven the way its authors drove it.

Reproduced from snowflakedb/ArcticTraining (Apache-2.0),
projects/arctic_text2sql_r1/bird_eval/infer.py + eval_open_source_models.py:

- the system/user prompt below, verbatim
- the chat template, then the assistant turn *prefilled* with
  "Let me solve this step by step. \\n<think>" (their code appends this string
  after add_generation_prompt; here via vLLM's continue_final_message)
- BIRD evidence prepended to the question as `evidence + "\\n" + question`
  (their process_dataset.py)
- greedy (temperature 0, n=1), max_tokens 8192 in theirs
- answer = the LAST ```sql fenced block, "" if none (their parse_response)

One deliberate departure: `db_desc` is OUR DDL rendering (src/writer/ddl_prompt,
full database, 3 distinct example values per column) rather than their
OmniSQL-style rendering with BM25-retrieved values. Both are CREATE TABLE with
per-column comments and examples; theirs carries up to 6 values, some matched
against the question. So this arm is "their prompt + decoding, our schema",
and a gap to their published 68.9% may partly be schema rendering.
"""

from __future__ import annotations

import re

import requests

SYSTEM = (
    "You are a data science expert. Below, you are provided with a database schema "
    "and a natural language question. Your task is to understand the schema and "
    "generate a valid SQL query to answer the question."
)

USER_TEMPLATE = """Database Engine:
SQLite

Database Schema:
{db_desc}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
Please provide a detailed chain-of-thought reasoning process and include your thought process within `<think>` tags. Your final answer should be enclosed within `<answer>` tags.

Ensure that your SQL query follows the correct syntax and is formatted as follows:

```sql
-- Your SQL query here
```

Example format:
<think> Step-by-step reasoning, including self-reflection and corrections if necessary. [Limited by 4K tokens] </think>
<answer> Summary of the thought process leading to the final SQL query. [Limited by 1K tokens]

```sql
Correct SQL query here
```
</answer>"""

PREFILL = "Let me solve this step by step. \n<think>"

_SQL_BLOCK = re.compile(r"```sql\s*(.*?)\s*```", re.DOTALL)


def parse_response(text: str) -> str:
    """Their parser: last ```sql block, else empty."""
    blocks = _SQL_BLOCK.findall(text)
    return blocks[-1].strip() if blocks else ""


def make_arctic_native_predict_fn(pool, schema_cache, ddl_cache, max_tokens: int = 8192,
                                  timeout_seconds: float = 900.0):
    def predict(q, executor):
        schema = schema_cache[q.db_id]
        db_desc = ddl_cache.render(schema, None)
        question = f"{q.evidence}\n{q.question}" if q.evidence else q.question
        replica = pool._next()
        payload = {
            "model": replica.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_TEMPLATE.format(db_desc=db_desc, question=question)},
                {"role": "assistant", "content": PREFILL},
            ],
            "add_generation_prompt": False,
            "continue_final_message": True,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        resp = requests.post(f"{replica.base_url}/v1/chat/completions", json=payload,
                             timeout=timeout_seconds)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        text = choice["message"]["content"] or ""
        sql = parse_response(text)
        trace = [f"arctic_native:finish={choice.get('finish_reason')}",
                 f"arctic_native:parsed={'yes' if sql else 'no'}"]
        return sql, 1, 1, trace, [sql] if sql else []

    return predict
