"""Decides whether a database's schema fits the writer's context, and narrows
it only when it does not.

This is schema linking's demoted role. Across Phases 3-5 it was justified as an
*accuracy* mechanism, and it never earned that: the H-V loop cost ~69% of the
pipeline's LLM calls and never beat handing over a plain schema. Meanwhile all
11 BIRD-dev databases render to at most 7,988 DDL tokens, comfortably inside a
16k context -- so on this benchmark narrowing can only lose information.

What linking *is* needed for is Spider 2.0-Snow, whose enterprise schemas do not
fit any context. So the rule here is mechanical rather than judgemental: render
the full schema, measure it, and narrow only if it exceeds the budget. On BIRD
this is a no-op; on a large schema it degrades gracefully instead of failing.

Narrowing uses embedding retrieval plus deterministic PK/FK injection
(`schema_index.linking.retrieval_only_schema`). The H-V loop that used to do
this was retired: its judgement stages never paid for themselves, and the join
keys it was meant to find are read straight off the schema.
"""

from __future__ import annotations

import threading

from src.execution.schema_introspection import DatabaseSchema
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.schema_index.linking import retrieval_only_schema
from src.schema_index.table_linker import link_tables_to_budget, table_token_costs
from src.schema_index.value_index import ValueIndex

# Narrowing strategies. "column" is the original top-k-columns path and stays
# the default; "table" is the budget-filling table-level linker
# (schema_index.table_linker), selected explicitly until measured end to end.
LINKERS = ("column", "table")

# Per-schema memo: the full-schema token count and per-table costs depend only
# on the schema, not the question, so pay them once per database instead of
# per question. Keyed by id() -- schemas live for the whole run in the
# runners' schema_cache.
_memo: dict[tuple[int, str], object] = {}
_memo_lock = threading.Lock()


def _memoized(schema: DatabaseSchema, key: str, compute):
    k = (id(schema), key)
    with _memo_lock:
        if k in _memo:
            return _memo[k]
    value = compute()
    with _memo_lock:
        _memo.setdefault(k, value)
        return _memo[k]

# Leaves room in a 16k context for the question, the reasoning the writer emits
# (~500 tokens measured on arm D) and a margin for the chat template.
DEFAULT_TOKEN_BUDGET = 10_000

# Fallback ratio when no tokenizer is available. Deliberately conservative
# (real DDL measured ~3.3 chars/token) so the estimate over- rather than
# under-counts and we narrow slightly too eagerly instead of overflowing.
_CHARS_PER_TOKEN = 3.0

_tokenizer = None
_tokenizer_failed = False


def estimate_tokens(text: str, model: str = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ") -> int:
    """Token count for `text`, using the real tokenizer when it loads and a
    character heuristic when it does not. Cached across calls -- this runs once
    per database, not per question, but the tokenizer load is the expensive
    part either way."""
    global _tokenizer, _tokenizer_failed
    if _tokenizer is None and not _tokenizer_failed:
        try:
            from transformers import AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(model)
        except Exception:
            _tokenizer_failed = True
    if _tokenizer is not None:
        return len(_tokenizer(text)["input_ids"])
    return int(len(text) / _CHARS_PER_TOKEN)


def fit_schema_to_budget(
    schema: DatabaseSchema,
    question: str,
    evidence: str | None,
    render: callable,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    retrieval_top_k: int = 25,
    linker: str = "column",
    value_index: ValueIndex | None = None,
) -> tuple[dict[str, list[str]] | None, str]:
    """Returns (final_schema, trace_note).

    final_schema is None when the whole database fits, which callers should
    treat as "render everything" rather than as a failure -- None and "every
    table with every column" are the same thing to the renderer, but None
    records that no narrowing decision was made.

    `render` is the schema renderer the caller will actually use
    (e.g. a lambda closing over ddl_prompt.format_schema_ddl), so the budget is
    measured against the real prompt text rather than an approximation of it.
    """
    full_tokens = _memoized(schema, "full", lambda: estimate_tokens(render(None)))
    if full_tokens <= token_budget:
        return None, f"schema:full:{full_tokens}tok"

    if embedding_index is None:
        # No retriever available and the schema does not fit. Hand over the
        # full schema anyway and say so: a truncated schema silently missing
        # the gold table is a worse failure than an overlong prompt, which at
        # least fails loudly at the server.
        return None, f"schema:over_budget_no_index:{full_tokens}tok"

    if linker == "table":
        costs = _memoized(schema, "table_costs",
                          lambda: table_token_costs(schema, render, estimate_tokens))
        narrowed, _hits, note = link_tables_to_budget(
            schema=schema, question=question, evidence=evidence,
            embedding_index=embedding_index, table_costs=costs,
            token_budget=token_budget, value_index=value_index,
        )
        return narrowed, f"{note}:from:{full_tokens}tok"
    if linker != "column":
        raise ValueError(f"unknown linker {linker!r}; expected one of {LINKERS}")

    narrowed = retrieval_only_schema(
        schema=schema,
        question=question,
        evidence=evidence,
        embedding_index=embedding_index,
        top_k=retrieval_top_k,
    )
    narrowed_tokens = estimate_tokens(render(narrowed))
    n_cols = sum(len(c) for c in narrowed.values())
    return narrowed, (
        f"schema:narrowed:{full_tokens}->{narrowed_tokens}tok:"
        f"{len(narrowed)}tables/{n_cols}cols"
    )
