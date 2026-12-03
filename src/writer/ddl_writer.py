"""The post-ablation writer: one LLM call, DDL schema in, reasoned SQL out.

Measured on the stratified 88 (`writer-base`, greedy, no pipeline of any kind):

    bullet schema + JSON output   33.0%   <- what we had
    DDL schema    + JSON output   37.5%
    bullet schema + <think>       37.5%
    DDL schema    + <think>       40.9%   <- this module

The two factors are additive (interaction -1.1%, zero within noise), and 40.9%
is exactly what the full APEX-SQL pipeline scores at 7.3 LLM calls per question.
So this path buys the entire pipeline's contribution for one call.

What is deliberately absent, and why:

    H-V loop    69% of pipeline compute, never beat a plain schema in any
                measurement; DDL now states the FK join graph outright, which
                was its main output.
    REFINE      0% conversion, measured three separate times (base model,
                post-prompt-fix, post-SFT).
    CONFIRM     scored an identical set of 14 questions with and without, at
                21% more LLM calls.
    EXPLORE     undecided, not deleted -- DDL carries example values now, which
                may subsume it. Left out here so its value can be measured as
                an addition rather than assumed.

What is kept: the deterministic repair layer. Every intervention that has worked
on this project replaced a model judgement with a mechanism, and repair is one.
Its value should shrink when the model can read real DDL; that is worth
measuring, not assuming.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.execution.base import SQLExecutor
from src.execution.schema_introspection import DatabaseSchema
from src.llm.client import LLMClient
from src.repair.hallucination import autofix_hallucinations, fix_misquoted_identifiers
from src.schema_index.embedding_index import SchemaEmbeddingIndex
from src.writer.ddl_prompt import (
    DDL_SYSTEM_PROMPT,
    collect_distinct_values,
    ddl_sql_prompt,
    format_schema_ddl,
    parse_think_answer,
)
from src.schema_index.value_index import ValueIndex, render_value_hints
from src.writer.schema_budget import DEFAULT_TOKEN_BUDGET, fit_schema_to_budget
from src.writer.types import WriterResult

# Writer budget, sized for Arctic-Text2SQL-R1-7B: its finished answers average
# ~485 tokens and almost all end under 1,000 (only 9 of 20,928 BIRD samples
# finished between 2K and 4K). What runs past this is a repetition loop with no
# <answer>, which held a 4,096 budget for minutes. 1,536 matched 4,096 on BIRD
# (59.9 vs 59.3, p=0.54) and Spider2-Lite (20/135 both) at 2.2-2.6x the speed.
DEFAULT_MAX_TOKENS = 1536
# Reviser budget: the one its LoRA was trained and measured at.
REVISER_MAX_TOKENS = 1024

# CSC-SQL's defaults (arXiv:2505.13271): N=8 samples, M=8 revisions, top-2
# groups (their Table 5 finds 2 beats 1 and 3), temperature 0.8.
DEFAULT_N_GENERATE = 8
DEFAULT_N_REVISE = 8
DEFAULT_TOP_K_GROUPS = 2
DEFAULT_TEMPERATURE = 0.8
MERGE_SAMPLE_ROWS = 5


def _result_signature(result) -> frozenset:
    """Order-independent multiset of result rows -- the same equality BIRD's
    scorer uses (eval/harness/scoring.exact_match_ex), so two candidates 'agree'
    here exactly when they would score identically.

    A frozenset of (row, count) pairs rather than a sorted tuple: sorting the
    rows raises TypeError the moment a result column mixes NULL with text
    (`'<' not supported between instances of 'str' and 'NoneType'`), which any
    LEFT JOIN or sparse column can produce. Set equality is the multiset
    equality we actually want, and it never compares two rows to each other.
    """
    return frozenset(Counter(tuple(row) for row in result.rows).items())


class DDLSchemaCache:
    """Per-database DDL rendering, built once and reused.

    `collect_distinct_values` issues one bounded query per column, which is
    cheap but not free, and the DDL text itself is identical for every question
    against the same database. Caching turns a per-question cost into a
    per-database one.
    """

    def __init__(self, executor: SQLExecutor, sample_values: int = 3):
        self.executor = executor
        self.sample_values = sample_values
        self._values: dict[str, dict] = {}

    def warm(self, schema: DatabaseSchema) -> None:
        """Populate this database's values now, so no worker thread pays the
        scan mid-run and no two threads populate it concurrently."""
        self.distinct_values(schema)

    def distinct_values(self, schema: DatabaseSchema) -> dict:
        if schema.db_id not in self._values:
            self._values[schema.db_id] = collect_distinct_values(
                self.executor, schema, max_values=self.sample_values
            )
        return self._values[schema.db_id]

    def render(self, schema: DatabaseSchema, final_schema: dict[str, list[str]] | None) -> str:
        return format_schema_ddl(schema, final_schema, self.distinct_values(schema))


def repair_sql(sql: str, schema: DatabaseSchema, final_schema: dict[str, list[str]]) -> tuple[str, list[str]]:
    """The deterministic repair layer: fix identifiers in place rather than
    describing the problem to the model and asking for a new query (which is
    REFINE, which converts at 0%)."""
    notes: list[str] = []
    sql, quoted = fix_misquoted_identifiers(sql, schema)
    if quoted:
        notes.append(f"requoted:{quoted}")
    sql, fixed = autofix_hallucinations(sql, schema, final_schema)
    if fixed:
        notes.append(f"autofixed:{fixed}")
    return sql, notes


def _effective_schema(schema: DatabaseSchema, final_schema: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Repair needs an explicit table->columns map; None means the whole DB."""
    if final_schema is not None:
        return final_schema
    return {t.name: [c.name for c in t.columns] for t in schema.tables}


@dataclass
class ResultGroup:
    """Candidates that returned identical rows, i.e. one distinct answer."""

    sql: str  # representative: the earliest-sampled member
    votes: int
    result: object  # ExecutionResult of the representative
    first_index: int


def group_by_result(
    sqls: list[str], executor: SQLExecutor, db_id: str, memo: dict | None = None
) -> tuple[list[ResultGroup], list[str]]:
    """Groups candidates by executed result, largest group first.

    Grouping is by result, not SQL text -- the same equality BIRD's scorer uses
    -- so two differently-written queries returning the same rows reinforce each
    other instead of splitting the vote. Non-executing candidates never form a
    group, so a broken query can never win. Ties break toward the earliest
    sampled candidate.

    Returns (groups, every distinct SQL seen) -- the second is what the harness
    scores for oracle-over-candidates.

    memo, when given, maps SQL -> result and is read and filled, so a caller
    grouping a growing sample (adaptive sampling) executes each query once.
    """
    candidates: list[str] = []
    counts: Counter = Counter()
    first_seen: dict = {}
    representative: dict = {}
    results: dict = {}

    for i, sql in enumerate(sqls):
        if not sql:
            continue
        if sql not in candidates:
            candidates.append(sql)
        if memo is not None and sql in memo:
            result = memo[sql]
        else:
            result = executor.execute(sql, db_id=db_id)
            if memo is not None:
                memo[sql] = result
        if not result.success:
            continue
        signature = _result_signature(result)
        counts[signature] += 1
        if signature not in representative:
            representative[signature] = sql
            first_seen[signature] = i
            results[signature] = result

    groups = [
        ResultGroup(representative[s], counts[s], results[s], first_seen[s])
        for s in sorted(counts, key=lambda s: (-counts[s], first_seen[s]))
    ]
    return groups, candidates


def _format_rows(group: ResultGroup, max_rows: int = MERGE_SAMPLE_ROWS) -> str:
    """Renders a candidate's execution result for the merge prompt.

    The row count is shown separately from the sample rows because the two
    candidates in a merge often differ precisely in cardinality -- one aggregates
    where the other does not -- and truncated samples alone would hide that.
    """
    result = group.result
    columns = ", ".join(result.columns) if getattr(result, "columns", None) else "?"
    rows = result.rows[:max_rows]
    body = "\n".join(f"    {row}" for row in rows) or "    (no rows)"
    more = f"\n    ... ({len(result.rows) - max_rows} more rows)" if len(result.rows) > max_rows else ""
    return f"  columns: {columns}\n  {len(result.rows)} row(s) returned:\n{body}{more}"


def merge_revision_prompt(
    question: str,
    evidence: str | None,
    schema_text: str,
    groups: list[ResultGroup],
) -> list[dict]:
    """CSC-SQL's merge-revision template: both candidates, both result sets, and
    a request to reason before answering.

    This is the one place the system asks the model to judge its own output, and
    it is included because the *input* is different from REFINE's. REFINE said
    "here is your wrong SQL, fix it" -- the model's opinion of its own work,
    which measured 0% conversion three times. This says "here are two different
    answers and the rows each actually returned, which one does the question
    ask for?" -- external, deterministic evidence, and a discrimination task.

    The candidates are labelled by vote count, which is real information -- the
    model should know which answer sampling favoured -- but the prompt
    deliberately does not tell it to prefer the leader, since the whole reason
    this stage exists is that the leader is sometimes wrong.
    """
    evidence_line = f"\nHint: {evidence}" if evidence else ""
    # The prose has to agree with how many candidates are actually rendered.
    # Showing three blocks under text that says "two" is a contradiction the
    # model has to resolve before it can even start comparing, and it would
    # confound any measurement of what the extra candidate is worth. The n=2
    # wording is reproduced exactly, so runs at the default stay comparable
    # with every result recorded before this became configurable.
    count_word = {2: "Two", 3: "Three", 4: "Four", 5: "Five",
                  6: "Six", 7: "Seven", 8: "Eight"}.get(len(groups), str(len(groups)))
    compare_phrase = "the two candidates" if len(groups) == 2 else "the candidates"
    all_wrong_phrase = "both are wrong" if len(groups) == 2 else "all of them are wrong"
    blocks = []
    for i, group in enumerate(groups, 1):
        blocks.append(
            f"Candidate {i} ({group.votes} vote(s)):\n"
            f"  SQL: {group.sql}\n"
            f"{_format_rows(group)}"
        )
    candidates_text = "\n\n".join(blocks)

    user = f"""Database schema:

{schema_text}

Question: {question}{evidence_line}

{count_word} different SQL queries were written for this question. They return \
different results, so at most one of them is right:

{candidates_text}

Compare {compare_phrase} against the question and against the rows each one \
actually returned. Work out which interpretation the question asks for -- check \
the join path, the filters, the aggregation, and whether the number of rows \
returned matches what the question wants. Reason inside <think> </think> tags.

Then give the single correct SQLite query inside <answer> </answer> tags. It may \
be one of the candidates unchanged, or a corrected query if {all_wrong_phrase}.

<think>"""
    return [
        {"role": "system", "content": DDL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _pick_by_vote(
    sqls: list[str], executor: SQLExecutor, db_id: str
) -> tuple[str, str, list[str]]:
    """Largest result group's representative, or -- when nothing executed -- the
    first parsed candidate, so the harness scores a real (wrong) query rather
    than an empty string, which would conflate "generated nothing" with
    "generated something broken"."""
    groups, candidates = group_by_result(sqls, executor, db_id)
    if not groups:
        return (candidates[0] if candidates else ""), "no_executable_candidate", candidates
    return groups[0].sql, f"vote:{groups[0].votes}/{len(sqls)}", candidates


def run_ddl_writer(
    client: LLMClient,
    executor: SQLExecutor,
    schema: DatabaseSchema,
    question: str,
    evidence: str | None = None,
    ddl_cache: DDLSchemaCache | None = None,
    embedding_index: SchemaEmbeddingIndex | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    retrieval_top_k: int = 25,
    n_generate: int = DEFAULT_N_GENERATE,
    n_revise: int = DEFAULT_N_REVISE,
    top_k_groups: int = DEFAULT_TOP_K_GROUPS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    reviser_client: LLMClient | None = None,
    linker: str = "column",
    value_index: ValueIndex | None = None,
    value_hints: bool = False,
    n_first: int = 0,
) -> WriterResult:
    """DDL in, repaired SQL out, via CSC-SQL's corrective self-consistency.

    Sample N -> group by executed result -> if the groups disagree, hand the top
    two (both SQLs *with the rows each returned*) to a merge-revision call
    producing M candidates -> vote. Two vLLM requests at most, not N+M round
    trips: n sequences share one prefill.

    Grouping is by result, not SQL text -- the same equality BIRD's scorer uses
    -- so two differently-written queries returning identical rows reinforce
    each other instead of splitting the vote.

    Repair runs on every sample *before* grouping. Otherwise a query that our
    deterministic repair would have fixed counts as non-executing, forms no
    group, and silently loses its vote.

    n_generate=1 degenerates to a single greedy call: one sample, one group, the
    unanimous branch returns it, and revision never runs. That is the
    pre-CSC system, reachable by a constant rather than by a mode.

    reviser_client, when given, serves the merge-revision call from a separate
    model. The two roles are different jobs -- writing SQL from a schema versus
    choosing between two executed answers -- and CSC-SQL trains them separately,
    pairing a 7B generator with a 3B reviser. Defaults to `client`, so a single
    served model remains the ordinary case.
    """
    reviser = reviser_client or client
    cache = ddl_cache or DDLSchemaCache(executor)
    stage_trace: list[str] = []
    calls = 0

    final_schema, note = fit_schema_to_budget(
        schema=schema,
        question=question,
        evidence=evidence,
        render=lambda fs: cache.render(schema, fs),
        embedding_index=embedding_index,
        token_budget=token_budget,
        retrieval_top_k=retrieval_top_k,
        linker=linker,
        value_index=value_index,
    )
    stage_trace.append(note)
    schema_text = cache.render(schema, final_schema)
    repair_scope = _effective_schema(schema, final_schema)

    # Value-level linking for the writer: cells the question names, spelled as
    # stored, restricted to what the writer can see. Off by default.
    hints_text = ""
    if value_hints and value_index is not None:
        visible = {t.lower(): {c.lower() for c in cols} for t, cols in repair_scope.items()}
        hits = [h for h in value_index.match(question, evidence, top_k=10)
                if h.column.lower() in visible.get(h.table.lower(), ())]
        hints_text = render_value_hints(hits)
        stage_trace.append(f"value_hints:{len(hits)}")

    def generate(messages: list[dict], n: int, model: LLMClient | None = None,
                 token_cap: int | None = None) -> list[str]:
        response = (model or client).chat(
            messages,
            # a single sample has nothing to be diverse against, so take the
            # mode of the distribution rather than a draw from it
            temperature=temperature if n > 1 else 0.0,
            max_tokens=token_cap or max_tokens,
            n=n,
        )
        out = []
        for text in response.texts:
            sql = parse_think_answer(text)
            if not sql:
                continue
            sql, notes = repair_sql(sql, schema, repair_scope)
            stage_trace.extend(notes)
            out.append(sql)
        return out

    # Stage 1 -- sample and group
    writer_prompt = ddl_sql_prompt(question, evidence, schema_text, hints_text)
    if 0 < n_first < n_generate:
        # Adaptive self-consistency: draw n_first samples; if every one parses,
        # executes and returns the same rows, the remaining samples could only
        # join that group or form a minority -- answer now and skip them (and
        # revision, which needs two groups). Otherwise draw the rest and carry
        # on exactly as with n_generate up front. Simulated on the stored
        # Arctic BIRD run (scripts/experiments/adaptive_sampling_sim.py,
        # k=4): stops on 56% of questions, EX +0.13pp (+19/-17), 28% fewer
        # writer samples.
        sampled = generate(writer_prompt, n_first)
        calls += 1
        executed: dict = {}
        groups, candidates = group_by_result(sampled, executor, schema.db_id, executed)
        if len(sampled) == n_first and len(groups) == 1 and groups[0].votes == n_first:
            stage_trace.append(f"csc:sampled{n_first}/{n_first}:groups1:[{n_first}]")
            stage_trace.append("csc:adaptive_stop:skipped_rest_and_revision")
            return WriterResult(
                sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
                num_exploration_rounds=1, stage_trace=stage_trace,
                candidate_sqls=candidates,
            )
        sampled += generate(writer_prompt, n_generate - n_first)
    else:
        # identical SQL strings are common when samples agree: run each once
        executed = {}
        sampled = generate(writer_prompt, n_generate)
    calls += 1
    groups, candidates = group_by_result(sampled, executor, schema.db_id, executed)
    stage_trace.append(
        f"csc:sampled{len(sampled)}/{n_generate}:groups{len(groups)}"
        f":{[g.votes for g in groups]}"
    )

    if not groups:
        # Nothing executed. Return a real (wrong) query rather than an empty
        # string, so the harness scores "generated something broken" distinctly
        # from "generated nothing".
        stage_trace.append("csc:no_executable_candidate")
        return WriterResult(
            sql=candidates[0] if candidates else "", confirmed=False,
            num_llm_calls=calls, num_exploration_rounds=1,
            stage_trace=stage_trace, candidate_sqls=candidates,
        )

    # The paper returns directly when the samples agree -- there is no second
    # group to merge against, so revision could only introduce error. The rate
    # at which this fires is also the diversity measurement CSC is gated on, so
    # the system reports its own applicability.
    if len(groups) < 2:
        stage_trace.append("csc:unanimous:skipped_revision")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=1, stage_trace=stage_trace,
            candidate_sqls=candidates,
        )

    # Stage 2 -- merge-revise the top-k groups
    top = groups[:top_k_groups]
    revisions = generate(
        merge_revision_prompt(question, evidence, schema_text, top), n_revise,
        model=reviser,
        # max_tokens sizes the *writer's* reasoning budget; the reviser keeps
        # the budget it was trained and measured at.
        token_cap=REVISER_MAX_TOKENS,
    )
    calls += 1
    for sql in revisions:
        if sql not in candidates:
            candidates.append(sql)

    if not revisions:
        stage_trace.append("csc:revision_unparseable:fell_back_to_top1")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=2, stage_trace=stage_trace,
            candidate_sqls=candidates, pre_revision_sql=groups[0].sql,
        )

    # Stage 3 -- vote over the revisions
    revision_groups, _ = group_by_result(revisions, executor, schema.db_id)
    if not revision_groups:
        # Every revision is broken. The pre-revision leader executed cleanly, so
        # keep it rather than returning a query known not to run. Revision can
        # never replace a working query with a broken one.
        stage_trace.append("csc:revisions_unexecutable:kept_top1")
        return WriterResult(
            sql=groups[0].sql, confirmed=True, num_llm_calls=calls,
            num_exploration_rounds=2, stage_trace=stage_trace,
            candidate_sqls=candidates, pre_revision_sql=groups[0].sql,
        )

    chosen = revision_groups[0]
    changed = chosen.sql != groups[0].sql
    stage_trace.append(
        f"csc:revised:{chosen.votes}/{len(revisions)}:"
        f"{'changed_answer' if changed else 'kept_top1'}"
    )
    return WriterResult(
        sql=chosen.sql, confirmed=True, num_llm_calls=calls,
        num_exploration_rounds=2, stage_trace=stage_trace,
        candidate_sqls=candidates, pre_revision_sql=groups[0].sql,
    )
