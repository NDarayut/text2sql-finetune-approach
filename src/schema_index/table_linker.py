"""Budget-filling, table-level schema linking for schemas that do not fit.

The existing narrowing path (`linking.retrieval_only_schema`) keeps the top-25
*columns* by embedding similarity plus PK/FK keys. That is LitE-SQL's setting,
but LitE-SQL pairs it with a generator fine-tuned on retrieved schemas; ours
reads a full schema. And our own Phase 3 measurement located where linking
loses recall: table-level pruning kept 84-89% strict recall, while the
*column*-narrowing stages cost 32-41pp. So this linker decides at table
granularity and keeps whole tables wherever the budget allows.

Mechanism, no model calls (project rule: mechanism over judgement):

1. Table score from column retrieval: each table scores by its best few
   column similarities (a table with several relevant columns outranks one
   with a single lucky hit).
2. Value evidence (CodeS / CHESS / the DANKE keyword-search paper): a table
   holding a cell value the question mentions gets a bonus. This is what finds
   tables referenced only implicitly ("orders from 'Acme'").
3. Table-name lexical match bonus.
4. FK bridging (DANKE's Steiner-tree view synthesis, simplified to shortest
   paths): when a table is added, the tables on the shortest FK path to the
   already-selected set come with it, so a join is always expressible. Join
   keys never resemble the question, so retrieval alone cannot find them.
   Tables FK-adjacent to the selection also get a priority bonus.
5. Seed with the top few tables by score, then greedy-fill (with the
   adjacency prior) until the token budget is spent, using per-table costs. A
   table too wide to take whole (> wide_fraction of the budget) is narrowed to
   its retrieved/value-hit columns plus keys, including columns other tables'
   FKs reference.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque

from src.execution.schema_introspection import DatabaseSchema
from src.schema_index.linking import schema_key_columns
from src.schema_index.value_index import ValueHit, ValueIndex

_WORD = re.compile(r"[A-Za-z][a-z]*|[0-9]+")


def _name_tokens(name: str) -> set[str]:
    toks = {t.lower() for t in _WORD.findall(name.replace("_", " "))}
    return toks | {t[:-1] for t in toks if t.endswith("s") and len(t) > 3}


def _question_tokens(text: str) -> set[str]:
    toks = {t.lower() for t in re.findall(r"[A-Za-z]+", text)}
    return toks | {t[:-1] for t in toks if t.endswith("s") and len(t) > 3}


def fk_graph(schema: DatabaseSchema) -> dict[str, set[str]]:
    by_lower = {t.name.lower(): t.name for t in schema.tables}
    g: dict[str, set[str]] = defaultdict(set)
    for t in schema.tables:
        for _, ref_table, _ in t.foreign_keys:
            ref = by_lower.get(ref_table.lower())
            if ref and ref != t.name:
                g[t.name].add(ref)
                g[ref].add(t.name)
    return g


def _bridge(graph: dict[str, set[str]], start: str, targets: set[str], max_hops: int) -> list[str]:
    """Intermediate tables on the shortest FK path from start to any target."""
    if not targets or start in targets:
        return []
    prev = {start: None}
    q = deque([(start, 0)])
    while q:
        node, d = q.popleft()
        if d >= max_hops:
            continue
        for nb in graph.get(node, ()):
            if nb in prev:
                continue
            prev[nb] = node
            if nb in targets:
                path, cur = [], prev[nb]
                while cur is not None and cur != start:
                    path.append(cur)
                    cur = prev[cur]
                return path
            q.append((nb, d + 1))
    return []


def link_tables_to_budget(
    schema: DatabaseSchema,
    question: str,
    evidence: str | None,
    embedding_index,
    table_costs: dict[str, int],
    token_budget: int,
    value_index: ValueIndex | None = None,
    retrieve_k: int = 150,
    max_bridge_hops: int = 2,
    wide_fraction: float = 0.5,
    adjacency_bonus: float = 0.5,
    n_seeds: int = 2,
    explain: dict | None = None,
) -> tuple[dict[str, list[str]], list[ValueHit], str]:
    """Returns (final_schema, value_hits_on_selected_tables, trace_note).

    table_costs: estimated prompt tokens per table rendered whole (precompute
    once per schema -- see `table_token_costs`).

    explain, when a dict is passed, is filled with the decision record:
    "scores" {table: {"retrieval", "value", "name"}} and "steps", one entry
    per table considered, in order: {"table", "phase" (seed|expand),
    "via" (score|join), "priority", "bridges", "cost", "accepted"}."""
    by_lower = {t.name.lower(): t for t in schema.tables}
    cands = embedding_index.retrieve(question, db_id=schema.db_id, evidence=evidence, top_k=retrieve_k)

    col_sims: dict[str, list[float]] = defaultdict(list)
    retrieved_cols: dict[str, list[str]] = defaultdict(list)
    for c in cands:
        t = by_lower.get(str(c["table"]).lower())
        if t is None:
            continue
        col_sims[t.name].append(1.0 - float(c["distance"]))
        retrieved_cols[t.name].append(c["column"])

    score: dict[str, float] = {}
    parts: dict[str, dict[str, float]] = defaultdict(lambda: {"retrieval": 0.0, "value": 0.0, "name": 0.0})
    for t, sims in col_sims.items():
        s = sorted(sims, reverse=True)[:3]
        score[t] = s[0] + 0.5 * (s[1] if len(s) > 1 else 0) + 0.25 * (s[2] if len(s) > 2 else 0)
        parts[t]["retrieval"] = score[t]

    hits: list[ValueHit] = []
    value_cols: dict[str, set[str]] = defaultdict(set)
    if value_index is not None:
        for h in value_index.match(question, evidence, top_k=30):
            t = by_lower.get(h.table.lower())
            if t is None:
                continue
            hits.append(h)
            value_cols[t.name].add(h.column)
            strong = h.score == 1.0 and (len(h.matched.split()) > 1 or len(h.matched) >= 6)
            # one bonus per table, its best hit: a common word matching several
            # cells (a first name 'Max' in four columns) must not add up
            parts[t.name]["value"] = max(parts[t.name]["value"], 0.3 if strong else 0.1)
        for t, p in parts.items():
            if p["value"]:
                score[t] = score.get(t, 0.0) + p["value"]

    qtok = _question_tokens(question + " " + (evidence or ""))
    for t in schema.tables:
        if _name_tokens(t.name) & qtok:
            score[t.name] = score.get(t.name, 0.0) + 0.2
            parts[t.name]["name"] += 0.2

    graph = fk_graph(schema)
    keys = schema_key_columns(schema)
    # schema_key_columns covers PKs and the *referencing* side of each FK. A
    # narrowed table must also keep the columns other tables' FKs point *at*
    # (cards.uuid, referenced by rulings/legalities), or no join into it can be
    # written. Measured: the dominant column miss on card_games.
    for t in schema.tables:
        for _, ref_table, ref_col in t.foreign_keys:
            ref = by_lower.get(ref_table.lower())
            if ref is not None and ref_col:
                keys.setdefault(ref.name, set()).add(ref_col)
    wide_cap = int(token_budget * wide_fraction)

    def cols_for(table: str) -> tuple[list[str], int]:
        t = by_lower[table.lower()]
        full = [c.name for c in t.columns]
        cost = table_costs.get(t.name, 0)
        if cost <= wide_cap:
            return full, cost
        keep = set(retrieved_cols.get(t.name, [])) | value_cols.get(t.name, set()) | keys.get(t.name, set())
        cols = [c for c in full if c in keep]
        return cols, int(cost * len(cols) / max(1, len(full))) + 20

    # Greedy fill with a connectivity prior: a table FK-adjacent to what is
    # already selected gets `adjacency_bonus`. The tables one question needs
    # form a connected join graph, so a neighbour of the best table is a far
    # better bet than an unconnected table of similar text similarity --
    # measured: every table-level miss on the first 60 BIRD-dev questions was
    # an FK neighbour of a selected table, displaced by unconnected distractors.
    #
    # Seeding: the top `n_seeds` tables by their own score go in first, before
    # any adjacency bonus applies. Without it the first pick decides the
    # domain: a hockey table ranked #1 for "league with the most goals" made
    # every hockey neighbour outrank the football `Match` table ranked #2, and
    # the budget filled with hockey. Seeds keep several candidate regions of
    # the join graph alive, and expansion then grows from all of them.
    selected: dict[str, list[str]] = {}
    used = 0
    rejected: set[str] = set()

    steps: list[dict] = []

    def try_add(table: str, phase: str = "seed", via: str = "score", priority: float = 0.0) -> bool:
        nonlocal used
        add = [table] + [b for b in _bridge(graph, table, set(selected), max_bridge_hops) if b not in selected]
        plan = {a: cols_for(a) for a in add}
        cost = sum(c for _, c in plan.values())
        ok = used + cost <= token_budget
        steps.append({"table": table, "phase": phase, "via": via, "priority": round(priority, 4),
                      "bridges": add[1:], "cost": cost, "accepted": ok})
        if not ok:
            rejected.add(table)  # a smaller, lower-ranked table may still fit
            return False
        for a, (cols, _) in plan.items():
            selected[a] = cols
        used += cost
        return True

    for table in sorted(score, key=lambda t: (-score[t], t))[:n_seeds]:
        if table not in selected:
            try_add(table, "seed", "score", score[table])

    while True:
        frontier = {n for t in selected for n in graph.get(t, ())} - set(selected)
        pool = (set(score) | frontier) - set(selected) - rejected
        if not pool:
            break
        table = max(pool, key=lambda t: (score.get(t, 0.0) + (adjacency_bonus if t in frontier else 0.0), t))
        try_add(table, "expand", "join" if table in frontier else "score",
                score.get(table, 0.0) + (adjacency_bonus if table in frontier else 0.0))

    if explain is not None:
        explain["scores"] = {t: dict(v) for t, v in parts.items()}
        explain["steps"] = steps
        explain["budget"] = token_budget
        explain["used"] = used

    order = {t.name: i for i, t in enumerate(schema.tables)}
    final = {t: selected[t] for t in sorted(selected, key=lambda x: order[x])}
    kept_hits = [h for h in hits if h.table in final and h.column in final[h.table]]
    n_cols = sum(len(c) for c in final.values())
    return final, kept_hits, f"schema:table_linked:{len(final)}tables/{n_cols}cols:~{used}tok"


def table_token_costs(schema: DatabaseSchema, render, count_tokens) -> dict[str, int]:
    """Tokens each table costs rendered alone, whole. render(final_schema)->str."""
    costs = {}
    for t in schema.tables:
        costs[t.name] = count_tokens(render({t.name: [c.name for c in t.columns]})) + 2
    return costs
