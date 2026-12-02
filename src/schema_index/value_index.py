"""Value-level schema linking: find the database cells a question refers to.

Column-level linking (`linking.py`) answers "which columns", and on our
benchmarks the whole schema already fits, so it has nothing to do. What the
writer still has to *guess* is the literal: that the county is stored as
'Amador' and not 'Amador County', that a status is 'Active', that a team is
'Sacramento Kings'. The DDL comments show only 3 distinct example values per
column, so any other value is invisible to it.

This is the step CodeS (BM25 over cell values), OmniSQL / Arctic-Text2SQL-R1
(question-matched values in column comments), CHESS (LSH entity retrieval) and
the DANKE keyword-search paper in papers/ all share, and the one our harness
lacks. It is deliberately mechanical -- string matching against the real
database, no model call -- per the project rule that mechanism beats judgement.

Build once per database (distinct short text values -> (table, column)), then
per question: case-insensitive exact n-gram hits first, then near-matches on
the rarest shared token, scored with difflib. stdlib only.
"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

MAX_VALUE_CHARS = 64          # longer cells are prose (descriptions, bodies), not filter values
MAX_DISTINCT_PER_COLUMN = 100_000
SCAN_LIMIT = 300_000          # rows scanned per column; BIRD-train has multi-GB tables
COMMON_TOKEN_CUTOFF = 500     # tokens shared by more values than this are useless for lookup
FUZZY_THRESHOLD = 0.88

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'\-][a-z0-9]+)*")
_STOP = set("""a an the of in on at to for by with from and or not no is are was were be been
being do does did has have had what which who whom whose when where why how many much
more most less least than then that this these those there their them they it its as
all any each every some per list name names give show find among between over under
into out up down about after before during only also same other such both either
what's whats one two first second number count total average highest lowest top
please tell me i you we he she his her our your yes""".split())


@dataclass(frozen=True)
class ValueHit:
    table: str
    column: str
    value: str
    score: float      # 1.0 exact, else difflib ratio
    matched: str      # the question span that matched


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _evidence_text(evidence: str) -> str:
    """BIRD-style evidence mixes prose with SQL ("MAX(SUM(home_team_goal))").
    Function names and snake_case identifiers are schema/SQL vocabulary, not
    values the question mentions; left in, `MAX` matched every player called
    'Max' in a 445-table schema. Quoted literals are kept."""
    evidence = re.sub(r"\b[A-Za-z_]+(?=\s*\()", " ", evidence)
    return re.sub(r"\b\w*_\w*\b", " ", evidence)


def _is_numeric(text: str) -> bool:
    return bool(re.fullmatch(r"[\d.,\-/: %$]+", text))


class ValueIndex:
    def __init__(self) -> None:
        self.values: list[tuple[str, str, str]] = []           # (table, column, value)
        self.exact: dict[str, list[int]] = defaultdict(list)    # lower value -> ids
        self.by_token: dict[str, list[int]] = defaultdict(list)

    @classmethod
    def build(cls, sqlite_path: str | Path, tables: set[str] | None = None,
              scan_limit: int = SCAN_LIMIT) -> "ValueIndex":
        """Index one SQLite file. `tables` (lower-cased names) restricts which
        tables are read -- used when only part of a database is in play."""
        idx = cls()
        conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        try:
            names = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            for table in names:
                if tables is not None and table.lower() not in tables:
                    continue
                cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                for _, col, dtype, *_ in cols:
                    if any(t in (dtype or "").upper() for t in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DATE", "TIME", "BLOB")):
                        continue
                    try:
                        rows = conn.execute(
                            f'SELECT DISTINCT v FROM (SELECT "{col}" AS v FROM "{table}" LIMIT {scan_limit}) '
                            f'WHERE typeof(v)=\'text\' AND length(v) BETWEEN 2 AND {MAX_VALUE_CHARS} '
                            f'LIMIT {MAX_DISTINCT_PER_COLUMN}').fetchall()
                    except sqlite3.Error:
                        continue
                    for (v,) in rows:
                        v = v.strip()
                        if len(v) < 2 or _is_numeric(v):
                            continue
                        i = len(idx.values)
                        idx.values.append((table, col, v))
                        idx.exact[v.lower()].append(i)
                        for tok in set(_tokens(v)):
                            if tok not in _STOP and len(tok) > 1:
                                idx.by_token[tok].append(i)
        finally:
            conn.close()
        return idx

    @classmethod
    def merge(cls, parts: list["ValueIndex"]) -> "ValueIndex":
        """One index over several (e.g. a target database plus distractors)."""
        out = cls()
        for part in parts:
            offset = len(out.values)
            out.values.extend(part.values)
            for k, ids in part.exact.items():
                out.exact[k].extend(i + offset for i in ids)
            for k, ids in part.by_token.items():
                out.by_token[k].extend(i + offset for i in ids)
        return out

    def locate(self, value: str) -> list[tuple[str, str]]:
        """Which (table, column) pairs hold this exact value, case-insensitive."""
        return [(self.values[i][0], self.values[i][1]) for i in self.exact.get(value.lower(), [])]

    def match(self, question: str, evidence: str | None = None, top_k: int = 10,
              max_ngram: int = 5, exclude_tables: set[str] | None = None) -> list[ValueHit]:
        """Cells the question refers to, best first. exclude_tables (lower-cased
        names) are never returned -- used when this index is shared and some of
        its tables are shadowed in the schema at hand."""
        text = question + (" " + _evidence_text(evidence) if evidence else "")
        # Quoted spans are the strongest signal a value is meant literally.
        spans = {m.strip() for m in re.findall(r"['\"]([^'\"]{2,64})['\"]", text)}
        toks = _tokens(text)
        for n in range(max_ngram, 0, -1):
            for i in range(len(toks) - n + 1):
                gram = toks[i:i + n]
                if n == 1 and (gram[0] in _STOP or len(gram[0]) < 3 or gram[0].isdigit()):
                    continue
                if gram[0] in _STOP and gram[-1] in _STOP:
                    continue
                spans.add(" ".join(gram))

        best: dict[int, ValueHit] = {}

        def offer(i: int, score: float, span: str) -> None:
            if i not in best or score > best[i].score:
                t, c, v = self.values[i]
                if exclude_tables and t.lower() in exclude_tables:
                    return
                best[i] = ValueHit(t, c, v, score, span)

        for span in spans:
            low = span.lower()
            for i in self.exact.get(low, []):
                offer(i, 1.0, span)
            # near-matches: candidates sharing the span's rarest informative token
            span_toks = [t for t in _tokens(low) if t not in _STOP and len(t) > 2]
            if not span_toks:
                continue
            rare = min(span_toks, key=lambda t: len(self.by_token.get(t, ())) or 10**9)
            cands = self.by_token.get(rare, ())
            if not cands or len(cands) > COMMON_TOKEN_CUTOFF:
                continue
            for i in cands:
                v = self.values[i][2].lower()
                if v == low:
                    continue
                r = SequenceMatcher(None, low, v).ratio()
                if r >= FUZZY_THRESHOLD:
                    offer(i, r, span)

        return _rank(best.values(), top_k)


def _rank(hits, top_k: int) -> list[ValueHit]:
    """Exact before fuzzy, longer matched spans first (a 3-word hit is far less
    likely to be coincidence than a 1-word one), then shorter values; one hit
    per (table, column, value)."""
    ranked = sorted(hits, key=lambda h: (-h.score, -len(h.matched.split()), len(h.value), h.table, h.column))
    out, seen = [], set()
    for h in ranked:
        key = (h.table, h.column, h.value.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= top_k:
            break
    return out


class CompositeValueIndex:
    """Several ValueIndexes queried as one, without copying them.

    For a large deployment the per-database indexes are big; when many
    schemas share most of their tables (here: every stress-test schema shares
    the same 500 distractor tables) one shared index plus a small per-schema
    one keeps memory at 1x instead of Nx. Each part may exclude table names
    that are shadowed in this particular schema."""

    def __init__(self, parts: list[tuple[ValueIndex, set[str] | None]]):
        self.parts = parts

    def locate(self, value: str) -> list[tuple[str, str]]:
        out = []
        for idx, excl in self.parts:
            out.extend(tc for tc in idx.locate(value) if not excl or tc[0].lower() not in excl)
        return out

    def match(self, question: str, evidence: str | None = None, top_k: int = 10,
              max_ngram: int = 5) -> list[ValueHit]:
        hits = []
        for idx, excl in self.parts:
            hits.extend(idx.match(question, evidence, top_k=top_k, max_ngram=max_ngram,
                                  exclude_tables=excl))
        return _rank(hits, top_k)


def render_value_hints(hits: list[ValueHit]) -> str:
    """Prompt block listing matched cells, grouped per column. Empty if none."""
    if not hits:
        return ""
    by_col: dict[tuple[str, str], list[str]] = defaultdict(list)
    for h in hits:
        by_col[(h.table, h.column)].append(h.value)
    lines = [f'- "{t}"."{c}": ' + ", ".join(repr(v) for v in vals) for (t, c), vals in by_col.items()]
    return ("Database values that match words in the question (exact spelling as stored; "
            "use them only if relevant):\n" + "\n".join(lines))
