"""Deterministic, keyword-matched guidance retrieval -- APEX-SQL's ~49-tip
library of SQL best-practice reminders, adapted to a smaller hand-curated
set covering the pitfalls most common on BIRD/Spider-style questions over
SQLite. Kept deterministic (no embedding call) per the paper's own design:
this is meant to be cheap, always-available grounding handed to the writer
alongside the schema, not a retrieval step that can itself fail.
"""

from __future__ import annotations

# (keywords, tip). A tip is included if the question or evidence contains any
# of its keywords (case-insensitive substring match).
TIPS: list[tuple[list[str], str]] = [
    (["highest", "lowest", "most", "least", "top", "maximum", "minimum", "max", "min"],
     "For superlatives ('highest', 'most', ...), prefer ORDER BY <col> DESC/ASC LIMIT 1 over MAX()/MIN() "
     "when you also need to return other columns from that same row."),
    (["average", "avg", "mean"],
     "AVG() in SQLite ignores NULLs automatically -- do not add an explicit NULL filter unless the "
     "question implies zeros should also be excluded."),
    (["percentage", "percent", "ratio", "proportion", "%"],
     "Percentages are typically CAST(SUM(CASE WHEN <condition> THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, "
     "or a SUM(...)/SUM(...) ratio when the evidence defines it that way -- check the evidence text for the "
     "exact formula before assuming one."),
    (["how many", "count", "number of"],
     "Use COUNT(DISTINCT <col>) instead of COUNT(<col>) when duplicate rows from a JOIN could otherwise "
     "inflate the count."),
    (["between", "range", "from", "to"],
     "Date/numeric ranges: use BETWEEN or explicit >= / <= — do not use = for a range described in the question."),
    (["date", "year", "month", "day", "born", "birth"],
     "SQLite has no native DATE type in these benchmarks -- dates are usually stored as TEXT. Use "
     "strftime('%Y', col) or substr(col, 1, 4)-style extraction rather than assuming a DATE function works."),
    (["name of", "list the", "which", "who"],
     "When the question asks for a name/label rather than an id, make sure the SELECT list returns the "
     "human-readable column (e.g. name), not just the foreign-key id, even if the id is what you filter/join on."),
    (["and", "both"],
     "'X and Y' in a filter condition on the SAME column usually means the row must satisfy both, which is "
     "impossible for a single-valued column -- check whether it actually means two separate rows/conditions "
     "(possibly needing a self-join or IN/OR) rather than a single AND clause."),
    (["each", "per", "every", "group"],
     "'for each X' implies GROUP BY X -- make sure every non-aggregated column in the SELECT list is also "
     "in the GROUP BY, or SQLite will silently pick an arbitrary row."),
    (["not", "except", "without", "excluding"],
     "Negation ('not', 'without', 'except') is often safer as NOT EXISTS / LEFT JOIN ... WHERE x IS NULL "
     "than NOT IN, which silently returns no rows if the subquery contains any NULL."),
    (["like", "contains", "starts with", "name"],
     "String matching against a name/text column: match the evidence's exact casing/spelling in the literal, "
     "and prefer an exact = match over LIKE unless the question explicitly implies partial matching."),
]

# Always included, regardless of question content -- these are broadly
# applicable pitfalls (not situational ones like the TIPS above), including
# the misquoted-identifier bug found in Phase 4's baseline run: single vs.
# backtick quoting is a schema-formatting issue, not something a question's
# keywords would hint at, so it can't be conditionally matched the way the
# other tips are.
ALWAYS_TIPS = [
    "Only reference tables and columns that appear in the schema given to you -- never invent names.",
    "Join tables via their actual foreign-key relationships, not by matching column names alone.",
    "Avoid SELECT * -- select only the columns actually needed to answer the question.",
    "Column/table names containing spaces, parentheses, or other special characters MUST be quoted with "
    "backticks, e.g. `Free Meal Count (K-12)` -- NOT single quotes ('Free Meal Count (K-12)'), which "
    "SQLite treats as a string literal, not a column reference, and will silently produce a wrong answer "
    "with no error.",
]


def retrieve_guidance(question: str, evidence: str | None = None, max_tips: int = 6) -> list[str]:
    text = f"{question} {evidence or ''}".lower()
    matched = [tip for keywords, tip in TIPS if any(kw in text for kw in keywords)]
    return list(ALWAYS_TIPS) + matched[:max_tips]
