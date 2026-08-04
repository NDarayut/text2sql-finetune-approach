"""Loads BIRD's per-database column documentation.

BIRD ships a `database_description/<table>.csv` per database, giving each
column a human-readable name, a prose description, and (often) a
`value_description` enumerating the valid values and what they mean. None of
this is recoverable from the SQLite file itself, and until now none of it was
being used.

It matters twice over, both measured on a fixed 50-question BIRD sample:

1. Retrieval. Indexing columns *with* these descriptions took schema-linking
   SRR from 14% to 46% at top-25 (NSR 59.8% -> 84.4%) with no change of
   embedding model. Column names alone are often opaque abbreviations
   (`EdOpsName`, `NumTstTakr`, `StatusType`) that share no tokens with how a
   question phrases the same concept; the description text is what closes
   that vocabulary gap. Swapping in a larger embedding model (bge-base,
   bge-large, e5-base) was tried first and helped far less -- bge-large
   actually scored *worse* than bge-small -- so the missing signal was the
   document payload, not model capacity.

2. Value grounding. `value_description` frequently spells out a column's
   encoding (e.g. StatusType's Active/Closed/Merged, or a Y/N-vs-T/F flag),
   which is exactly what the writer otherwise guesses at when it skips its
   EXPLORE step and emits `Virtual = 'Yes'` against a column encoded 'T'/'F'.

Parsed leniently: the CSVs are inconsistently encoded (UTF-8 BOM and Latin-1
both occur) and some rows have blank or duplicated fields, so anything
unreadable is skipped rather than raised -- a missing description should
degrade retrieval slightly, never break introspection.
"""

from __future__ import annotations

import csv
import glob
import os

# value_description prose can run to several hundred characters; truncated so a
# single verbose column can't dominate the embedded document or the schema prompt
MAX_VALUE_DESC_CHARS = 300


def load_bird_descriptions(db_root: str, db_id: str) -> dict[tuple[str, str], tuple[str, str]]:
    """Returns {(table_lower, column_lower): (column_description, value_description)}.

    Returns an empty dict when the database ships no description directory
    (e.g. Spider), so callers can apply it unconditionally.
    """
    out: dict[tuple[str, str], tuple[str, str]] = {}
    pattern = os.path.join(db_root, db_id, "database_description", "*.csv")
    for path in glob.glob(pattern):
        table = os.path.splitext(os.path.basename(path))[0]
        rows = _read_rows(path)
        for row in rows:
            original = (row.get("original_column_name") or "").strip()
            if not original:
                continue
            readable = (row.get("column_name") or "").strip()
            prose = (row.get("column_description") or "").strip()
            value_desc = (row.get("value_description") or "").strip()
            # drop a "readable name" that just restates the raw column name
            parts = [p for p in (readable, prose) if p and p.lower() != original.lower()]
            # ...and avoid emitting the same text twice when it repeats the prose
            if len(parts) == 2 and parts[0].lower() in parts[1].lower():
                parts = parts[1:]
            out[(table.lower(), original.lower())] = (
                "; ".join(parts),
                value_desc[:MAX_VALUE_DESC_CHARS],
            )
    return out


def _read_rows(path: str) -> list[dict]:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=encoding, newline="") as fh:
                return list(csv.DictReader(fh))
        except (UnicodeDecodeError, csv.Error):
            continue
    return []
