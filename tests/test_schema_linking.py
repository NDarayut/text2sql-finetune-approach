"""Unit tests for value-level and table-level schema linking.

Tiny synthetic fixtures; no GPU, no embedding model, no benchmark data.
Run: uv run --extra dev pytest tests/
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.execution.schema_introspection import ColumnInfo, DatabaseSchema, TableInfo  # noqa: E402
from src.schema_index.table_linker import link_tables_to_budget  # noqa: E402
from src.schema_index.value_index import ValueIndex, render_value_hints  # noqa: E402
from src.writer.ddl_prompt import ddl_sql_prompt, format_schema_ddl  # noqa: E402


# --- value index -------------------------------------------------------------

def _make_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE schools (CDSCode TEXT PRIMARY KEY, County TEXT, StatusType TEXT, Enrollment INTEGER);
        INSERT INTO schools VALUES ('01', 'Amador', 'Active', 10), ('02', 'Los Angeles', 'Closed', 20),
                                   ('03', 'Alameda', 'Active', 30);
        CREATE TABLE academies (name TEXT);
        INSERT INTO academies VALUES ('St. Mary''s Academy');
        CREATE TABLE notes (id INTEGER, body TEXT);
        INSERT INTO notes VALUES (1, '%s');
    """ % ("x" * 200))
    conn.commit()
    conn.close()
    return path


def test_value_index_exact_and_multiword(tmp_path):
    idx = ValueIndex.build(_make_db(tmp_path / "t.sqlite"))
    hits = idx.match("How many active schools are in Los Angeles county?")
    found = {(h.table, h.column, h.value) for h in hits}
    assert ("schools", "County", "Los Angeles") in found
    assert ("schools", "StatusType", "Active") in found
    assert idx.locate("amador") == [("schools", "County")]


def test_value_index_fuzzy_and_skips_prose(tmp_path):
    idx = ValueIndex.build(_make_db(tmp_path / "t.sqlite"))
    # near-match via a shared word: punctuation/spelling variants of a
    # multi-word value (single-word typos with no shared token are not sought)
    hits = idx.match("Students of St Marys Academy")
    assert any(h.value == "St. Mary's Academy" and h.score < 1.0 for h in hits)
    # long free text is not indexed as a filter value
    assert all(t != "notes" for t, _, _ in idx.values)


def test_value_index_ignores_sql_in_evidence(tmp_path):
    conn = sqlite3.connect(tmp_path / "p.sqlite")
    conn.executescript("CREATE TABLE players (firstName TEXT); INSERT INTO players VALUES ('Max'), ('Sum');")
    conn.commit(); conn.close()
    idx = ValueIndex.build(tmp_path / "p.sqlite")
    assert idx.match("Which league scored most?", "most goals refers to MAX(SUM(home_team_goal))") == []
    assert idx.match("Who is called Max?", None)  # a plain mention still matches


def test_value_index_merge(tmp_path):
    a = ValueIndex.build(_make_db(tmp_path / "a.sqlite"))
    b = ValueIndex.build(_make_db(tmp_path / "b.sqlite"))
    m = ValueIndex.merge([a, b])
    assert len(m.values) == len(a.values) + len(b.values)
    assert len(m.locate("Amador")) == 2


def test_render_value_hints():
    assert render_value_hints([]) == ""
    idx = ValueIndex()
    idx.values.append(("schools", "County", "Amador"))
    idx.exact["amador"].append(0)
    text = render_value_hints(idx.match("schools in Amador"))
    assert '"schools"."County"' in text and "'Amador'" in text


def test_prompt_unchanged_without_hints():
    base = ddl_sql_prompt("Q?", "hint", "DDL")
    assert ddl_sql_prompt("Q?", "hint", "DDL", "") == base
    assert "matched values" in ddl_sql_prompt("Q?", "hint", "DDL", "matched values")[1]["content"]


# --- table linker ------------------------------------------------------------

def _col(name, pk=False):
    return ColumnInfo(name=name, dtype="TEXT", is_primary_key=pk)


def _schema() -> DatabaseSchema:
    """`Match` joins to `League`; `Goalies` is an unconnected look-alike."""
    return DatabaseSchema(db_id="db", tables=[
        TableInfo("League", [_col("id", True), _col("name")]),
        TableInfo("Match", [_col("id", True), _col("league_id"), _col("season"), _col("home_team_goal")],
                  foreign_keys=[("league_id", "League", "id")]),
        TableInfo("Goalies", [_col("playerID", True), _col("year"), _col("GA")]),
        TableInfo("Wide", [_col("uuid", True)] + [_col(f"c{i}") for i in range(40)]),
        TableInfo("Rulings", [_col("id", True), _col("uuid"), _col("text")],
                  foreign_keys=[("uuid", "Wide", "uuid")]),
    ])


class FakeIndex:
    """Stands in for SchemaEmbeddingIndex: fixed column similarities."""

    def __init__(self, sims: dict[tuple[str, str], float]):
        self.sims = sims

    def retrieve(self, question, db_id, evidence=None, top_k=25):
        ranked = sorted(self.sims.items(), key=lambda kv: -kv[1])[:top_k]
        return [{"table": t, "column": c, "is_primary_key": False, "distance": 1 - s}
                for (t, c), s in ranked]


COSTS = {"League": 50, "Match": 100, "Goalies": 100, "Wide": 900, "Rulings": 60}


def test_fk_neighbour_pulled_in_by_adjacency():
    # League has no textual similarity at all; it is reachable only by its FK.
    idx = FakeIndex({("Match", "home_team_goal"): 0.8, ("Match", "season"): 0.7,
                     ("Goalies", "GA"): 0.79})
    final, _, note = link_tables_to_budget(_schema(), "league with most goals", None, idx,
                                           COSTS, token_budget=260, n_seeds=1)
    assert "Match" in final and "League" in final
    assert note.startswith("schema:table_linked")


def test_budget_respected_and_whole_tables_kept():
    idx = FakeIndex({("Match", "season"): 0.9, ("Goalies", "GA"): 0.85, ("League", "name"): 0.5})
    final, _, _ = link_tables_to_budget(_schema(), "q", None, idx, COSTS, token_budget=200)
    assert sum(COSTS[t] for t in final) <= 200
    for t, cols in final.items():
        if COSTS[t] <= 100:
            assert len(cols) == len(next(x for x in _schema().tables if x.name == t).columns)


def test_wide_table_keeps_referenced_join_column():
    # Wide (900 tok) exceeds half the 1000 budget, so it is narrowed -- but
    # Rulings.uuid references Wide.uuid, which must survive the narrowing.
    schema = _schema()
    schema.tables[3].columns[0].is_primary_key = False  # not a PK: only the FK makes it a key
    idx = FakeIndex({("Wide", "c3"): 0.9, ("Rulings", "text"): 0.85})
    final, _, _ = link_tables_to_budget(schema, "q", None, idx, COSTS, token_budget=1000)
    assert "Wide" in final and "uuid" in final["Wide"] and "c3" in final["Wide"]
    assert len(final["Wide"]) < 41


def test_narrowed_render_handles_implicit_fk_target():
    schema = DatabaseSchema(db_id="db", tables=[
        TableInfo("a", [_col("id", True)]),
        TableInfo("b", [_col("a_id")], foreign_keys=[("a_id", "a", None)]),  # REFERENCES a (implicit PK)
    ])
    ddl = format_schema_ddl(schema, {"a": ["id"], "b": ["a_id"]})
    assert 'CREATE TABLE "b"' in ddl
