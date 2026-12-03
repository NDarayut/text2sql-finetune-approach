"""Adaptive self-consistency in run_ddl_writer: stop after the first draw only
when every sample parses, executes and agrees; otherwise draw the rest."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.llm.client import LLMClient, LLMResponse  # noqa: E402
from src.writer.ddl_writer import run_ddl_writer  # noqa: E402

A = "SELECT name FROM t WHERE id = 1"
B = "SELECT name FROM t WHERE id = 2"


class ScriptedClient(LLMClient):
    """Returns the next scripted batch of SQLs per call, recording n."""

    def __init__(self, batches):
        self.batches = list(batches)
        self.ns: list[int] = []

    def chat(self, messages, temperature=0.0, max_tokens=1024, json_mode=False, n=1):
        self.ns.append(n)
        sqls = self.batches.pop(0)
        assert len(sqls) == n
        texts = [f"<think>x</think><answer>{s}</answer>" for s in sqls]
        return LLMResponse(text=texts[0], texts=texts)


def _db(tmp_path):
    d = tmp_path / "toy"
    d.mkdir()
    con = sqlite3.connect(d / "toy.sqlite")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, "a"), (2, "b")])
    con.commit()
    con.close()
    ex = SQLiteExecutor(tmp_path)
    return ex, introspect(ex, "toy")


def test_stops_when_first_draw_unanimous(tmp_path):
    ex, schema = _db(tmp_path)
    client = ScriptedClient([[A] * 4])
    r = run_ddl_writer(client, ex, schema, "q", n_first=4)
    assert client.ns == [4]
    assert r.sql == A and r.num_llm_calls == 1
    assert "csc:adaptive_stop:skipped_rest_and_revision" in r.stage_trace


def test_draws_rest_when_first_draw_disagrees(tmp_path):
    ex, schema = _db(tmp_path)
    # first draw splits 3:1 -> draw 4 more; total 7 A vs 1 B -> revision runs
    # (two groups), reviser returns A.
    client = ScriptedClient([[A, A, A, B], [A] * 4, [A] * 8])
    r = run_ddl_writer(client, ex, schema, "q", n_first=4)
    assert client.ns == [4, 4, 8]
    assert r.sql == A
    assert any(t.startswith("csc:sampled8/8:groups2") for t in r.stage_trace)


def test_draws_rest_when_a_sample_is_broken(tmp_path):
    ex, schema = _db(tmp_path)
    client = ScriptedClient([[A, A, A, "SELECT nope FROM t"], [A] * 4])
    r = run_ddl_writer(client, ex, schema, "q", n_first=4)
    assert client.ns == [4, 4]  # 7 agree, one broken -> one group, unanimous, no revision
    assert "csc:unanimous:skipped_revision" in r.stage_trace


def test_off_by_default(tmp_path):
    ex, schema = _db(tmp_path)
    client = ScriptedClient([[A] * 8])
    run_ddl_writer(client, ex, schema, "q")
    assert client.ns == [8]
