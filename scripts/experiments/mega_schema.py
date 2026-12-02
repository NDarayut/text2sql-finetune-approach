"""A "hundreds of tables" stress setting built from BIRD itself.

None of our three benchmarks has a schema that overflows the writer's context
(largest: 7,988 DDL tokens), so the harness's schema-linking path has never
run. To measure it we need a database that looks like an enterprise one --
hundreds of tables, thousands of columns -- while keeping BIRD's gold SQL and
scorer. So: each BIRD-dev target database is presented together with every
table of the 69 BIRD-train databases (522 tables / 3,539 columns) as
distractors, ~530 tables in all.

The SQL still executes against the real target database, so a query that
uses a distractor table fails exactly as a hallucinated table would.

Fairness details that matter:
- table order is shuffled (seeded) so target tables carry no positional cue;
- distractor tables get their own distinct-value examples and descriptions,
  so they render exactly like target tables (no "has examples" tell);
- a distractor table whose name collides with a target table (or an earlier
  distractor) is dropped, as are FKs pointing at a dropped/foreign table.
"""

from __future__ import annotations

import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.execution.schema_introspection import DatabaseSchema, TableInfo, introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
from src.schema_index.value_index import _STOP, CompositeValueIndex, ValueIndex, _tokens  # noqa: E402
from src.writer.ddl_prompt import collect_distinct_values  # noqa: E402

TRAIN_ROOT = "data/bird/train/train_databases"
DEV_ROOT = "data/bird/dev_20240627/dev_databases"
CACHE = Path("data/cache/mega")


def _cached(name: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    obj = build()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    tmp.replace(path)
    return obj


def _train_db_ids() -> list[str]:
    return sorted(p.name for p in Path(TRAIN_ROOT).iterdir() if (p / f"{p.name}.sqlite").exists())


def train_parts(verbose: bool = True) -> dict[str, tuple[DatabaseSchema, dict, ValueIndex]]:
    """Per train database: schema, DDL distinct values, value index. Cached."""
    def build():
        ex = SQLiteExecutor(TRAIN_ROOT)
        out = {}
        for db in _train_db_ids():
            if verbose:
                print(f"  distractor source {db}", flush=True)
            schema = introspect(ex, db)
            values = collect_distinct_values(ex, schema, max_values=3)
            vidx = ValueIndex.build(Path(TRAIN_ROOT) / db / f"{db}.sqlite")
            out[db] = (schema, values, vidx)
        return out
    return _cached("train_parts", build)


def shared_distractor_index(parts: dict) -> ValueIndex:
    """One value index over every distractor table, built once and shared by
    all targets (a per-target copy cost ~3GB each and OOM-killed an 11-target
    run at 34GB). Holds each table name's first occurrence in sorted database
    order -- the same tables build_mega keeps -- so a shadowed duplicate never
    contributes values under the kept table's name."""
    def build():
        seen: set[str] = set()
        out = ValueIndex()
        for _db, (schema, _dvals, vidx) in sorted(parts.items()):
            kept = {t.name.lower() for t in schema.tables if t.name.lower() not in seen}
            seen |= kept
            for tn, cn, v in vidx.values:
                if tn.lower() in kept:
                    i = len(out.values)
                    out.values.append((tn, cn, v))
                    out.exact[v.lower()].append(i)
                    for tok in set(_tokens(v)):
                        if tok not in _STOP and len(tok) > 1:
                            out.by_token[tok].append(i)
        out.exact, out.by_token = dict(out.exact), dict(out.by_token)
        return out
    return _cached("shared_distractor_vidx", build)


def build_mega(target: DatabaseSchema, target_values: dict, target_vidx: ValueIndex,
               parts: dict, shared: ValueIndex, seed: int = 0):
    """Returns (mega_schema, distinct_values, value_index, table->source_db)."""
    target_names = {t.name.lower() for t in target.tables}
    taken = set(target_names)
    tables: list[TableInfo] = list(target.tables)
    values = dict(target_values)
    source = {t.name: target.db_id for t in target.tables}
    for db, (schema, dvals, _vidx) in sorted(parts.items()):
        kept = {t.name.lower() for t in schema.tables if t.name.lower() not in taken}
        for t in schema.tables:
            if t.name.lower() not in kept:
                continue
            fks = [fk for fk in t.foreign_keys if fk[1].lower() in kept]
            tables.append(TableInfo(name=t.name, columns=t.columns, foreign_keys=fks))
            source[t.name] = db
        for (tl, cl), v in dvals.items():
            if tl in kept:
                values[(tl, cl)] = v
        taken |= kept
    random.Random(f"{seed}:{target.db_id}").shuffle(tables)
    mega = DatabaseSchema(db_id=target.db_id, tables=tables)
    # Target names shadow same-named distractors, so exclude those from the
    # shared index; everything else in it is exactly the kept distractor set.
    vidx = CompositeValueIndex([(target_vidx, None), (shared, target_names)])
    return mega, values, vidx, source


def build_all(dev_db_ids: list[str], verbose: bool = True):
    """target db_id -> (mega_schema, distinct_values, value_index, source map)."""
    parts = train_parts(verbose)
    dev_ex = SQLiteExecutor(DEV_ROOT)

    def build_dev():
        out = {}
        for db in dev_db_ids:
            schema = introspect(dev_ex, db)
            out[db] = (schema, collect_distinct_values(dev_ex, schema, max_values=3),
                       ValueIndex.build(Path(DEV_ROOT) / db / f"{db}.sqlite"))
        return out
    dev = _cached("dev_parts_" + "_".join(sorted(dev_db_ids))[:120], build_dev)
    shared = shared_distractor_index(parts)
    # per-database value indexes are now folded into `shared`; drop them
    parts = {db: (schema, dvals, None) for db, (schema, dvals, _v) in parts.items()}
    return {db: build_mega(*dev[db], parts, shared) for db in dev_db_ids}


def index_megas(megas: dict, persist_dir: str = "data/indexes/bird_mega", collection: str = "bird_mega"):
    """Column embedding index over every mega schema (db_id = target id)."""
    from src.schema_index.embedding_index import SchemaEmbeddingIndex
    idx = SchemaEmbeddingIndex(persist_dir=persist_dir, collection_name=collection)
    for db, (mega, *_rest) in megas.items():
        n_have = len(idx.collection.get(where={"db_id": db}, include=[])["ids"])
        n_want = sum(len(t.columns) for t in mega.tables)
        if n_have < n_want:
            print(f"  embedding {db}: {n_want} columns", flush=True)
            idx.index_schema(mega)
    return idx
