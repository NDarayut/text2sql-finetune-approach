"""Run Aicser's Community Edition text-to-SQL harness on our benchmarks.

Purpose: an A/B in which the *harness* is the only variable. Same model
(Qwen2.5-Coder-7B-Instruct-AWQ, base weights, served as ``writer-base``), same
questions, same databases, same scorer. Only the code between "question in" and
"SQL out" differs.

What runs is Aicser's own ``TextToSqlService.generate()``, unmodified, fetched
at a pinned commit. It is AGPL-3.0, so it is downloaded into the gitignored
``data/cache/aicser/<sha>/`` at runtime rather than vendored into this repo.
Only the service's *dependencies* are swapped, through the constructor
injection points the class already has:

- ``data_service``    -> returns our introspected SQLite schema (name + type only,
                         which is all their ``render_schema`` reads)
- ``provider_keys_fn`` -> a fixed BYOK entry naming our served model
- ``access_check_fn``  -> always allowed
- ``completion``       -> POSTs *their* messages and temperature to our vLLM,
                         adding nothing (no max_tokens, no prompt edits)

Their pipeline, as shipped: one call at temperature 0 with the schema rendered
as ``- table(col:type, ...)`` plus a JOIN PATHS line inferred from shared id-like
column names; extract SQL; read-only check; ``bind_sql_to_schema`` and, if it
finds unbound identifiers, one repair call. 1-2 calls per question. It never
executes SQL, so it has no execution feedback, sampling, or voting.

BIRD's evidence hint has no slot in their API. Per the agreed protocol it is
appended to the question text, the way a user would type it, so both harnesses
see the same information.

The public repo's richer NL2SQL agent lives in a private EE submodule and is
NOT what this measures.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import itertools
import sys
import threading
import types
import urllib.request
from pathlib import Path

import requests

AICSER_REPO = "Aicser-Platform/aicser"
AICSER_SHA = "8f4ab63b3e640640774a92a80c1810156180b1b8"
HARNESS_ID = f"aicser-ce@{AICSER_SHA[:7]}"

# path in their repo -> sha256 of the file at AICSER_SHA (filled on first fetch,
# then enforced; a mismatch means the pin is not what was benchmarked)
_FILES = {
    "server/src/shared/sql_schema_bind.py": None,
    "server/src/modules/ai/services/text_to_sql_service.py": None,
}
CACHE_DIR = Path("data/cache/aicser") / AICSER_SHA

_lock = threading.Lock()
_module = None


def _fetch() -> dict[str, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for repo_path in _FILES:
        local = CACHE_DIR / Path(repo_path).name
        if not local.exists():
            url = f"https://raw.githubusercontent.com/{AICSER_REPO}/{AICSER_SHA}/{repo_path}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            local.write_bytes(data)
        out[repo_path] = local
    manifest = CACHE_DIR / "SHA256SUMS"
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.values()}
    if manifest.exists():
        recorded = dict(line.split("  ", 1)[::-1] for line in manifest.read_text().splitlines() if line)
        if recorded != sums:
            raise RuntimeError(f"aicser cache does not match recorded hashes: {recorded} vs {sums}")
    else:
        manifest.write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
    return out


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_package(name: str) -> None:
    """Make `name` importable as a dotted path without touching our real `src`
    package's attributes beyond adding a child namespace."""
    if name in sys.modules:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = []  # namespace-like; children come from sys.modules
    sys.modules[name] = pkg


def load_aicser():
    """Import their service once. Their code imports from `src.modules...` and
    `src.shared...`; our own package is also named `src`, so the two modules
    they need are registered under those exact dotted names in sys.modules."""
    global _module
    with _lock:
        if _module is not None:
            return _module
        files = _fetch()
        import src  # noqa: F401  -- ours; must be loaded so children attach to it

        for pkg in ("src.shared", "src.modules", "src.modules.ai", "src.modules.ai.services"):
            _ensure_package(pkg)

        bind = _load_module(files["server/src/shared/sql_schema_bind.py"], "src.shared.sql_schema_bind")

        # Provider routing for their BYOK UI. Bypassed: we inject the key and
        # the completion function. Signatures match what generate() calls.
        providers = types.ModuleType("src.modules.ai.providers")
        providers.ENV_KEYS = {"openai": ("OPENAI_API_KEY",)}
        providers.PROVIDER_MODELS = {}
        providers.provider_for_model = lambda model_id, keys=None: "openai"
        providers.litellm_model_string = lambda provider, model_id: model_id

        async def _no_keys(user_id):
            return {}

        providers.saved_provider_keys = _no_keys
        sys.modules["src.modules.ai.providers"] = providers

        svc = _load_module(
            files["server/src/modules/ai/services/text_to_sql_service.py"],
            "src.modules.ai.services.text_to_sql_service",
        )

        # Their render_schema/generate import sql_schema_bind inside
        # `try/except: pass`. If that import silently failed, JOIN PATHS and the
        # repair call would vanish and we'd be benchmarking a weaker harness.
        from src.shared.sql_schema_bind import format_join_paths_for_llm  # noqa: F401
        assert sys.modules["src.shared.sql_schema_bind"] is bind
        assert Path(bind.__file__).resolve() == files["server/src/shared/sql_schema_bind.py"].resolve()

        _module = svc
        return svc


# --------------------------------------------------------------------------- #
# Injected dependencies
# --------------------------------------------------------------------------- #

def schema_to_aicser(db_schema) -> dict:
    """Our DatabaseSchema -> the {"tables": [{"name", "columns": [{"name","type"}]}]}
    shape their render_schema reads. Order preserved as introspected."""
    return {
        "tables": [
            {
                "name": t.name,
                "columns": [{"name": c.name, "type": c.dtype or "unknown"} for c in t.columns],
            }
            for t in db_schema.tables
        ]
    }


class _SchemaDataService:
    def __init__(self, schema: dict):
        self._schema = schema

    async def get_data_source_by_id(self, data_source_id):
        return {"id": data_source_id, "type": "sqlite"}

    async def get_source_schema(self, data_source_id):
        return {"success": True, "schema": self._schema}

    async def get_database_schema(self, data_source_id):
        return {"success": True, "schema": self._schema}


class VLLMCompletion:
    """Stands in for litellm.acompletion. Sends exactly the kwargs their code
    builds (model is mapped to our served name); records every call."""

    def __init__(self, urls: list[str], served_model: str, timeout: float = 600.0):
        self._urls = itertools.cycle(urls)
        self._lock = threading.Lock()
        self.served_model = served_model
        self.timeout = timeout

    def bind(self, log: list):
        async def acompletion(**kwargs):
            payload = {
                "model": self.served_model,
                "messages": kwargs["messages"],
                "temperature": kwargs.get("temperature", 0),
            }
            with self._lock:
                url = next(self._urls)
            resp = await asyncio.to_thread(
                requests.post, f"{url}/v1/chat/completions", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            log.append({"messages": kwargs["messages"], "reply": data["choices"][0]["message"]["content"]})
            return data

        return acompletion


def _question_text(q) -> str:
    if q.evidence:
        return f"{q.question}\n{q.evidence}"
    return q.question


def make_aicser_predict_fn(schema_cache: dict, urls: list[str], served_model: str = "writer-base",
                           keep_messages: bool = False):
    """predict_fn(question, executor) -> (sql, n_calls, 0, trace, [sql]),
    matching the contract our run_*.py scripts expect from make_predict_fn."""
    svc = load_aicser()
    completion = VLLMCompletion(urls, served_model)
    aicser_schemas = {db: schema_to_aicser(s) for db, s in schema_cache.items()}

    async def _allow(user_id, ds_id):
        return True

    async def _keys(user_id):
        return {"openai": {"api_key": "local", "model": served_model}}

    def predict(q, executor):
        log: list = []
        service = svc.TextToSqlService(
            data_service=_SchemaDataService(aicser_schemas[q.db_id]),
            completion=completion.bind(log),
            provider_keys_fn=_keys,
            access_check_fn=_allow,
        )
        trace = [HARNESS_ID]
        if q.evidence:
            trace.append("evidence_appended")
        try:
            result = asyncio.run(service.generate("bench", _question_text(q), q.db_id, model=served_model))
            sql = result.get("sql") or ""
            if result.get("warning"):
                trace.append("bind_warning")
        except svc.UnsafeSqlError as e:
            # their app surfaces this as an error; nothing runs
            sql = ""
            trace.append("unsafe_sql_rejected")
            trace.append(f"raw:{(e.sql or '')[:200]}")
        if len(log) > 1:
            trace.append("repair_call")
        if keep_messages:
            trace.append({"calls": log})
        return sql, len(log), 0, trace, [sql] if sql else []

    return predict
