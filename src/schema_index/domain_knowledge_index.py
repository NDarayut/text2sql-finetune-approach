"""Domain-knowledge index: retrieves supplementary business/domain context for
a database, mirroring the Enterprise paper's domain-knowledge index (Sec
2.1.2).

Important caveat, documented here rather than discovered later: for BIRD,
each dev/test question already ships its own `evidence` field directly in
the question payload (see eval/harness/loaders.py::load_bird) -- there is
nothing to *retrieve* for BIRD at inference time, since the benchmark hands
it to you. This index instead pools training-split evidence text per db_id,
which is useful as (a) few-shot phrasing examples of how domain knowledge is
typically expressed for that specific database, and (b) the extension point
for Spider 2.0-Snow, which does NOT hand you evidence per-question and where
this index will need to be populated from the per-project documentation
shipped in the xlang-ai/Spider2 repo instead (see scripts/setup_spider2_snow.md).
For Spider 1.0, there is no evidence-equivalent at all; this index is simply
empty for that benchmark.
"""

from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

from eval.harness.types import Question
from src.schema_index.embedding_index import DEFAULT_EMBEDDING_MODEL


class DomainKnowledgeIndex:
    def __init__(self, persist_dir: str, collection_name: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embed_fn, metadata={"hnsw:space": "cosine"}
        )

    def index_evidence(self, questions: list[Question]) -> None:
        """Pools training-split evidence text, keyed by db_id, skipping
        questions with no evidence (Spider 1.0, or BIRD questions without it)."""
        ids, documents, metadatas = [], [], []
        for q in questions:
            if not q.evidence:
                continue
            ids.append(f"{q.benchmark}::{q.qid}")
            documents.append(q.evidence)
            metadatas.append({"db_id": q.db_id, "benchmark": q.benchmark, "source_question": q.question})
        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def index_documents(self, db_id: str, documents: list[str], source: str = "manual") -> None:
        """Generic entry point for non-evidence domain knowledge, e.g. Spider
        2.0-Snow project documentation once available."""
        ids = [f"{db_id}::{source}::{i}" for i in range(len(documents))]
        metadatas = [{"db_id": db_id, "source": source} for _ in documents]
        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(self, question: str, db_id: str, top_k: int = 3) -> list[dict]:
        result = self.collection.query(query_texts=[question], n_results=top_k, where={"db_id": db_id})
        hits = []
        for i in range(len(result["ids"][0])):
            hits.append({"text": result["documents"][0][i], "distance": result["distances"][0][i]})
        return hits
