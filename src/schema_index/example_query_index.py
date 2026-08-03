"""Example-query index: retrieves similar (question -> gold SQL) pairs from a
benchmark's training split, as a substitute for the Enterprise paper's
wiki/code-sourced example-query index (Sec 2.1.2) -- we don't have their
human-authored examples, but the train split's gold SQL serves the same
purpose (few-shot grounding for the writer stage).
"""

from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

from eval.harness.types import Question
from src.schema_index.embedding_index import DEFAULT_EMBEDDING_MODEL


class ExampleQueryIndex:
    def __init__(self, persist_dir: str, collection_name: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embed_fn, metadata={"hnsw:space": "cosine"}
        )

    def index_examples(self, questions: list[Question]) -> None:
        ids = [q.qid for q in questions]
        documents = [q.question for q in questions]
        metadatas = [{"db_id": q.db_id, "gold_sql": q.gold_sql, "benchmark": q.benchmark} for q in questions]
        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(self, question: str, db_id: str | None = None, top_k: int = 3) -> list[dict]:
        """If db_id is given, restricts to examples from the same database (most
        useful when writing SQL for that exact schema); otherwise searches
        across all indexed examples for cross-database pattern matches."""
        where = {"db_id": db_id} if db_id else None
        result = self.collection.query(query_texts=[question], n_results=top_k, where=where)
        examples = []
        for i in range(len(result["ids"][0])):
            examples.append(
                {
                    "question": result["documents"][0][i],
                    "gold_sql": result["metadatas"][0][i]["gold_sql"],
                    "db_id": result["metadatas"][0][i]["db_id"],
                    "distance": result["distances"][0][i],
                }
            )
        return examples
