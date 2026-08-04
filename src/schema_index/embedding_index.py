"""Table/column embedding index -- the core schema-linking retriever.

Mirrors LitE-SQL's retriever setup for Phase 2 (off-the-shelf embedding
model; upgraded to their HN-SupCon-tuned model in Phase 5): one document per
column, built from schema metadata, indexed in Chroma. At query time only the
question (+ evidence, if present) is embedded and compared via cosine
similarity, exactly as in the paper.

Document format follows LitE-SQL's Table 16 (Input Template of Document);
query format follows their Table 15 (Input Template of Query).
"""

from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

from src.execution.schema_introspection import DatabaseSchema

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # off-the-shelf stand-in; replaced by the Phase 5 HN-SupCon model


def format_document(table_name: str, column_name: str, column_desc: str | None = None, value_desc: str | None = None) -> str:
    """LitE-SQL Table 16 format. column_desc/value_desc are omitted when unavailable."""
    lines = [f"table:{table_name}", f"column:{column_name}"]
    if column_desc:
        lines.append(f"column_desc:{column_desc}")
    if value_desc:
        lines.append(f"value_desc:{value_desc}")
    return "\n".join(lines)


def format_query(question: str, evidence: str | None = None) -> str:
    """LitE-SQL Table 15 format. Evidence is omitted when unavailable (e.g. Spider)."""
    query = f"Instruct:Given a natural language question, retrieve database column information passages used to generate SQL.\nQuery:{question}"
    if evidence:
        query += f" {evidence}"
    return query


class SchemaEmbeddingIndex:
    def __init__(self, persist_dir: str, collection_name: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embed_fn, metadata={"hnsw:space": "cosine"}
        )

    def index_schema(self, schema: DatabaseSchema) -> None:
        """Upserts every column of a single database's schema as one document."""
        ids, documents, metadatas = [], [], []
        for table in schema.tables:
            for col in table.columns:
                # benchmark-provided value docs (what the encoding *means*) beat raw sampled
                # values (three arbitrary rows) when both exist -- see bird_descriptions
                value_desc = col.value_description or (
                    ", ".join(str(v) for v in col.sample_values[:3]) if col.sample_values else None
                )
                doc = format_document(table.name, col.name, col.description, value_desc)
                ids.append(f"{schema.db_id}::{table.name}::{col.name}")
                documents.append(doc)
                metadatas.append(
                    {
                        "db_id": schema.db_id,
                        "table": table.name,
                        "column": col.name,
                        "is_primary_key": col.is_primary_key,
                    }
                )
        if ids:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(self, question: str, db_id: str, evidence: str | None = None, top_k: int = 25) -> list[dict]:
        """Returns top-k candidate columns for one question, restricted to one database."""
        query_text = format_query(question, evidence)
        result = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where={"db_id": db_id},
        )
        candidates = []
        for i in range(len(result["ids"][0])):
            candidates.append(
                {
                    "table": result["metadatas"][0][i]["table"],
                    "column": result["metadatas"][0][i]["column"],
                    "is_primary_key": result["metadatas"][0][i]["is_primary_key"],
                    "distance": result["distances"][0][i],
                }
            )
        return candidates
