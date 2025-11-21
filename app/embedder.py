"""Vector store and embedding utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import chromadb
import ollama
from chromadb.api import Collection
from chromadb.utils.embedding_functions import EmbeddingFunction


class OllamaEmbeddingFunction(EmbeddingFunction):
    """Custom embedding function that delegates to the local Ollama runtime."""

    def __init__(self, model_name: str = "nomic-embed-text") -> None:
        self.model_name = model_name

    def __call__(self, texts: List[str]) -> List[List[float]]:  # type: ignore[override]
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> List[float]:
        response = ollama.embeddings(model=self.model_name, prompt=text)
        return response["embedding"]


@dataclass
class DocumentChunk:
    id: str
    content: str
    metadata: dict


class VectorStore:
    """Thin wrapper that manages a persistent ChromaDB collection."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "company_docs",
        embedding_model: str = "nomic-embed-text",
    ) -> None:
        self.persist_dir = persist_dir
        self.embedding_function = OllamaEmbeddingFunction(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self._get_or_create_collection(collection_name)

    def _get_or_create_collection(self, name: str) -> Collection:
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_function,
        )

    def add_documents(self, chunks: Iterable[DocumentChunk]) -> None:
        chunk_list = list(chunks)
        if not chunk_list:
            return
        ids = [chunk.id for chunk in chunk_list]
        contents = [chunk.content for chunk in chunk_list]
        metadatas = [chunk.metadata for chunk in chunk_list]
        self.collection.upsert(ids=ids, documents=contents, metadatas=metadatas)

    def similarity_search(self, query: str, k: int = 4) -> list[dict]:
        results = self.collection.query(query_texts=[query], n_results=k)
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        contexts = []
        for doc, meta, distance in zip(documents, metadatas, distances):
            contexts.append({
                "content": doc,
                "metadata": meta,
                "score": distance,
            })
        return contexts

    def delete(self, ids: Iterable[str]) -> None:
        id_list = list(ids)
        if not id_list:
            return
        self.collection.delete(ids=id_list)
