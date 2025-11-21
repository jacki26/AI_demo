"""Retrieval Augmented Generation pipeline with incremental ingestion."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .embedder import VectorStore
from .loader import FileFingerprint, load_document_chunks, scan_documents
from .llm import LocalLLM


class RAGEngine:
    """Encapsulates the full rewrite → retrieve → generate loop."""

    def __init__(self, data_dir: Path, persist_dir: Path, max_context_chunks: int = 3) -> None:
        self.data_dir = data_dir
        self.cache_dir = self.data_dir / ".cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.persist_dir = persist_dir
        self.manifest_path = self.persist_dir / "ingest_manifest.json"
        self.vector_store = VectorStore(persist_dir=persist_dir)
        self.llm = LocalLLM()
        self.max_context_chunks = max_context_chunks

    def refresh_documents(self) -> Dict[str, int]:
        """Incrementally ingest documents, skipping unchanged files."""
        manifest = self._load_manifest()
        fingerprints = scan_documents(self.data_dir)
        current_paths = {fp.path.as_posix(): fp for fp in fingerprints}

        changed_files: List[FileFingerprint] = []
        for path_str, fingerprint in current_paths.items():
            record = manifest.get(path_str)
            if record is None or record.get("digest") != fingerprint.digest:
                changed_files.append(fingerprint)

        removed_paths = [path for path in manifest.keys() if path not in current_paths]
        for path in removed_paths:
            self.vector_store.delete(manifest[path].get("chunk_ids", []))
            manifest.pop(path, None)

        total_chunks = 0
        for fingerprint in changed_files:
            path_str = fingerprint.path.as_posix()
            previous_entry = manifest.get(path_str)
            if previous_entry:
                self.vector_store.delete(previous_entry.get("chunk_ids", []))

            chunks = load_document_chunks(
                fingerprint.path,
                fingerprint,
                cache_dir=self.cache_dir,
            )
            self.vector_store.add_documents(chunks)
            manifest[path_str] = {
                "digest": fingerprint.digest,
                "chunk_ids": [chunk.id for chunk in chunks],
            }
            total_chunks += len(chunks)

        self._save_manifest(manifest)

        return {
            "ingested_chunks": total_chunks,
            "updated_files": len(changed_files),
            "removed_files": len(removed_paths),
        }

    def rewrite_query(self, question: str) -> str:
        prompt = (
            "You convert natural questions into precise technical search queries. "
            "Strip filler, include core nouns, relevant products, and constraints.\n"
            f"Question: {question}\n"
            "Technical query:"
        )
        rewritten = self.llm.generate(prompt, system="You are a search query rewriting assistant.")
        return rewritten.strip() or question

    def retrieve_context(self, rewritten_query: str, k: int | None = None) -> List[Dict[str, str]]:
        return self.vector_store.similarity_search(rewritten_query, k=k or self.max_context_chunks)

    def generate_answer(self, question: str, context_blocks: List[Dict[str, str]]) -> str:
        context_text = "\n\n".join(
            f"Source: {ctx['metadata'].get('source', 'unknown')}\n{ctx['content']}"
            for ctx in context_blocks
        ) or "No relevant context found."
        prompt = (
            "Use the provided context to answer the user. Cite file names when possible. "
            "If the answer is not in the context, say you do not have that information.\n\n"
            f"Context:\n{context_text}\n\n"
            f"User Question: {question}\nAnswer:"
        )
        return self.llm.generate(prompt, system="You are a concise technical assistant.")

    def answer(self, question: str) -> Dict[str, str]:
        rewritten = self.rewrite_query(question)
        context = self.retrieve_context(rewritten)
        answer = self.generate_answer(question, context)
        return {
            "rewritten_query": rewritten,
            "answer": answer,
        }

    def _load_manifest(self) -> Dict[str, Dict[str, object]]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_manifest(self, manifest: Dict[str, Dict[str, object]]) -> None:
        self.manifest_path.parent.mkdir(exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
