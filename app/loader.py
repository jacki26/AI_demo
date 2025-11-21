"""Document loading and chunking utilities with basic caching."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List

from pypdf import PdfReader

from .embedder import DocumentChunk


@dataclass
class FileFingerprint:
    path: Path
    digest: str


def scan_documents(data_dir: Path) -> List[FileFingerprint]:
    """Return fingerprints for all PDF/TXT files inside data_dir."""
    fingerprints: List[FileFingerprint] = []
    for file_path in data_dir.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        digest = _fingerprint_path(file_path)
        fingerprints.append(FileFingerprint(path=file_path, digest=digest))
    return fingerprints


def load_document_chunks(
    file_path: Path,
    fingerprint: FileFingerprint,
    cache_dir: Path,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> List[DocumentChunk]:
    """Load and chunk a single document, using cached extraction when possible."""
    text = _load_text_with_cache(file_path, fingerprint.digest, cache_dir)
    chunks: List[DocumentChunk] = []
    for idx, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
        chunk_id = _hash_id(f"{fingerprint.digest}::{idx}")
        metadata = {
            "source": file_path.name,
            "index": idx,
            "path": str(file_path),
        }
        chunks.append(DocumentChunk(id=chunk_id, content=chunk, metadata=metadata))
    return chunks


def _load_text_with_cache(file_path: Path, digest: str, cache_dir: Path) -> str:
    """Cache expensive PDF extraction to speed up repeated ingests."""
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f"{digest}.txt"

    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")

    if file_path.suffix.lower() == ".pdf":
        text = _load_pdf(file_path)
    else:
        text = file_path.read_text(encoding="utf-8", errors="ignore")

    cache_file.write_text(text, encoding="utf-8")
    return text


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> Generator[str, None, None]:
    words = text.split()
    if not words:
        return
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        yield " ".join(words[start:end])
        if end == len(words):
            break
        start = max(0, end - chunk_overlap)


def _fingerprint_path(path: Path) -> str:
    stat = path.stat()
    signature = f"{path.as_posix()}::{stat.st_mtime_ns}::{stat.st_size}"
    return hashlib.sha1(signature.encode("utf-8")).hexdigest()


def _hash_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()
