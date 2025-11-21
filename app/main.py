"""FastAPI application exposing the /ask endpoint."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO)

APP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = APP_ROOT / "data"
EMBEDDINGS_DIR = APP_ROOT / "embeddings"

rag_engine = RAGEngine(data_dir=DATA_DIR, persist_dir=EMBEDDINGS_DIR)

app = FastAPI(title="Company AI Agent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    rewritten_query: str
    answer: str


@app.on_event("startup")
async def startup_event() -> None:
    stats = rag_engine.refresh_documents()
    logging.info(
        "Ingest stats: %s chunks (%s updated files, %s removed files)",
        stats["ingested_chunks"],
        stats["updated_files"],
        stats["removed_files"],
    )


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    try:
        response = rag_engine.answer(request.question)
        return AskResponse(**response)
    except Exception as exc:  # pragma: no cover - log unexpected issues
        logging.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
