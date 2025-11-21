# Company AI Agent

Local Retrieval-Augmented Generation (RAG) assistant for company documents. Everything runs entirely on your machine using the Ollama runtime, ChromaDB, and FastAPI.

## Project Structure

```
company_ai_agent/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI server
│   ├── rag_engine.py      # Rewrite → retrieve → generate pipeline
│   ├── loader.py          # PDF/TXT ingestion + chunking
│   ├── embedder.py        # ChromaDB persistence + embeddings
│   └── llm.py             # Ollama wrapper
├── data/                  # Drop PDF/TXT files here
├── embeddings/            # ChromaDB persistent storage
├── ui/
│   └── index.html         # Minimal web UI
├── requirements.txt
└── README.md
```

## Prerequisites

1. Install [Ollama](https://ollama.com/download) locally and start the Ollama service (`ollama serve`).
2. Pull the required models:

   ```bash
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

3. Python 3.10+ environment with `pip`.

## Setup

```bash
cd company_ai_agent
python -m venv .venv
.\.venv\Scripts\activate  # Windows PowerShell
pip install -r requirements.txt
```

## Running the Backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

On startup the API will ingest all `.pdf` and `.txt` files found in `data/` into a persistent ChromaDB store located in `embeddings/`.

## Using the Web UI

1. Open `ui/index.html` in your browser (no server required).
2. Type a natural language question about your internal documents.
3. Click **Ask**. The page calls `POST http://localhost:8000/ask` and displays the answer along with the rewritten technical query.

## API Contract

`POST /ask`

```json
{
  "question": "How do we deploy service X?"
}
```

Response:

```json
{
  "rewritten_query": "deploy procedure for service X on kubernetes",
  "answer": "...grounded response..."
}
```

## How It Works

1. **rewrite_query** – Uses `llama3.1` via `ollama.generate()` to turn the user question into a concise technical search query.
2. **retrieve_context** – Embeds the rewritten query with `ollama.embeddings()` using `nomic-embed-text` and queries ChromaDB (`chromadb.PersistentClient(path="./embeddings")`).
3. **generate_answer** – Calls `llama3.1` with the original question plus retrieved context to produce a grounded answer.

## Document Ingestion

- PDF files parsed with `pypdf`.
- TXT files read as UTF-8.
- Content is chunked into ~400-token (word-count approximation) blocks with 80-word overlap before embedding.

## Notes

- No external APIs are used. All inference and embeddings run through the local Ollama runtime.
- Re-run the server to re-ingest documents after adding or updating files in `data/`.
- The ChromaDB store under `embeddings/` persists between runs; delete the folder to fully rebuild the index.
