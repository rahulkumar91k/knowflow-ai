# ✨ KnowFlow AI

**A private, local-first RAG assistant that answers questions from your own documents, with page-level citations.**
No API keys. No cloud. No cost. Your files never leave your machine.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5_3B-000000)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_store-7C6CFF)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- After running the app, add screenshots to docs/screenshots/ and uncomment:
![Chat](docs/screenshots/chat.png)
![Knowledge base](docs/screenshots/knowledge-base.png)
-->

## Why this exists

Employees lose time hunting through handbooks, policies and runbooks. Generic chatbots answer confidently
but invent details, and sending internal documents to a paid cloud API is often not allowed.

KnowFlow AI retrieves the relevant passages from uploaded documents and lets a **local** LLM answer
**only from that evidence**. If the documents don't contain the answer, it says so instead of guessing.

## Features

- Upload PDF, DOCX, TXT and Markdown files (multiple at once, duplicates detected by SHA-256 hash)
- Page-aware extraction, overlapping chunking, local embeddings (`all-MiniLM-L6-v2`), persistent ChromaDB storage
- **Hybrid retrieval**: semantic vector search + BM25 keyword search, merged with Reciprocal Rank Fusion
- **Relevance gate**: no evidence above the similarity threshold means no LLM call and an honest "not found"
- **Streaming answers** with numbered citations, document name, page and the supporting excerpt
- **Follow-up questions**: the app rewrites "what about sick leave?" into a standalone search query
- **Prompt-injection hardening**: retrieved text is wrapped as untrusted data and the system prompt forbids obeying it
- Conversation history, 👍/👎 feedback, and an insights page (latency, most cited documents, helpful rate)
- Re-index and delete documents (vectors are removed too)
- Evaluation script that measures Recall@5 and MRR for vector vs hybrid search

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI"] -- REST + NDJSON stream --> API["FastAPI backend"]
    API --> ING["Ingestion<br/>extract, clean, chunk"]
    API --> RAG["Retrieval<br/>vector + BM25 + RRF"]
    ING --> EMB["Sentence Transformers<br/>(local)"]
    RAG --> EMB
    EMB --> CH[("ChromaDB")]
    RAG --> CH
    API --> SQL[("SQLite<br/>documents, chats, feedback")]
    API --> LLM["Ollama<br/>Qwen2.5 3B (local)"]
```

### How a question is answered

```mermaid
sequenceDiagram
    participant U as User
    participant B as Backend
    participant V as ChromaDB
    participant L as Ollama
    U->>B: question (+ chat history)
    B->>L: rewrite follow-up into a standalone query
    B->>V: vector search + BM25 keyword search
    B->>B: fuse rankings, drop chunks below the similarity threshold
    alt no relevant evidence
        B-->>U: "I couldn't find enough information..."
    else evidence found
        B->>L: system rules + numbered excerpts + question
        L-->>U: streamed answer with [1], [2] citations
    end
    B->>B: save messages, sources and latency in SQLite
```

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit + custom CSS | Fast to build, streaming chat built in |
| API | FastAPI + Pydantic | Typed schemas, automatic Swagger docs |
| LLM | Ollama, `qwen2.5:3b` | Runs on a laptop, swappable via `LLM_MODEL` |
| Embeddings | `all-MiniLM-L6-v2` | Small (about 90 MB), good quality, CPU friendly |
| Vector DB | ChromaDB (persistent) | Zero setup, cosine similarity, metadata filters |
| Keyword search | `rank-bm25` | Catches exact terms such as error codes |
| Metadata DB | SQLite (`sqlite3`) | No server needed |
| Parsing | PyMuPDF, python-docx | Page numbers for PDFs |

The RAG pipeline is plain Python (no LangChain), so every step can be explained and debugged.

## Quick start

**Prerequisites:** Python 3.11+, about 5 GB free disk, 8 GB RAM recommended.

### 1. Install Ollama and download the model

Install from [ollama.com/download](https://ollama.com/download) (Windows, macOS, Linux), then:

```bash
ollama pull qwen2.5:3b
```

Check that it runs: `ollama run qwen2.5:3b "say hi"`. (Ollama usually starts automatically; if not, run `ollama serve`.)

### 2. Get the code and install dependencies

```bash
git clone https://github.com/<your-username>/knowflow-ai.git
cd knowflow-ai
python -m venv .venv
```

Activate the virtual environment:

| OS | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

### 3. Start the backend (terminal 1)

```bash
uvicorn backend.main:app --reload
```

The SQLite database is created automatically. API docs: <http://localhost:8000/docs>

### 4. Start the frontend (terminal 2)

Activate the same virtual environment, then:

```bash
streamlit run frontend/app.py
```

Open <http://localhost:8501>.

### 5. Load the sample documents

Either use **Knowledge base → Add documents** in the UI and select the files from `data/sample_documents/`,
or run (with the backend running):

```bash
python scripts/seed_data.py
```

The first indexing run downloads the embedding model (about 90 MB), so it takes a little longer.
The sample files are synthetic demo data for a fictional company.

### 6. Ask questions

Try: *"How many leave days can I carry forward?"* then follow up with *"When do they expire?"*

## Run with Docker (optional)

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen2.5:3b
```

Open <http://localhost:8501>. The first build downloads PyTorch, so expect a large image.

## Run the tests

```bash
pytest
```

Tests mock the embedding model and the LLM, so they run in about a second and need no downloads or Ollama.

## Evaluate retrieval quality

```bash
python scripts/evaluate.py
```

This indexes the sample documents into a temporary database and compares **vector** vs **hybrid** search on
`data/evaluation/questions.json`, printing Recall@5, MRR and average retrieval time. A passage counts as a hit
when it comes from the expected file and contains the expected phrase.

| Mode | Recall@5 | MRR | Avg ms |
|---|---|---|---|
| vector | _run the script_ | | |
| hybrid | _run the script_ | | |

The starter set has 10 questions. Add more to the JSON file for a stronger benchmark, and paste your real numbers above.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/documents/upload` | Upload one or more files |
| GET | `/documents`, `/documents/{id}` | List or fetch documents |
| DELETE | `/documents/{id}` | Delete a document and its vectors |
| POST | `/documents/{id}/reindex` | Rebuild a document's chunks and embeddings |
| POST | `/chat` | Ask a question, get the full answer with sources |
| POST | `/chat/stream` | Same, streamed as newline-delimited JSON events |
| GET / POST | `/conversations` | List or create conversations |
| GET / DELETE | `/conversations/{id}` | Read or delete a conversation |
| POST | `/feedback` | Rate an answer (+1 or -1) |
| GET | `/health`, `/system/status`, `/analytics` | Health, Ollama status, usage stats |

Example:

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "How many leave days can I carry forward?"}'
```

## Project structure

```
knowflow-ai/
├── backend/
│   ├── main.py       # FastAPI routes and schemas
│   ├── chat.py       # RAG orchestration: rewrite, retrieve, prompt, stream, save
│   ├── rag.py        # embeddings, ChromaDB, vector + BM25 + RRF retrieval
│   ├── ingest.py     # validation, text extraction, cleaning, chunking
│   ├── llm.py        # Ollama client (streaming, error handling)
│   ├── db.py         # SQLite schema and queries
│   └── config.py     # settings (environment variables)
├── frontend/app.py   # Streamlit UI (Chat, Knowledge base, Insights)
├── data/sample_documents/   # synthetic demo documents
├── data/evaluation/         # evaluation questions
├── scripts/                 # seed_data.py, evaluate.py
├── tests/                   # pytest suite
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

## Configuration

All settings are environment variables (see `.env.example`): `LLM_MODEL`, `EMBED_MODEL`, `CHUNK_SIZE`,
`CHUNK_OVERLAP`, `TOP_K`, `MIN_SCORE` (similarity threshold), `MAX_UPLOAD_MB`, `OLLAMA_URL`.

## Design decisions (interview talking points)

- **Relevance gate before generation.** Chunks below `MIN_SCORE` are discarded. With nothing left, the LLM is never called, which removes a whole class of hallucinations and saves latency.
- **Hybrid search.** Embeddings handle paraphrases ("work from home" finds "remote work"), BM25 handles exact tokens (error codes, extension numbers). RRF merges the two rankings without tuning score scales.
- **Cosine scores for every hit.** BM25-only hits get their cosine score computed too, so the same gate applies to both.
- **Untrusted context.** Excerpts are wrapped in tagged blocks and the system prompt tells the model to ignore instructions inside them.
- **Follow-up handling.** Only the retrieval query is rewritten. The answer is still generated strictly from retrieved excerpts, so chat history cannot override evidence.
- **Honest page numbers.** PDFs carry real page numbers. DOCX/TXT/MD have none, so no page is shown rather than an invented one.

## Limitations

- Scanned PDFs need OCR, which is not included.
- BM25 is rebuilt per query, which is fine for hundreds of documents but not for millions of chunks.
- No user accounts or per-document access control; it is a single-user local tool.
- A 3B model can still misread nuanced passages. Citations are there so answers can be verified.
- Indexing runs synchronously during the upload request.

## Roadmap

- Cross-encoder reranking and a larger evaluation set
- Role-based document access, filtered before retrieval
- Background indexing queue with progress
- OCR for scanned PDFs

## License

MIT. Sample documents are fictional demonstration data.
