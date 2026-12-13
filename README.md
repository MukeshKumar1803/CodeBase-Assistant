# Offline RAG-Based Codebase Assistant

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TypeScript](https://img.shields.io/badge/VS%20Code%20Extension-TypeScript-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tree-sitter](https://img.shields.io/badge/Chunking-Tree--sitter-62A0EA)](https://tree-sitter.github.io/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama%20(Qwen2.5--Coder)-000000)](https://ollama.com/)

A privacy-first **VS Code extension and local FastAPI RAG backend** that answers natural-language questions about JavaScript and TypeScript codebases (`.js`, `.jsx`, `.ts`, `.tsx`) completely offline. Both code embeddings and LLM inference run locally—no source code, queries, or answers ever leave your machine.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph VSCode["VS Code Extension (TypeScript)"]
        UI["Chat Webview Panel\n(SSE Streaming & Range Citations)"]
        LSP["LspHelper\n(TS References & Definitions)"]
        Watch["File Save Watcher\n(Incremental Sync)"]
    end

    subgraph Backend["FastAPI Backend (Python)"]
        API["REST + SSE Endpoints\n/health · /reindex · /file-changed · /query"]
        Ingest["AST Ingestion Pipeline\nTree-sitter Chunker · File Classifier · MD5 Cache"]
        Embed["Local Embeddings\njina-embeddings-v2-base-code (768-dim)"]
        Ret["Hybrid Retrieval + RRF\nChromaDB (HNSW) + BM25Okapi + Active-File & LSP Boost"]
        Gen["Grounded Generation\nQwen2.5-Coder via Ollama + Rolling Session Digest"]
    end

    UI <-->|"POST /query (SSE)"| API
    LSP -->|"Symbol Locations"| UI
    Watch -->|"POST /file-changed"| API
    API --> Ingest --> Embed --> Ret
    API --> Ret --> Gen
```

---

## Key Engineering Highlights

- **AST-Aware Code Chunking (`tree-sitter`)**: Parses JS/TS/JSX/TSX directly with `tree-sitter` and `tree-sitter-languages` to extract exact parser `(row, col)` line spans for functions, classes, hooks, interfaces, and exports—eliminating broken line ranges on duplicate symbols. Small adjacent nodes (`< 200` chars) are batched, oversized nodes (`> 1500` chars) are split at inner AST children, and unparseable files fall back to 40-line windows with 5-line overlap.
- **Architectural File Classification & Repo Map**: A heuristic classifier (`backend/ingestion/file_classifier.py`) identifies architectural roles (`React Component`, `React Hook`, `React Context`, `Zustand Store`, `Redux Slice`, `Express/Next.js Route Handler`, `Type Definitions`, `Test File`, etc.) and top-level exports, prepending structured headers (`[File: ... | Type: ... | Exports: ...]`) to every chunk and building a compressed repository map for prompt orientation.
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF)**: Combines dense semantic search (`jinaai/jina-embeddings-v2-base-code`, 768-dim, 8192-token context) in ChromaDB (`hnsw:space=cosine`, `M=16`, `construction_ef=128`, `search_ef=64`) with sparse lexical search (`BM25Okapi` via `rank-bm25`), merged using RRF (`k=60`, `top_k=5`).
- **Context-Aware Ranking (Active-File Boost + VS Code LSP)**:
  - Applies a `1.5x` RRF score multiplier to chunks from the user's currently open editor file.
  - Queries VS Code's built-in TypeScript language server (`vscode.executeReferenceProvider` / `vscode.executeDefinitionProvider` with a 2s timeout) via `LspHelper` to inject ground-truth symbol references directly into retrieval.
  - Gates low-confidence results with `MIN_VECTOR_COSINE` (checked against the top dense cosine score before RRF merging; LSP reference chunks bypass the gate) to surface an explicit `no_match` response instead of hallucinating.
- **Grounded Local Generation & Multi-Turn Memory**: Streams token-by-token answers via SSE using `qwen2.5-coder:3b` (default) or `qwen2.5-coder:7b` on Ollama (`/api/chat`) under a strict grounding prompt requiring `file:start-end` citations. Maintains multi-turn context with the last 2 Q&A turns verbatim plus a 1500-character rolling conversation digest.
- **Incremental Indexing & Developer UX**: Tracks MD5 file-content hashes to skip unchanged files during `onDidSave` incremental updates, highlights full cited line ranges (`start_line` to `end_line`) on click, monitors backend/Ollama health in the status bar, and supports one-click `ollama pull` from VS Code.

---

## Evaluation Snapshot

Evaluated end-to-end using the automated harness (`backend/eval/eval_runner.py`) on a real React/TypeScript music player codebase (`Song`, 36 files indexed, 126 chunks, 15 benchmark queries: 12 answerable + 3 unanswerable):

| Metric | Score | Notes |
|---|---|---|
| **Recall@5** | **100% (`1.00`)** | All ground-truth files retrieved within top 5 |
| **Precision@5** | **48.3% (`0.483`)** | Average relevant chunks per top-5 result set |
| **Answer Relevance** | **4.42 / 5.0** | Scored across 12 answerable queries using `qwen2.5-coder:7b` as judge |
| **Offline Throughput** | **~20 tok/s (3B) · ~8 tok/s (7B)** | Measured on CPU-only consumer hardware |

> **Ongoing tuning note:** In the `Song` baseline run (`backend/eval/results/Song_20260810_152419.json`), unanswerable-query abstention (`false_match_rate = 1.0` across the 3 negative cases) remains an active calibration target for `MIN_VECTOR_COSINE` and prompt refusal behavior.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **VS Code Extension** | TypeScript, VS Code Extension API, Webview UI, TypeScript LSP (`executeReferenceProvider` / `executeDefinitionProvider`) |
| **Backend API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `sse-starlette`, `httpx` |
| **Parsing & Ingestion** | `tree-sitter`, `tree-sitter-languages`, `pathspec` (`.gitignore` aware) |
| **Embeddings** | `jinaai/jina-embeddings-v2-base-code` (PyTorch + Hugging Face `transformers`, mean-pooled & L2-normalized) |
| **Retrieval & Vector Store** | ChromaDB (persistent HNSW index) + `rank-bm25` (`BM25Okapi`) + Reciprocal Rank Fusion |
| **Local LLM Inference** | Ollama (`qwen2.5-coder:3b` / `qwen2.5-coder:7b`) |
| **Evaluation** | `pytest`, custom retrieval/generation/LLM-judge harness (`backend/eval/`) |

---

## Project Structure

```text
offline-rag-codebase-assistant/
├── extension/                    # VS Code extension (TypeScript)
│   ├── src/
│   │   ├── extension.ts          # Activation, commands, status bar, onDidSave sync, Ollama checks
│   │   ├── chatViewProvider.ts   # Sidebar chat webview, SSE rendering, line-range citation highlights
│   │   ├── backendClient.ts      # Typed FastAPI + SSE client
│   │   ├── lspHelper.ts          # VS Code TypeScript LSP reference & definition provider wrapper
│   │   └── config.ts             # Extension settings & supported extensions
│   ├── media/                    # Sidebar icon & webview assets
│   └── package.json              # Commands, Explorer view, configuration schema
├── backend/                      # FastAPI RAG backend (Python)
│   ├── api/
│   │   ├── routes.py             # /health, /reindex, /file-changed, /query (SSE)
│   │   └── mock_data.py          # Mock fixtures for isolated UI development
│   ├── ingestion/
│   │   ├── chunker.py            # Tree-sitter AST chunker + line fallback + workspace walker
│   │   ├── file_classifier.py    # Heuristic architectural classifier & chunk header builder
│   │   ├── embedder.py           # Jina code embedding model wrapper (mean pooling + L2 norm)
│   │   └── indexer.py            # ChromaDB upsert/delete, repo map builder, MD5 hash cache
│   ├── retrieval/
│   │   └── hybrid_search.py      # Vector + BM25 + RRF fusion, active-file boost, LSP injection
│   ├── generation/
│   │   └── ollama_client.py      # Ollama /api/chat streaming, pre-flight checks, session digest
│   ├── eval/
│   │   ├── harness.py            # Recall@K, Precision@K, false-match rate, LLM judge metrics
│   │   ├── eval_runner.py        # End-to-end benchmark runner against live backend
│   │   ├── clone_repos.py        # Clones open-source benchmark repos (e.g., zustand)
│   │   └── benchmark_data/       # Benchmark datasets & test workspace
│   ├── config.py                 # Centralized model, HNSW, RRF, and server configuration
│   ├── main.py                   # FastAPI entrypoint & lifespan initialization
│   └── requirements.txt
└── docs/                         # Architecture, API contract, requirements, setup & eval plans
```

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- **Node.js (LTS)** and **VS Code `^1.85.0`**
- **[Ollama](https://ollama.com/download)** with a local code model pulled:
  ```bash
  ollama pull qwen2.5-coder:3b
  # Optional for stronger hardware:
  ollama pull qwen2.5-coder:7b
  ```

> **Note on first run:** On initial indexing, Hugging Face downloads `jinaai/jina-embeddings-v2-base-code` (~650 MB) once and caches it locally. Every run afterward is 100% offline.

### 1. Start the Backend

```bash
cd backend
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Create a `backend/.env` file (or set environment variables) to enable the real RAG pipeline instead of mock mode:

```env
MOCK_MODE=false
OLLAMA_HOST=http://localhost:11434
PORT=8000
```

Start the FastAPI server:

```bash
uvicorn main:app --reload --port 8000
```

Verify health at `http://localhost:8000/health`.

### 2. Launch the VS Code Extension

```bash
cd extension
npm install
npm run compile
```

Open `extension/` in VS Code and press **`F5`** to launch an **Extension Development Host**. Open any JavaScript/TypeScript project, open **Codebase Assistant** in the Explorer sidebar, and run **Codebase Assistant: Reindex Workspace** (or ask a question directly).

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Reports Ollama reachability, model availability, ChromaDB readiness, and indexed chunk count |
| `POST` | `/reindex` | Walks and AST-chunks the workspace, embeds chunks with Jina, and builds the ChromaDB + repo map index |
| `POST` | `/file-changed` | Incrementally reindexes (`save`) or removes (`delete`) a file using MD5 hash change detection |
| `POST` | `/query` | Executes hybrid RRF retrieval (+ optional `active_file` / `lsp_references`) and streams answer tokens + citations over SSE |

---

## Configuration (`backend/config.py`)

| Variable | Default | Purpose |
|---|---|---|
| `MOCK_MODE` | `true` | Enables/disables mock mode (`MOCK_INGESTION`, `MOCK_RETRIEVAL`, `MOCK_GENERATION` can also be toggled individually) |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) for generation calls |
| `CHROMA_PERSIST_DIR` | `./.chroma` | Persistent directory for ChromaDB vector index |
| `MIN_VECTOR_COSINE` | `unset` | Minimum top-1 dense cosine similarity required before RRF merging (returns `no_match` unless LSP chunks exist) |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `ACTIVE_FILE_BOOST` | `1.5` | Multiplier applied to RRF scores for chunks in the active editor file |
| `PORT` | `8000` | FastAPI server port |

---

## Documentation

| Document | Description |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System components, data flow, and technical decisions |
| [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) | Request/response schemas and SSE event specifications |
| [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) | Scope, functional/non-functional requirements, and constraints |
| [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md) | Detailed environment setup and troubleshooting |
| [`docs/TESTING_EVALUATION_PLAN.md`](docs/TESTING_EVALUATION_PLAN.md) | Evaluation harness design and testing strategy |
| [`docs/TASK_BREAKDOWN.md`](docs/TASK_BREAKDOWN.md) | Team roles and phased development roadmap |

---

## Known Limitations

- Currently scoped to JavaScript and TypeScript (`.js`, `.jsx`, `.ts`, `.tsx`).
- No cross-file staleness invalidation on rename—dependent files update when saved or on full reindex.
- Not benchmarked on massive monorepos (10,000+ files).
- Chat-panel Q&A only in v1 (no inline ghost-text autocomplete).
