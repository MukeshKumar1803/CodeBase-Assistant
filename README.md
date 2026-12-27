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

## Empirical Evaluation (`v1.0-paper` · Track 1)

Evaluated across three pinned JS/TS benchmarks (`song_dev`: 44 answerable / 22 unanswerable; `song_human`: 29 answerable [14 `end_user`, 15 `developer`] / 11 unanswerable; `zustand_test` on `pmndrs/zustand v5.1.1`: 20 answerable / 10 unanswerable) using `tree-sitter` AST chunking (`song_clean_pinned`: 43 files, 428 chunks; `zustand_v511/src`: 16 files, 144 chunks), `jinaai/jina-embeddings-v2-base-code`, `RRF_K=60`, `top_k=5`, line-overlap matching, and `qwen2.5-coder:3b`.

### Phase 1 — Retrieval Arms (AST Index, `Gate = None`)

| Dataset | Arm | R@1 | R@5 | MRR | P@5 |
|---|---|---:|---:|---:|---:|
| `song_dev` (44 ans.) | BM25 | 36.4% | 72.7% | 0.481 | 17.3% |
| `song_dev` (44 ans.) | Dense | 45.5% | 86.4% | 0.605 | 22.7% |
| `song_dev` (44 ans.) | **Hybrid 50/50** | **52.3%** | **86.4%** | **0.654** | **21.8%** |
| `song_dev` (44 ans.) | Hybrid 70/30 | 52.3% | 88.6% | 0.666 | 23.6% |
| `song_human` (29 ans.) | BM25 | 20.7% | 48.3% | 0.303 | 13.8% |
| `song_human` (29 ans.) | Dense | 27.6% | 55.2% | 0.370 | 16.6% |
| `song_human` (29 ans.) | **Hybrid 50/50** | **37.9%** | **69.0%** | **0.483** | **18.6%** |
| `song_human` (29 ans.) | Hybrid 70/30 | 37.9% | 69.0% | 0.475 | 19.3% |
| `zustand_test` (20 ans.) | BM25 | 35.0% | 75.0% | 0.508 | 20.0% |
| `zustand_test` (20 ans.) | Dense | 45.0% | 95.0% | 0.667 | 22.0% |
| `zustand_test` (20 ans.) | **Hybrid 50/50** | **60.0%** | **90.0%** | **0.708** | **23.0%** |
| `zustand_test` (20 ans.) | Hybrid 70/30 | 55.0% | 95.0% | 0.706 | 23.0% |

> **Chunking note:** On `song_dev`, the coarser 40-line fallback index (153 chunks vs. 428 AST chunks) achieved higher `R@5` (95.5% Hybrid 50/50, 97.7% Dense), whereas on `song_human` with `Gate = 0.47` it falsely rejected **10/29 (34.5%)** answerable queries vs. **5/29 (17.2%)** for AST at `Gate = 0.51`.

### Phase 3 — Leak-Free LSP Augmentation (TS 5.9.3, `any_ident`, `Gate = 0.51`)

| Dataset | LSP Hits | R@1 (Off → On) | R@5 (Off → On) | MRR (Off → On) | P@5 (Off → On) |
|---|---:|---:|---:|---:|---:|
| `song_dev` | 0/66 (0.0%) | 45.5% → 45.5% | 77.3% → 77.3% | 0.578 → 0.578 | 19.1% → 19.1% |
| `song_human` | 11/40 (27.5%) | 34.5% → **41.4%** | 65.5% → **69.0%** | 0.449 → **0.521** | 17.2% → **22.8%** |
| `zustand_test` | 16/30 (53.3%) | 60.0% → **65.0%** | 90.0% → 90.0% | 0.708 → **0.735** | 23.0% → **24.0%** |

In a 3-query end-to-end LSP micro-check, LSP recovered two falsely gated developer queries (`SH-DEV-A05`, `SH-DEV-A14`) into the top 5 while the gated unanswerable query (`Z-U07`) bypassed the gate yet still produced the exact abstention phrase.

### Phase 4 — Unanswerable Abstention (`MIN_VECTOR_COSINE`: `None` vs. `0.51`)

| Config | Split | N | Auto-Rejected | Exact Abst. | Soft Abst. | Valid Abst. | Hallucinated |
|---|---|---:|---:|---:|---:|---:|---:|
| None | overall | 43 | — | 19 (44.2%) | 5 (11.6%) | 24 (55.8%) | **19 (44.2%)** |
| **0.51** | **overall** | **43** | **24 (55.8%)** | **34 (79.1%)** | **2 (4.7%)** | **36 (83.7%)** | **7 (16.3%)** |
| 0.51 | `song_dev` | 22 | 12 (54.5%) | 16 (72.7%) | 1 (4.5%) | 17 (77.3%) | 5 (22.7%) |
| 0.51 | `song_human` | 11 | 6 (54.5%) | 10 (90.9%) | 0 (0.0%) | 10 (90.9%) | 1 (9.1%) |
| 0.51 | `zustand_test` | 10 | 6 (60.0%) | 8 (80.0%) | 1 (10.0%) | 9 (90.0%) | 1 (10.0%) |

False-rejection trade-off at `MIN_VECTOR_COSINE = 0.51`: **0/20 (0.0%)** on `zustand_test`, **4/44 (9.1%)** on `song_dev`, and **5/29 (17.2%)** on `song_human` (3 `end_user`, 2 `developer`).

### Phase 5 — Answerable Generation Correctness (`qwen2.5-coder:3b`, Dual-Judge Graded)

| Split | All 49 Queries (incl. `Gated_Out`) | Non-Gated 44/49 Queries |
|---|---|---|
| `end_user` | 1 Correct (7.1%) · 2 Partial (14.3%) · 8 Wrong (57.1%) · 3 Gated (21.4%) | 1 (9.1%) · 2 (18.2%) · 8 (72.7%) |
| `developer` | 4 Correct (26.7%) · 7 Partial (46.7%) · 2 Wrong (13.3%) · 2 Gated (13.3%) | 4 (30.8%) · 7 (53.9%) · 2 (15.4%) |
| `zustand_test` | 3 Correct (15.0%) · 10 Partial (50.0%) · 7 Wrong (35.0%) · 0 Gated (0.0%) | 3 (15.0%) · 10 (50.0%) · 7 (35.0%) |
| `song_human` | 5 Correct (17.2%) · 9 Partial (31.0%) · 10 Wrong (34.5%) · 5 Gated (17.2%) | 5 (20.8%) · 9 (37.5%) · 10 (41.7%) |
| **Overall** | **8 Correct (16.3%) · 19 Partial (38.8%) · 17 Wrong (34.7%) · 5 Gated (10.2%)** | **8 (18.2%) · 19 (43.2%) · 17 (38.6%)** |

- **Inter-Judge Reliability:** Sonnet vs. Gemini agreed **43/43 (100.0%, κ = 1.0000)** on unanswerable items and **39/44 (88.6%, κ = 0.8224)** on answerable items (all 5 disagreements were `Partial` vs. `Wrong`; final tie-break/audit labels used a third-pass Claude adjudication, not an independent human rater).
- **Inline Citation Formatting:** `qwen2.5-coder:3b` achieved **0/49 (0.0%)** exact `file:start-end` inline prose citation compliance under the default prompt; grounded file/line citations are currently provided reliably by the retrieval layer rather than the 3B model text.

### Latency & CPU Gate Savings

| Environment | Metric | Result |
|---|---|---|
| Local CPU (Ryzen 7 5800HS, `num_gpu=0`, `num_thread=6`) | Token throughput (10 queries) | **15.17 tok/s** mean (14.89 median) |
| Local CPU | Gated unanswerable (full LLM vs. short-circuit, n=5) | **45.53 s → 0.085 s** (**45.44 s saved/query**) |
| Local CPU | Non-gated answerable latency (n=5) | **57.10 s** mean (64.49 s median) |
| Colab T4 GPU (`qwen2.5-coder:3b`) | Token throughput (44 runs) | **55.61 tok/s** mean (55.31 median) |

> **Reproducing Track 1:** Run `backend/eval/track1_retrieval_phases.py`, `export_phase4_5_prompts.py`, `score_phase4_5.py`, `build_judge_bundle.py`, and `reconcile_judges.py` against the pinned benchmarks committed under `backend/eval/benchmark_data/`. Raw run JSONs/CSVs are gitignored under `backend/eval/results/`.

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
│   │   ├── harness.py                   # Recall@K, Precision@K, false-match rate, line-overlap matching
│   │   ├── eval_runner.py               # End-to-end benchmark runner with ground-truth validation
│   │   ├── retrieval_eval.py            # Standalone retrieval arm evaluator
│   │   ├── track1_retrieval_phases.py   # Track 1 Phases 1-3 (BM25/Dense/Hybrid, gate, LSP)
│   │   ├── lsp_extractor.js             # Leak-free TypeScript 5.9.3 Language Service extractor
│   │   ├── validate_song_human.py       # Schema, dedup & ground-truth validator for song_human.json
│   │   ├── export_phase4_5_prompts.py   # Exports deduplicated Phase 4-5 Ollama /api/chat prompts
│   │   ├── score_phase4_5.py            # Post-generation citation & grading CSV generator
│   │   ├── build_judge_bundle.py        # Builds 87-item dual-judge bundle with source snippets
│   │   ├── reconcile_judges.py          # Computes Cohen's kappa, audit CSV & final summary tables
│   │   ├── clone_repos.py               # Clones open-source benchmark repos (e.g., zustand)
│   │   └── benchmark_data/              # Pinned song_dev, song_human & zustand_test benchmarks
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
- `qwen2.5-coder:3b` achieved **0/49** exact inline `file:start-end` citations in generated prose; authoritative line citations come from the retrieval payload rather than LLM text.
- Pre-RRF gating (`MIN_VECTOR_COSINE = 0.51`) cuts hallucination from **44.2% → 16.3%** but falsely rejects **17.2%** of conversational/typo-heavy `song_human` queries (especially `end_user` phrasing) when no LSP identifier is present.
- Leak-free LSP augmentation only fires when queries contain explicit code identifiers (0% hit rate on pure natural-language `song_dev` queries vs. 27.5% on `song_human` and 53.3% on `zustand_test`).
- No cross-file staleness invalidation on rename—dependent files update when saved or on full reindex.
- Not benchmarked on massive monorepos (10,000+ files).
- Chat-panel Q&A only in v1 (no inline ghost-text autocomplete).
