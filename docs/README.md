# Offline RAG-Based Codebase Assistant

A VS Code extension that answers natural-language questions about your JavaScript/TypeScript codebase using a fully local RAG pipeline. No code, query, or answer ever leaves your machine — embeddings and generation both run locally via Ollama/llama.cpp.

## Features

- Ask questions about your codebase in a chat panel, right inside VS Code
- Every answer cites the exact file path + line numbers it was grounded in
- Fully offline inference — your code never touches a cloud API
- Runs on CPU-only consumer laptops (validated: ~20 tok/s on a 3B model, ~8 tok/s on 7B)
- Automatically stays in sync as you edit — incremental reindexing on file save
- Multi-turn chat with conversation memory

## Quick Start

See [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md) for full setup instructions. Short version:

```bash
# Backend
cd backend && python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Extension
cd extension && npm install
# then press F5 in VS Code
```

Requires [Ollama](https://ollama.com/download) with `qwen2.5-coder:3b` pulled.

## Project Documentation

| Doc | Contents |
|---|---|
| [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) | Scope, functional/non-functional requirements, constraints, known limitations |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, data flow, API contracts, key technical decisions |
| [`docs/TASK_BREAKDOWN.md`](docs/TASK_BREAKDOWN.md) | Team roles, dependency chain, phased timeline |
| [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md) | Dev environment setup, repo structure, troubleshooting |
| [`docs/TESTING_EVALUATION_PLAN.md`](docs/TESTING_EVALUATION_PLAN.md) | Evaluation harness design, three-phase testing strategy |

## Known Limitations

- Scoped to JavaScript/TypeScript only
- No cross-file staleness detection — renaming a symbol elsewhere doesn't invalidate references until that file is itself re-saved
- Not tested at very large (10,000+ file) codebase scale
- No inline/autocomplete suggestions in v1 — chat panel only

## Tech Stack

VS Code Extension (TypeScript) · FastAPI · LlamaIndex (CodeSplitter) · jina-embeddings-v2-base-code · Chroma · Qwen2.5-Coder via Ollama/llama.cpp
