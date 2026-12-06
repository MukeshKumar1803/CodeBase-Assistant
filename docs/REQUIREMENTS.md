# Offline RAG-Based Codebase Assistant — Requirements Document

## 1. Overview

A VS Code extension that lets a developer ask natural-language questions about a JavaScript/TypeScript codebase and get grounded, cited answers — powered by a fully local RAG (Retrieval-Augmented Generation) pipeline. No code or query ever leaves the user's machine: embedding generation and LLM inference both run locally via Ollama/llama.cpp.

## 2. Scope

**In scope:**
- JavaScript/TypeScript codebases only
- VS Code extension front-end with a chat-panel UI
- Python backend performing ingestion, retrieval, and generation
- Fully offline/local inference (no cloud API calls for embeddings or generation)
- File-path + line-number citations on every answer
- Incremental reindexing when files are saved

**Explicitly out of scope (v1):**
- Languages other than JS/TS
- Inline/autocomplete-style suggestions (planned for a future version, not v1)
- Fine-tuning any model
- Multi-repo or enterprise-scale codebases (no defined support beyond what's tested — see Testing & Evaluation Plan)
- Cross-file staleness detection when a symbol is renamed (see Known Limitations)

## 3. Functional Requirements

| ID | Requirement |
|----|-------------|
| FR1 | Ingest and index a JS/TS codebase, excluding `node_modules`, `dist`, `build`, `.git`, and anything matched by `.gitignore` |
| FR2 | Chunk code using an AST-aware splitter (CodeSplitter, tree-sitter-based), falling back to line-based chunking when parsing fails |
| FR3 | Generate embeddings per chunk using jina-embeddings-v2-base-code (selected over UniXcoder and CodeXEmbed-400M after benchmarking — see `ARCHITECTURE.md` §6) |
| FR4 | Store vectors + metadata (file path, start/end line, chunk text) in a local Chroma collection |
| FR5 | Retrieve relevant chunks using hybrid search: BM25 (keyword) + vector similarity |
| FR6 | Generate answers using a locally-hosted Qwen2.5-Coder model via Ollama/llama.cpp (3B default, 7B optional) |
| FR7 | Display file path + line numbers for every chunk used in an answer |
| FR8 | Support multi-turn conversation: last 1–2 turns kept verbatim, older turns summarized into a running digest |
| FR9 | On file save, incrementally re-chunk and re-embed only the changed file, then upsert/delete affected vectors |
| FR10 | Handle failure states explicitly: Ollama unreachable, model not pulled, zero relevant chunks retrieved (requires a similarity-score threshold in retrieval, not just top-k — no threshold has been set yet; needs real query-score data from jina-embeddings-v2-base-code once integrated) |
| FR11 | Auto-pull the model via Ollama if the Ollama binary is present but the model isn't; if Ollama itself is missing, prompt the user with manual install instructions |

## 4. Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NFR1 | Fully offline inference — no external API calls for embeddings or generation |
| NFR2 | Must run acceptably on CPU-only consumer laptops. Validated baseline: Ryzen 7 5800HS, 16GB DDR4-3200 — 3B model ≈20 tok/s, 7B model ≈8 tok/s (CPU outperformed iGPU/Vulkan on this hardware). Embedding model (jina-embeddings-v2-base-code) on the same hardware: ≈395ms/chunk indexing, ≈66ms/query — not a bottleneck relative to generation |
| NFR3 | Responses stream token-by-token (SSE) so the UI feels responsive despite CPU-bound generation speed |
| NFR4 | User's code and queries never leave their machine — this is a stated privacy/security property, not just a performance choice |

## 5. Constraints

- Team of 4, working across one academic year (~9 productive months once exam periods are excluded)
- GPU access is limited to Colab/Kaggle (cloud) — useful for experimentation, not representative of end-user runtime hardware
- iGPU/Vulkan offload was benchmarked and found *slower* than CPU-only inference on the team's strongest available laptop. GPU offload is treated as a secondary/optional path, not the core architecture claim.

## 6. Known Limitations (documented, not solved in v1)

- **Cross-file staleness:** renaming a symbol in file A does not invalidate stale references in file B until B itself is edited and saved. Proper fix requires import/reference-graph tracking — explicitly deferred.
- **No reranking step** in retrieval — deferred as a stretch goal if time permits.
- **No large-scale testing** — behavior on codebases with 10,000+ files is untested and not claimed to work well.

## 7. Success Criteria

Not fixed arbitrarily up front. Concrete metrics (recall@k, latency targets, citation accuracy) are defined once the evaluation harness exists and a baseline has been measured — see `TESTING_EVALUATION_PLAN.md`.
