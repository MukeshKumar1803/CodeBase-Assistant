# Architecture & Design Document

## 1. System Overview

Two main components communicating over a local HTTP connection:

- **VS Code Extension** (TypeScript) — chat panel UI, file-save event capture, Ollama/model setup checks
- **Python Backend** (FastAPI) — ingestion, retrieval, generation, reindexing

Communication: local HTTP (FastAPI), with Server-Sent Events (SSE) for streaming generated tokens back to the extension.

## 2. Components

### 2.1 Ingestion & Indexing
- Walks the workspace, respecting `.gitignore` plus a hardcoded exclude list (`node_modules`, `dist`, `build`, `.git`, `coverage`)
- Chunks `.js/.jsx/.ts/.tsx` files using LlamaIndex's `CodeSplitter` (tree-sitter, AST-aware — respects function/class boundaries)
- Falls back to line-based chunking for files that fail to parse
- Generates one embedding per chunk via jina-embeddings-v2-base-code (161M, encoder-only, 8,192-token context — loaded with `trust_remote_code=True`)
- Upserts each chunk (vector + file path + start/end line + raw text) into a local Chroma collection

### 2.2 Retrieval & Backend API
FastAPI service exposing:

| Endpoint | Purpose |
|---|---|
| `POST /query` | Takes a question + session ID, returns a streamed answer with cited chunks |
| `POST /reindex` | Manually triggers a full reindex of the workspace |
| `GET /health` | Reports backend status and whether Ollama/model are reachable |

Retrieval logic: hybrid search — BM25 (keyword) results and vector similarity results are both computed, merged, and deduplicated before being passed to generation. Also listens for file-save events (relayed by the extension) to trigger incremental re-chunking of the changed file only.

### 2.3 Generation & Prompting
- Model: Qwen2.5-Coder, served locally via Ollama/llama.cpp
  - Default: **3B** (validated ≈20 tok/s on CPU)
  - Optional: **7B** for stronger machines (validated ≈8 tok/s on CPU)
- Prompt structure: system instructions → retrieved chunks (labeled with file/line) → conversation digest → last 1–2 raw turns → current question
- Streams output token-by-token via SSE
- Multi-turn memory: last 1–2 turns kept verbatim; anything older is summarized into a running digest to keep the token budget predictable

### 2.4 VS Code Extension & Evaluation
- Chat panel webview (v1) — Copilot Chat-style UX; inline suggestions are a future-version item, not v1
- Renders streamed answers with file path + line number citations for every chunk used
- Sends file-save events to the backend to trigger incremental reindexing
- On activation: checks for the Ollama binary (prompts manual install if missing) and checks for the model (auto-pulls via `ollama pull` with a progress indicator if Ollama is present but the model isn't)
- Owns the evaluation harness (built early, used continuously — see `TESTING_EVALUATION_PLAN.md`)

## 3. Data Flow

```mermaid
flowchart LR
    A[VS Code Extension] -- question + session_id --> B[FastAPI Backend]
    B --> C[Hybrid Retrieval: BM25 + Vector]
    C --> D[(Chroma Vector Store)]
    C --> E[Generation: Qwen2.5-Coder via Ollama]
    E -- streamed tokens SSE --> A
    F[File Save Event] --> G[Incremental Re-chunk + Re-embed]
    G --> D
```

## 4. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| Extension | TypeScript, VS Code Webview API | Standard for VS Code extensions |
| Backend framework | FastAPI | Easy debugging, native streaming support, transferable skill |
| Chunking | LlamaIndex `CodeSplitter` (tree-sitter) + line-based fallback | AST-aware, respects code structure |
| Embeddings | jina-embeddings-v2-base-code | Benchmarked against UniXcoder and CodeXEmbed-400M on a 34-chunk/38-query set derived from Song-Frontend — best recall@1 (0.895 vs. 0.842 and 0.737), Apache 2.0 license, 8,192-token context avoids truncating large AST chunks. See §6 |
| Vector store | Chroma (local persistent mode) | Native upsert/delete, stores metadata + vectors together, no separate server process |
| Retrieval | Hybrid BM25 + vector similarity | Code search needs exact-match (names, strings) alongside semantic match |
| Generation | Qwen2.5-Coder via Ollama/llama.cpp | Small, code-tuned, benchmarked and confirmed usable on CPU-only hardware |

## 5. Vector Store Decision: Chroma

Chosen over FAISS and Qdrant specifically because of the incremental-reindexing requirement (FR9):

- **FAISS** has no native delete — would require wrapping with `IndexIDMap`, manual ID bookkeeping, and a separate metadata store for file paths/line numbers/text. Extra plumbing with no offsetting benefit here.
- **Qdrant** is built for scale (millions of vectors, multi-client access) this project doesn't need — it's a single-user, single-machine, local tool.
- **Chroma** natively supports upsert/delete by ID, stores vectors and metadata together, and runs in local persistent mode with no server process to manage. Directly fits the requirement without extra engineering.

## 6. Embedding Model Decision: jina-embeddings-v2-base-code

Originally scoped as UniXcoder without a comparative benchmark. Before Person 1 started ingestion work, three candidates were tested head-to-head on a 34-chunk / 38-query retrieval set built from real Song-Frontend code (not generic snippets), run on the team's validated CPU-only hardware baseline (Ryzen 7 5800HS):

| Model | recall@1 | recall@5 | ms/chunk (index) | ms/query | License |
|---|---|---|---|---|---|
| UniXcoder-base | 0.737 | 0.895 | 253.8 | 37.4 | Permissive |
| **jina-embeddings-v2-base-code** | **0.895** | 0.895 | 394.9 | 66.3 | **Apache 2.0** |
| SFR-Embedding-Code-400M_R (CodeXEmbed) | 0.842 | 0.895 | 1187.5 | 289.9 | CC-BY-NC-4.0 (research only) |

recall@5 ties across all three because the test set includes 4 deliberately unanswerable queries, which caps every model's achievable recall@5 at the same ceiling — recall@1 is the metric that actually separates them, and jina wins by a margin well outside what a 38-query set could produce by chance.

**Decision: jina-embeddings-v2-base-code.** It wins on retrieval quality, carries no license restriction (unlike CodeXEmbed's non-commercial-only terms), and its 8,192-token context avoids the truncation risk UniXcoder's much shorter limit creates for larger AST-chunked functions/classes. CodeXEmbed-400M is ruled out entirely — worse license, ~4.7x slower indexing, and it doesn't even win on accuracy.

**Known gap, not yet resolved by this decision:** none of the three models showed a distinguishable signal for the 4 unanswerable test queries — all returned 5 chunks with apparent confidence regardless of relevance. FR10 ("zero relevant chunks retrieved" → explicit no-match message) requires a similarity-score threshold on top of retrieval, not just top-k selection. This needs real score-distribution data from jina once it's wired into `/query` — see `TESTING_EVALUATION_PLAN.md`.

## 7. Context / Token Budget

- Retrieve top-5 chunks per query as a starting point (tune after the eval harness produces real data)
- Reserve roughly 2,000–3,000 tokens for retrieved context
- Remaining budget is split between the conversation digest and generation output

## 8. Failure Handling

| Scenario | Behavior |
|---|---|
| Ollama unreachable | Clear error surfaced in the chat panel — never a silent hang |
| Zero relevant chunks retrieved | Explicit "nothing relevant found in this codebase" message — never a hallucinated answer. Requires a similarity-score threshold in `/query`, not just top-k (see §6) — threshold value TBD once real query-score distributions exist |
| Model not pulled, Ollama present | Auto-pull with a visible progress indicator |
| Ollama binary missing | Notification with install link + "check again" button — not automated |

## 9. Repo Structure (Monorepo)

```
offline-rag-codebase-assistant/
├── extension/              # VS Code extension (TypeScript)
│   ├── src/
│   ├── package.json
│   └── ...
├── backend/                # Python FastAPI backend
│   ├── ingestion/          # chunking + embedding generation
│   ├── retrieval/          # hybrid search logic
│   ├── generation/         # Ollama integration, prompting
│   ├── api/                # FastAPI routes
│   ├── eval/               # evaluation harness + benchmark data
│   ├── requirements.txt
│   └── main.py
├── docs/                   # this document and its companions
├── README.md
└── .gitignore
```

## 10. Known Architectural Limitation

Cross-file staleness is not resolved by this architecture. Renaming a symbol in one file does not trigger reprocessing of other files that reference it. This is a documented v1 limitation, not a bug to silently work around.
