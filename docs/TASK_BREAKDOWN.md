# Team Task Breakdown & Sprint Plan

## Team Split (4 people, by pipeline stage)

| Person | Owns | Key Responsibilities |
|---|---|---|
| **1 — Ingestion & Indexing** | Codebase parsing, chunking, embeddings | Workspace walking + exclude rules, CodeSplitter integration, jina-embeddings-v2-base-code embedding generation, Chroma population |
| **2 — Retrieval & Backend API** | FastAPI service, hybrid search | API contract (`/query`, `/reindex`, `/health`), BM25 + vector merge logic, file-save → incremental reindex trigger |
| **3 — Generation & Prompting** | LLM integration | Ollama/llama.cpp wiring, prompt construction, SSE streaming, multi-turn digest logic, context/token budget management |
| **4 — Extension & Evaluation** | VS Code UI, eval harness | Chat panel webview, citation rendering, Ollama/model setup checks, evaluation harness (built early, used throughout) |

Note: Person 4's work is front-loaded in two different phases — evaluation harness work starts *before* the pipeline exists (so it's ready to measure things from day one), and UI work ramps up once the backend is functional. These don't collide in practice.

## Dependency Chain

Retrieval (Person 2) depends on Ingestion (Person 1) producing real indexed data to query against. Generation (Person 3) depends on Retrieval returning chunks to build prompts from. The Extension (Person 4) depends on the FastAPI API contract being defined — so **the API contract should be drafted and agreed on in Week 1–2**, even before it's fully implemented, so Person 4 isn't blocked.

## Timeline

| Phase | Timeframe | Focus | Owner(s) |
|---|---|---|---|
| 0. Setup | Weeks 1–2 (Aug) | Repo scaffolding, dev environment, API contract draft, synthetic benchmark draft, tooling install | All 4 |
| 1. Ingestion & Indexing | Aug–Sep | CodeSplitter chunking, UniXcoder embeddings, Chroma integration | Person 1 |
| 2. Retrieval Backend | Sep–Oct | Hybrid BM25+vector search, FastAPI implementation | Person 2 |
| 3. Generation Integration | Oct–Nov | Ollama + Qwen2.5-Coder wiring, prompting, SSE streaming, citation formatting | Person 3 |
| — Exam buffer — | Nov–Dec | Semester exams — expect near-zero project velocity, plan around it, don't ignore it | — |
| 4. VS Code Extension | Dec–Jan | Chat panel webview, extension↔backend wiring, citation display, Ollama/model setup UX | Person 4 |
| 5. Integration + Eval Round 2 | Jan–Feb | End-to-end testing, open-source repo evaluation, latency/quality tuning | All 4 |
| 6. Eval Round 3 + Polish | Feb–Mar | Dogfood on your own repos, collect final metrics, UI polish | All 4 |
| 7. Writeup + Demo Prep | Mar–Apr | Final report, presentation, viva prep, buffer for last-minute breakage | All 4 |

## Definition of Done — Per Phase

- **Phase 0:** Repo exists with agreed structure; API contract documented; each person can run their own component's dev environment locally
- **Phase 1:** Given a JS/TS repo, ingestion produces chunks with correct file/line metadata in Chroma, excluding `node_modules`/build artifacts
- **Phase 2:** `/query` endpoint returns relevant chunks for a hand-picked test question, verifiable against the synthetic benchmark
- **Phase 3:** `/query` returns a streamed, generated answer citing real file/line locations
- **Phase 4:** Extension shows a working chat panel; typing a question returns a streamed, cited answer inside VS Code
- **Phase 5:** System runs end-to-end on at least 2 real open-source JS/TS repos without crashing, with recorded metrics
- **Phase 6:** System tested on your own repos (e.g. Song-Frontend); final metrics collected and compared against Phase 5 baseline
- **Phase 7:** Report and demo ready; no open P0 bugs
