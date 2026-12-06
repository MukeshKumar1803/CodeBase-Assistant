# API Contract — Extension ↔ Backend

Status: **draft, agreed Phase 0**. Implementations may lag this doc during Phase 0-2, but the *shape* below should not change without updating this file and telling Person 4 — that's the whole point of writing it now.

All endpoints are local HTTP, `http://localhost:8000` by default. No auth — single-user, local-only tool (NFR4).

Every route below already exists in `backend/api/routes.py`, running in **mock mode** (see `backend/config.py`). Mock mode returns realistic, correctly-shaped fake data so the extension can be built and tested today, before ingestion/retrieval/generation are real. Each owning person flips their piece to real once it's ready; the contract doesn't change when they do.

---

## `GET /health`

Polled by the extension on activation and periodically while running, to drive the setup-check UX (FR11) and surface Ollama/model problems (FR10, ARCHITECTURE.md §8).

**Response `200`:**
```json
{
  "status": "ok",
  "ollama_reachable": true,
  "model_available": true,
  "model_name": "qwen2.5-coder:3b",
  "chroma_ready": true,
  "indexed_workspace": "/absolute/path/to/workspace",
  "chunk_count": 842
}
```

`status` is `"ok"` only if `ollama_reachable`, `model_available`, and `chroma_ready` are all true. Otherwise `"degraded"`. The extension should render specific guidance per failing field, not just a generic error — that's the difference between this and a silent hang (ARCHITECTURE.md §8).

`indexed_workspace` and `chunk_count` are `null` / `0` before any ingestion has run.

---

## `POST /reindex`

Manually triggers a full reindex (FR1, FR2, FR3, FR4). **Synchronous for v1** — the request blocks until reindexing finishes. This is a deliberate simplification, not an oversight: v1 has no job-queue infrastructure, and blocking is an acceptable UX for a single-user local tool as long as the extension shows a progress indicator client-side (spinner + elapsed time is enough; the backend does not stream progress in v1). Revisit as a stretch goal only if full-repo reindex latency turns out to be a real problem in Phase 5/6 testing.

**Request:**
```json
{
  "workspace_path": "/absolute/path/to/workspace"
}
```

**Response `200`:**
```json
{
  "status": "completed",
  "workspace_path": "/absolute/path/to/workspace",
  "files_indexed": 214,
  "chunks_created": 842,
  "duration_ms": 51200
}
```

**Response `409`** (reindex already in progress):
```json
{ "status": "already_running" }
```

---

## `POST /file-changed`

Sent by the extension on file save (and delete, if detected) to trigger incremental re-chunk/re-embed of just that file (FR9). This is separate from `/reindex` because it's a much cheaper, much more frequent operation.

**Request:**
```json
{
  "workspace_path": "/absolute/path/to/workspace",
  "file_path": "src/components/PlayerControls.tsx",
  "event": "save"
}
```
`event` is `"save"` or `"delete"`.

**Response `200`:**
```json
{
  "status": "processed",
  "chunks_updated": 6
}
```

---

## `POST /query`

The core interaction. Takes a question, streams back an answer.

**Request:**
```json
{
  "session_id": "b1e2c3d4-...",
  "question": "Where do we handle the play/pause button click?",
  "workspace_path": "/absolute/path/to/workspace"
}
```

**Response:** `text/event-stream` (SSE). Each event's `data` field is a JSON object with a `type` discriminator. The extension should switch on `type`, not assume a fixed event order beyond: zero or more `token` events, then exactly one terminal event (`citations`, `no_match`, or `error`).

```
event: message
data: {"type": "token", "content": "The"}

event: message
data: {"type": "token", "content": " play/pause"}

event: message
data: {"type": "token", "content": " handler"}

... (more tokens) ...

event: message
data: {"type": "citations", "citations": [
  {"file": "src/components/PlayerControls.tsx", "start_line": 42, "end_line": 58},
  {"file": "src/hooks/usePlayback.ts", "start_line": 12, "end_line": 20}
]}

event: message
data: {"type": "done"}
```

**No-match case (FR10)** — retrieval found nothing above the similarity threshold. No `token` events are sent; the terminal event is:
```
event: message
data: {"type": "no_match", "message": "Nothing relevant found in this codebase for that question."}
```
The extension renders this as-is — do not invent a generated-sounding answer around it. The similarity threshold itself is not yet set (see `ARCHITECTURE.md` §6, `TESTING_EVALUATION_PLAN.md`); mock mode fires `no_match` for any question containing the literal string `"nomatch"`, so the extension's no-match UI path can be built and tested today without a real threshold existing yet.

**Error case:**
```
event: message
data: {"type": "error", "code": "ollama_unreachable", "message": "Ollama is not running."}
```
Known `code` values: `ollama_unreachable`, `model_not_pulled`, `retrieval_failed`, `generation_failed`.

---

## Field ownership

| Field / behavior | Real implementation owned by |
|---|---|
| `chunk_count`, `files_indexed`, `chunks_created`, `chunks_updated` | Person 1 (Ingestion) |
| `citations`, retrieval correctness, `no_match` trigger | Person 2 (Retrieval) |
| `token` stream content, `error` codes for generation | Person 3 (Generation) |
| Everything as consumed by the extension UI | Person 4 (Extension) |

## Change process

If a real implementation needs the contract to change (a field renamed, a new event type), update this file in the same PR as the implementation change and flag it to the group — don't let the extension silently drift out of sync with what the backend actually returns.
