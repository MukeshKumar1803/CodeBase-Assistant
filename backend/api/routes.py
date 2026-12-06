"""
Routes matching docs/API_CONTRACT.md exactly.

Runs in mock mode by default (see config.py) so the extension can be built
and tested against real request/response shapes from day one. Each stubbed
section below is marked with who owns replacing it with the real thing.
"""

import asyncio
import json

import httpx

from fastapi import APIRouter
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

import config
from api.mock_data import MOCK_ANSWER_TOKENS, MOCK_CITATIONS, MOCK_HEALTH, MOCK_REINDEX_RESULT
from ingestion.indexer import index_workspace, index_file, delete_file, get_collection_stats
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

# Reindex-in-progress guard (naive, single-process — fine for a local single-user tool)
_reindex_in_progress = False


# --- Request models --------------------------------------------------------

class QueryRequest(BaseModel):
    session_id: str
    question: str
    workspace_path: str
    # F6: relative path of the user's active editor file (optional)
    active_file: str | None = None
    # F7: LSP reference locations from vscode.executeReferenceProvider (optional)
    lsp_references: list[dict] | None = None


class ReindexRequest(BaseModel):
    workspace_path: str


class FileChangedRequest(BaseModel):
    workspace_path: str
    file_path: str
    event: str  # "save" | "delete"


# --- GET /health -------------------------------------------------------

@router.get("/health")
async def health():
    if config.MOCK_INGESTION and config.MOCK_RETRIEVAL and config.MOCK_GENERATION:
        return MOCK_HEALTH

    # Build real health response, mixing real + mock per component.
    # Ingestion-owned fields come from Chroma; retrieval/generation stay
    # mock until Person 2/3 wire their pieces.
    chroma_stats = get_collection_stats()

    ollama_reachable = True
    model_available = True
    if not config.MOCK_GENERATION:
        from generation.ollama_client import check_ollama_reachable, check_model_available
        ollama_reachable = await check_ollama_reachable()
        model_available = await check_model_available() if ollama_reachable else False

    status = "ok" if (ollama_reachable and model_available and chroma_stats["chroma_ready"]) else "degraded"

    return {
        "status": status,
        "ollama_reachable": ollama_reachable,
        "model_available": model_available,
        "model_name": config.GENERATION_MODEL_DEFAULT,
        "chroma_ready": chroma_stats["chroma_ready"],
        "indexed_workspace": chroma_stats["indexed_workspace"],
        "chunk_count": chroma_stats["chunk_count"],
    }


# --- POST /reindex -------------------------------------------------------

@router.post("/reindex")
async def reindex(req: ReindexRequest):
    global _reindex_in_progress

    if config.MOCK_INGESTION:
        if _reindex_in_progress:
            return {"status": "already_running"}
        _reindex_in_progress = True
        await asyncio.sleep(0.5)  # simulate work so the extension's spinner has something to show
        _reindex_in_progress = False
        return {
            **MOCK_REINDEX_RESULT,
            "workspace_path": req.workspace_path,
        }

    # Real reindex path (Person 1)
    if _reindex_in_progress:
        return {"status": "already_running"}
    _reindex_in_progress = True
    try:
        result = index_workspace(req.workspace_path)
        return {
            "status": "completed",
            "workspace_path": req.workspace_path,
            "files_indexed": result.files_indexed,
            "chunks_created": result.chunks_created,
            "duration_ms": result.duration_ms,
        }
    finally:
        _reindex_in_progress = False


# --- POST /file-changed -------------------------------------------------------

@router.post("/file-changed")
async def file_changed(req: FileChangedRequest):
    if config.MOCK_INGESTION:
        await asyncio.sleep(0.1)
        return {"status": "processed", "chunks_updated": 6}

    # Real incremental reindex path (Person 1 / FR9)
    if req.event == "delete":
        deleted = delete_file(req.workspace_path, req.file_path)
        return {"status": "processed", "chunks_updated": deleted}
    else:
        chunks_updated = index_file(req.workspace_path, req.file_path)
        return {"status": "processed", "chunks_updated": chunks_updated}


# --- POST /query -------------------------------------------------------

@router.post("/query")
async def query(req: QueryRequest):
    async def event_generator():
        if config.MOCK_RETRIEVAL and config.MOCK_GENERATION:
            # FR10 no-match path: mock mode fires this for any question
            # containing "nomatch", so the extension's no-match UI can be
            # built today without a real similarity threshold existing yet.
            if "nomatch" in req.question.lower():
                yield {
                    "data": json.dumps({
                        "type": "no_match",
                        "message": "Nothing relevant found in this codebase for that question.",
                    })
                }
                return

            for token in MOCK_ANSWER_TOKENS:
                yield {"data": json.dumps({"type": "token", "content": token})}
                await asyncio.sleep(0.03)  # rough approximation of ~20 tok/s (NFR2)

            yield {"data": json.dumps({"type": "citations", "citations": MOCK_CITATIONS})}
            yield {"data": json.dumps({"type": "done"})}
            return

        # ── Real retrieval (Person 2 — Phase 2) ──────────────────────
        from retrieval.hybrid_search import retrieve

        try:
            chunks = retrieve(
                req.question,
                top_k=config.TOP_K,
                active_file=req.active_file,
                lsp_references=req.lsp_references,
            )
        except Exception as e:
            yield {"data": json.dumps({
                "type": "error",
                "code": "retrieval_failed",
                "message": f"Retrieval error: {e}",
            })}
            return

        # FR10: no relevant chunks above threshold → no_match
        if not chunks:
            yield {
                "data": json.dumps({
                    "type": "no_match",
                    "message": "Nothing relevant found in this codebase for that question.",
                })
            }
            return

        # Build citations from retrieved chunk metadata
        citations = [
            {
                "file": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
            }
            for c in chunks
        ]

        if config.MOCK_GENERATION:
            # Retrieval is real but generation is still mocked — show a
            # summary of what was retrieved so we can verify retrieval
            # quality without Ollama running.
            summary_lines = [f"Retrieved {len(chunks)} relevant chunk(s):\n"]
            for i, c in enumerate(chunks, 1):
                source_tag = f"[{c.source}]"
                summary_lines.append(
                    f"{i}. {c.file_path}:{c.start_line}-{c.end_line} "
                    f"{source_tag} (RRF score: {c.score:.4f})"
                )

            summary = "\n".join(summary_lines)
            # Stream the summary token-by-token (word-by-word for readability)
            for word in summary.split(" "):
                yield {"data": json.dumps({"type": "token", "content": word + " "})}
                await asyncio.sleep(0.02)

            yield {"data": json.dumps({"type": "citations", "citations": citations})}
            yield {"data": json.dumps({"type": "done"})}
            return

        # Real generation (Person 3 -- Phase 3)
        from generation.ollama_client import stream_answer, preflight_check

        # Pre-flight: check Ollama is running and model is pulled
        try:
            check = await preflight_check()
        except Exception:
            check = {"ollama_reachable": False, "model_available": False, "error": "Pre-flight check failed"}

        if not check["ollama_reachable"]:
            yield {"data": json.dumps({
                "type": "error",
                "code": "ollama_unreachable",
                "message": check.get("error", "Ollama is not running. Please start it with: ollama serve"),
            })}
            return

        if not check["model_available"]:
            yield {"data": json.dumps({
                "type": "error",
                "code": "model_not_pulled",
                "message": check.get("error", f"Model not found. Run: ollama pull {config.GENERATION_MODEL_DEFAULT}"),
            })}
            return

        # Stream tokens from Ollama
        try:
            async for token in stream_answer(req.question, chunks, session_id=req.session_id):
                yield {"data": json.dumps({"type": "token", "content": token})}
        except httpx.ConnectError:
            yield {"data": json.dumps({
                "type": "error",
                "code": "ollama_unreachable",
                "message": "Lost connection to Ollama during generation. Is it still running?",
            })}
            return
        except Exception as e:
            logger.exception("Generation error")
            yield {"data": json.dumps({
                "type": "error",
                "code": "generation_failed",
                "message": f"Generation error: {e}",
            })}
            return

        yield {"data": json.dumps({"type": "citations", "citations": citations})}
        yield {"data": json.dumps({"type": "done"})}

    return EventSourceResponse(event_generator())
