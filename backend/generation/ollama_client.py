"""
Generation module — Ollama integration for code Q&A (Phase 3).

Uses Ollama's /api/chat endpoint (message-based, role-separated) with
qwen2.5-coder for structured code-aware generation.

Features:
  - Structured system prompt with citation format instructions
  - Streamed token-by-token output via async generator
  - Multi-turn conversation memory (FR8): last N turns verbatim +
    running digest for older turns
  - Pre-flight checks: Ollama reachable + model pulled
  - Graceful error handling for all Ollama failure modes

Requires: pip install httpx
"""

import json
import logging
from typing import AsyncIterator

import httpx

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — tells the model how to behave
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a local codebase assistant. You answer questions about the user's JavaScript/TypeScript project.

CRITICAL CONSTRAINTS — FOLLOW THESE EXACTLY:
1. You have access ONLY to the code chunks shown in the "Retrieved Code Chunks" section below.
2. If a file, function, or pattern does not appear in the retrieved chunks, it does NOT exist. Period.
3. NEVER use your pre-trained knowledge about React, Redux, Zustand, or any framework to guess at code that isn't shown.
4. NEVER reference files, functions, classes, or variables that are not explicitly present in the retrieved chunks.
5. If you cannot answer from the provided chunks, respond with EXACTLY this phrase:
   "I could not find enough information in your codebase to answer this."
   Do NOT pad with general programming advice or guesses.
6. When referencing code, ALWAYS cite the exact file path and line range, e.g. `src/utils/helpers.ts:12-25`.
7. Use markdown code blocks with the correct language tag when showing code snippets.
8. Keep answers concise and grounded in the actual code shown. No filler text."""


# ---------------------------------------------------------------------------
# Session memory (FR8 — multi-turn digest)
# ---------------------------------------------------------------------------
# In-memory, lost on restart — acceptable for v1 single-user local tool.
# Key: session_id, Value: {"turns": [...], "digest": str}
_sessions: dict[str, dict] = {}


def _get_session(session_id: str) -> dict:
    if session_id not in _sessions:
        _sessions[session_id] = {"turns": [], "digest": ""}
    return _sessions[session_id]


def _update_session(session_id: str, question: str, answer: str):
    """Append the Q&A turn to session history. If history exceeds
    MAX_HISTORY_TURNS, compress older turns into the running digest."""
    session = _get_session(session_id)
    session["turns"].append({"question": question, "answer": answer})

    # Keep only the last N turns verbatim; compress older ones into digest
    while len(session["turns"]) > config.MAX_HISTORY_TURNS:
        old_turn = session["turns"].pop(0)
        # Simple compression: append a one-line summary to the digest
        summary = f"Q: {old_turn['question'][:100]} -> A: {old_turn['answer'][:200]}"
        session["digest"] = (session["digest"] + "\n" + summary).strip()

        # Cap the digest length
        if len(session["digest"]) > config.MAX_DIGEST_CHARS:
            session["digest"] = session["digest"][-config.MAX_DIGEST_CHARS:]


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------
def _format_chunks_for_prompt(chunks) -> str:
    """Format retrieved chunks as labeled code blocks for the LLM context."""
    parts = []
    for c in chunks:
        # Use markdown code block with file reference as a header
        lang = "tsx" if c.file_path.endswith((".tsx", ".jsx")) else "typescript"
        parts.append(
            f"### {c.file_path}:{c.start_line}-{c.end_line}\n"
            f"```{lang}\n{c.text}\n```"
        )
    return "\n\n".join(parts)


def build_messages(
    question: str,
    chunks,
    session_id: str,
    repo_map: str | None = None,
) -> list[dict]:
    """Build the message list for Ollama's /api/chat endpoint.

    Structure (ARCHITECTURE.md section 2.3):
      system -> repo map (F4) -> retrieved chunks -> digest -> recent turns -> question
    """
    session = _get_session(session_id)
    messages = []

    # 1. System prompt
    messages.append({"role": "system", "content": SYSTEM_PROMPT})

    # 2. F4: Repository map — gives the model architectural orientation so it
    #    doesn't confuse Zustand with Redux, Next.js with Express, etc.
    #    Lazy-imported to avoid circular dependency at module load time.
    if repo_map is None:
        try:
            from ingestion.indexer import get_repo_map
            repo_map = get_repo_map()
        except ImportError:
            repo_map = None

    if repo_map:
        messages.append({
            "role": "system",
            "content": repo_map,
        })

    # 3. Retrieved code context
    chunk_text = _format_chunks_for_prompt(chunks)
    messages.append({
        "role": "system",
        "content": f"## Retrieved Code Chunks\n\n{chunk_text}",
    })

    # 4. Conversation digest (if any older turns exist)
    if session["digest"]:
        messages.append({
            "role": "system",
            "content": f"## Previous Conversation Summary\n{session['digest']}",
        })

    # 5. Recent turns (verbatim)
    for turn in session["turns"]:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})

    # 6. Current question
    messages.append({"role": "user", "content": question})

    return messages


# ---------------------------------------------------------------------------
# Streaming generation
# ---------------------------------------------------------------------------
async def stream_answer(
    question: str,
    chunks,
    session_id: str,
    model: str = config.GENERATION_MODEL_DEFAULT,
) -> AsyncIterator[str]:
    """Stream answer tokens from Ollama's /api/chat endpoint.

    Yields individual token strings. The caller (routes.py) wraps each
    in an SSE event.

    After streaming completes, updates the session memory with the
    full Q&A turn for multi-turn support (FR8).
    """
    messages = build_messages(question, chunks, session_id)
    full_answer = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(config.OLLAMA_TIMEOUT)) as client:
        async with client.stream(
            "POST",
            f"{config.OLLAMA_HOST}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {
                    "num_gpu": 0,  # Force CPU-only (ARCHITECTURE.md -- validated on CPU)
                },
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message", {})
                token = msg.get("content", "")
                if token:
                    full_answer.append(token)
                    yield token
                if data.get("done"):
                    break

    # Update session memory after successful generation
    _update_session(session_id, question, "".join(full_answer))


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
async def check_ollama_reachable() -> bool:
    """Check if the Ollama server is running and responding."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{config.OLLAMA_HOST}/api/tags")
            return resp.status_code == 200
    except (httpx.RequestError, httpx.HTTPStatusError):
        return False


async def check_model_available(model: str = config.GENERATION_MODEL_DEFAULT) -> bool:
    """Check if the required model is pulled in Ollama."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{config.OLLAMA_HOST}/api/tags")
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
            # Ollama model names can include tag variants — match by prefix
            return any(
                m.get("name", "").startswith(model.split(":")[0])
                and model.split(":")[1] in m.get("name", "")
                for m in models
            ) or any(m.get("name", "") == model for m in models)
    except (httpx.RequestError, httpx.HTTPStatusError):
        return False


async def preflight_check() -> dict:
    """Run all generation pre-flight checks. Returns a status dict with
    actionable error messages for the user.

    Called at startup and by /health to give clear guidance when
    Ollama or the model is missing.
    """
    result = {
        "ollama_reachable": False,
        "model_available": False,
        "model_name": config.GENERATION_MODEL_DEFAULT,
        "error": None,
    }

    result["ollama_reachable"] = await check_ollama_reachable()
    if not result["ollama_reachable"]:
        result["error"] = (
            f"Ollama is not running at {config.OLLAMA_HOST}. "
            f"Please install Ollama from https://ollama.com and run: ollama serve"
        )
        return result

    result["model_available"] = await check_model_available()
    if not result["model_available"]:
        result["error"] = (
            f"Model '{config.GENERATION_MODEL_DEFAULT}' is not pulled. "
            f"Run: ollama pull {config.GENERATION_MODEL_DEFAULT}"
        )
        return result

    return result
