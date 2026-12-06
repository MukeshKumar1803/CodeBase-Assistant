"""
Glues chunker.py + embedder.py → Chroma.

Handles full workspace reindexing (FR1-FR4) and incremental single-file
reindexing (FR9). Every chunk lands in Chroma with deterministic IDs
(``{relative_path}::{start}-{end}``) so upsert naturally overwrites stale
data from the same source location.

New in this version:
  - Meta-context injection (F3): every chunk's text is prefixed with a
    structured header describing the file's architectural role before
    embedding.  Both vector search and BM25 benefit.
  - Repository map (F4): a compressed folder tree with 1-line descriptions
    is generated at full-reindex time and stored in _repo_map for the
    generation module to inject into every prompt.
  - Hash caching (F5): MD5 hashes of file content are tracked so that
    incremental reindex (index_file) skips unchanged files entirely,
    saving Jina embedding CPU cycles on habitual Ctrl+S saves.

Owns: index_workspace, index_file, delete_file, get_collection_stats,
      get_repo_map.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb

import config
from ingestion.chunker import Chunk, chunk_file, chunk_workspace, walk_workspace
from ingestion.embedder import embed_texts
from ingestion.file_classifier import FileInfo, build_chunk_header, classify_file

_chroma_client: chromadb.PersistentClient | None = None
_collection: chromadb.Collection | None = None

# Track the last-indexed workspace so /health can report it.
_indexed_workspace: str | None = None

# F4: Repository map (generated at full-reindex time).
_repo_map: str | None = None

# F5: Content hash cache for incremental reindex skip logic.
# Maps relative_path → MD5 hex digest of last-indexed content.
_file_hashes: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _invalidate_retrieval_cache():
    """Notify the retrieval module that Chroma contents changed.

    Uses a lazy import to avoid a circular dependency (ingestion → retrieval
    → ingestion.embedder is fine, but retrieval → ingestion.indexer would loop).
    """
    try:
        from retrieval.hybrid_search import invalidate_bm25_cache
        invalidate_bm25_cache()
    except ImportError:
        pass  # retrieval module not installed/loaded yet — safe to ignore


def _get_collection() -> chromadb.Collection:
    """Lazy-init the Chroma persistent client + collection with tuned HNSW parameters.

    HNSW index parameters (hnsw:M, hnsw:construction_ef) are baked into the
    index graph at creation time. If these values are changed in config.py, the
    .chroma directory must be deleted and the indexer re-run to take effect.
    hnsw:search_ef is applied at query time and takes effect immediately.
    """
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        _collection = _chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata=config.CHROMA_HNSW_METADATA,
        )
    return _collection


def _chunk_id(chunk: Chunk) -> str:
    """Deterministic, human-readable Chroma document ID.

    Format: ``src/utils/helpers.ts::12-34``
    Using ``::`` as separator because ``:`` appears in Windows paths and
    single-colon line references (``file:line``), making ``::`` unambiguous.
    """
    return f"{chunk.file_path}::{chunk.start_line}-{chunk.end_line}"


def _deduplicate_ids(ids: list[str]) -> list[str]:
    """Append ``#2``, ``#3`` etc. when the AST chunker produces multiple
    chunks at the same line range (e.g. a type keyword and an export
    statement both mapping to line 19)."""
    seen: dict[str, int] = {}
    unique: list[str] = []
    for raw_id in ids:
        count = seen.get(raw_id, 0) + 1
        seen[raw_id] = count
        unique.append(raw_id if count == 1 else f"{raw_id}#{count}")
    return unique


# ---------------------------------------------------------------------------
# F3: Meta-context header building
# ---------------------------------------------------------------------------

def _build_file_header(file_path: str, workspace_root: Path) -> str:
    """Read the file and produce its meta-context header string.

    Returns empty string on any IO/classification error so the pipeline
    degrades gracefully rather than crashing.
    """
    try:
        abs_path = workspace_root / file_path
        text = abs_path.read_text(encoding="utf-8", errors="ignore")
        info = classify_file(text, file_path)
        return build_chunk_header(info, file_path)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# F4: Repository map generation
# ---------------------------------------------------------------------------

def _generate_repo_map(workspace_root: str, files: list[Path]) -> str:
    """Generate a compressed directory tree with 1-line descriptions.

    Format (printed as indented tree):
      src/
        stores/
          playerStore.js     — Zustand Store: usePlayerStore
        components/
          Player.tsx         — React Component: Player
    """
    root = Path(workspace_root)
    # Group files by their parent directories
    tree: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        rel = path.relative_to(root)
        tree[str(rel.parent).replace("\\", "/")].append(path)

    lines = ["## Repository Structure\n"]
    for dir_path in sorted(tree.keys()):
        # Indent by depth
        depth = dir_path.count("/") + 1 if dir_path != "." else 0
        prefix = "  " * depth
        dir_label = dir_path.split("/")[-1] if dir_path != "." else root.name
        lines.append(f"{prefix}{dir_label}/")

        for path in sorted(tree[dir_path], key=lambda p: p.name):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                info = classify_file(text, str(path.relative_to(root)))
                exports_part = f": {', '.join(info.exports)}" if info.exports else ""
                desc = f"{info.file_type}{exports_part}"
            except Exception:
                desc = "Module"
            file_prefix = "  " * (depth + 1)
            lines.append(f"{file_prefix}{path.name:<40} — {desc}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Upsert helpers
# ---------------------------------------------------------------------------

def _upsert_chunks(chunks: list[Chunk], workspace_root: Optional[Path] = None) -> int:
    """Embed a batch of chunks and upsert them into Chroma.

    F3: If workspace_root is provided, prepend meta-context headers to each
    chunk's text before embedding.  The header-augmented text is stored in
    Chroma so both vector and BM25 search benefit.

    Returns the number of chunks upserted.
    """
    if not chunks:
        return 0

    collection = _get_collection()

    # Build texts, optionally prepending meta-context header (F3)
    if workspace_root is not None:
        # Group chunks by file_path to avoid re-reading / re-classifying each file
        file_headers: dict[str, str] = {}
        texts: list[str] = []
        for c in chunks:
            if c.file_path not in file_headers:
                file_headers[c.file_path] = _build_file_header(c.file_path, workspace_root)
            header = file_headers[c.file_path]
            texts.append(header + c.text if header else c.text)
    else:
        texts = [c.text for c in chunks]

    ids = _deduplicate_ids([_chunk_id(c) for c in chunks])
    metadatas = [
        {
            "file_path":    c.file_path,
            "start_line":   c.start_line,
            "end_line":     c.end_line,
            "chunk_method": c.chunk_method,
        }
        for c in chunks
    ]

    # Embed in one call (embedder.py handles internal batching)
    embeddings = embed_texts(texts)

    # Chroma's upsert limit per call is implementation-defined; batch in
    # groups of 500 to stay safe.
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        end = i + batch_size
        collection.upsert(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )

    return len(ids)


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

@dataclass
class IndexResult:
    """Mirrors the /reindex response shape from API_CONTRACT.md."""
    files_indexed: int
    chunks_created: int
    duration_ms: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def index_workspace(workspace_root: str) -> IndexResult:
    """FR1-FR4: Full reindex — walk, chunk, embed, upsert everything.

    Clears the existing collection first so stale chunks from deleted files
    don't persist. This makes full reindex idempotent.

    Also generates the repository map (F4) and resets the hash cache (F5).
    """
    global _indexed_workspace, _repo_map, _file_hashes
    start = time.perf_counter()

    collection = _get_collection()
    # Wipe existing data for a clean slate.
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    # F5: Reset hash cache on full reindex (everything gets re-embedded)
    _file_hashes = {}

    root = Path(workspace_root)
    files = walk_workspace(workspace_root)
    all_chunks: list[Chunk] = []
    for path in files:
        chunks = chunk_file(path, root)
        # F5: Record hash for each successfully chunked file
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
            rel_path = str(path.relative_to(root)).replace("\\", "/")
            _file_hashes[rel_path] = hashlib.md5(content.encode()).hexdigest()
        except Exception:
            pass
        all_chunks.extend(chunks)

    chunks_created = _upsert_chunks(all_chunks, workspace_root=root)

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    _indexed_workspace = workspace_root

    # F4: Generate repository map after indexing
    try:
        _repo_map = _generate_repo_map(workspace_root, files)
    except Exception:
        _repo_map = None

    # Invalidate BM25 cache so retrieval picks up the new data.
    _invalidate_retrieval_cache()

    return IndexResult(
        files_indexed=len(files),
        chunks_created=chunks_created,
        duration_ms=elapsed_ms,
    )


def index_file(workspace_root: str, file_path: str) -> int:
    """FR9: Incremental reindex for a single file.

    F5: Skips re-embedding if file content hasn't changed (hash check).
    Deletes old chunks, re-chunks, re-embeds, upserts new chunks.
    Returns the number of new chunks created (0 if unchanged).
    """
    root = Path(workspace_root)
    abs_path = Path(file_path)

    # Compute relative path (what's stored in Chroma metadata)
    try:
        rel_path = str(abs_path.relative_to(root)).replace("\\", "/")
    except ValueError:
        # file_path is already relative
        rel_path = file_path.replace("\\", "/")
        abs_path = root / file_path

    # F5: Hash check — skip if file content hasn't changed
    if abs_path.exists():
        try:
            content = abs_path.read_text(encoding="utf-8", errors="ignore")
            new_hash = hashlib.md5(content.encode()).hexdigest()
            if _file_hashes.get(rel_path) == new_hash:
                return 0  # Unchanged — skip embedding entirely
        except Exception:
            pass  # If hash check fails, proceed with normal reindex
    else:
        content = None
        new_hash = None

    # Delete old chunks for this file
    delete_file_chunks(rel_path)

    # Re-chunk and upsert
    if not abs_path.exists():
        _invalidate_retrieval_cache()
        return 0

    chunks = chunk_file(abs_path, root)
    count = _upsert_chunks(chunks, workspace_root=root)

    # F5: Update hash after successful upsert
    if new_hash:
        _file_hashes[rel_path] = new_hash

    _invalidate_retrieval_cache()
    return count


def delete_file_chunks(rel_path: str) -> int:
    """Delete all chunks in Chroma whose file_path matches ``rel_path``.

    Used by index_file (before re-upserting) and by the /file-changed
    ``event: "delete"`` path.

    Returns the count of deleted chunks.
    """
    collection = _get_collection()
    # Normalize path separators
    normalized = rel_path.replace("\\", "/")
    existing = collection.get(where={"file_path": normalized})
    if not existing["ids"]:
        existing = collection.get(where={"file_path": rel_path})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        _invalidate_retrieval_cache()
        return len(existing["ids"])
    return 0


def delete_file(workspace_root: str, file_path: str) -> int:
    """Delete all chunks for a file. Handles both absolute and relative paths."""
    root = Path(workspace_root)
    abs_path = Path(file_path)
    try:
        rel_path = str(abs_path.relative_to(root))
    except ValueError:
        rel_path = file_path
    return delete_file_chunks(rel_path)


def get_collection_stats() -> dict:
    """Used by /health to report ingestion state."""
    try:
        collection = _get_collection()
        return {
            "chroma_ready": True,
            "chunk_count": collection.count(),
            "indexed_workspace": _indexed_workspace,
        }
    except Exception:
        return {
            "chroma_ready": False,
            "chunk_count": 0,
            "indexed_workspace": None,
        }


def get_repo_map() -> Optional[str]:
    """F4: Return the repository map generated at last full reindex.

    Returns None if no full reindex has been run yet.
    Called by generation/ollama_client.py to inject into prompts.
    """
    return _repo_map


def init_collection() -> None:
    """Eagerly create/open the Chroma collection at startup.

    Called from the FastAPI lifespan so the first /reindex call doesn't
    eat a cold-start penalty for Chroma initialization.
    """
    _get_collection()
