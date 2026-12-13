"""
Hybrid BM25 + vector retrieval with Reciprocal Rank Fusion (RRF).

Design decisions documented here and in ARCHITECTURE.md §2.2:

  Merge strategy: **Reciprocal Rank Fusion** (Cormack et al., SIGIR 2009).
  RRF scores each chunk as  sum( weight / (k + rank) )  across both result
  lists, where k=60 is the standard constant.  This avoids the normalization
  problem (BM25 scores are unbounded, cosine similarity is 0-1) because it
  operates on *ranks*, not raw scores.

  BM25 index caching: the tokenized corpus and BM25Okapi instance are cached
  in-process and invalidated whenever the collection version (chunk_count)
  changes (i.e. after a reindex or file-changed event).

  Similarity threshold (FR10): if config.MIN_VECTOR_COSINE is set and the top
  dense result's cosine score (vector_results[0].score) is below that
  threshold (or dense search returns no results), retrieve() short-circuits
  before RRF merging and returns [] unless LSP reference chunks exist, in
  which case only those LSP chunks are returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import chromadb
from rank_bm25 import BM25Okapi

import config
from ingestion.embedder import embed_query

# ---------------------------------------------------------------------------
# Chroma connection (reuses the same PersistentClient as indexer.py)
# ---------------------------------------------------------------------------
_chroma_client: chromadb.PersistentClient | None = None
_collection = None


def _get_collection():
    """Lazy-init the Chroma persistent client + collection with tuned HNSW parameters.

    Mirrors indexer._get_collection() exactly so that whichever module first
    touches the database always creates the collection with the correct HNSW
    settings from config.CHROMA_HNSW_METADATA.
    """
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        _collection = _chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata=config.CHROMA_HNSW_METADATA,
        )
    return _collection


# ---------------------------------------------------------------------------
# BM25 code-aware tokenizer
# ---------------------------------------------------------------------------
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_SUBTOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Extract identifiers without punctuation and split snake_case, camelCase,
    PascalCase, and acronym boundaries while keeping the lowercased full identifier.
    """
    tokens: list[str] = []
    for ident in _IDENT_RE.findall(text):
        if not ident.strip("_"):
            continue
        full = ident.lower()
        parts: list[str] = []
        for segment in ident.split("_"):
            if segment:
                parts.extend(p.lower() for p in _SUBTOKEN_RE.findall(segment))
        tokens.append(full)
        if parts and parts != [full]:
            tokens.extend(parts)
    return tokens


# ---------------------------------------------------------------------------
# BM25 index cache
# ---------------------------------------------------------------------------
_bm25_cache: dict | None = None  # {"count": int, "bm25": BM25Okapi, "docs": dict}


def invalidate_bm25_cache():
    """Called by indexer after reindex/file-changed to force a rebuild."""
    global _bm25_cache
    _bm25_cache = None


def _get_bm25_index():
    """Return (BM25Okapi instance, all_docs dict) — cached until chunk_count changes."""
    global _bm25_cache
    collection = _get_collection()
    current_count = collection.count()

    if _bm25_cache is not None and _bm25_cache["count"] == current_count:
        return _bm25_cache["bm25"], _bm25_cache["docs"]

    # Rebuild — pull entire collection.  Fine for repo sizes this project
    # targets (thousands of chunks, not millions).  See TODO in original
    # skeleton about caching if this becomes slow in Phase 5/6.
    all_docs = collection.get(include=["documents", "metadatas"])

    if not all_docs["ids"]:
        _bm25_cache = {"count": 0, "bm25": None, "docs": all_docs}
        return None, all_docs

    tokenized_corpus = [tokenize(doc) for doc in all_docs["documents"]]
    bm25 = BM25Okapi(tokenized_corpus)

    _bm25_cache = {"count": current_count, "bm25": bm25, "docs": all_docs}
    return bm25, all_docs


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class RetrievedChunk:
    file_path: str
    start_line: int
    end_line: int
    text: str
    score: float          # RRF score after fusion
    source: str           # "bm25" | "vector" | "both"
    bm25_rank: int | None = None
    vector_rank: int | None = None


# ---------------------------------------------------------------------------
# Individual search arms
# ---------------------------------------------------------------------------
def _vector_search(query: str, top_k: int) -> list[RetrievedChunk]:
    collection = _get_collection()
    query_vec = embed_query(query)
    results = collection.query(query_embeddings=[query_vec], n_results=top_k,
                               include=["documents", "metadatas", "distances"])

    chunks = []
    for rank, i in enumerate(range(len(results["ids"][0]))):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        chunks.append(RetrievedChunk(
            file_path=meta["file_path"],
            start_line=meta["start_line"],
            end_line=meta["end_line"],
            text=results["documents"][0][i],
            score=1.0 - distance,   # cosine similarity (higher=better)
            source="vector",
            vector_rank=rank + 1,
        ))
    return chunks


def _bm25_search(query: str, top_k: int) -> list[RetrievedChunk]:
    bm25, all_docs = _get_bm25_index()
    if bm25 is None:
        return []

    scores = bm25.get_scores(tokenize(query))
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    chunks = []
    for rank, idx in enumerate(ranked_indices):
        if scores[idx] <= 0:
            break  # no point returning zero-score results
        meta = all_docs["metadatas"][idx]
        chunks.append(RetrievedChunk(
            file_path=meta["file_path"],
            start_line=meta["start_line"],
            end_line=meta["end_line"],
            text=all_docs["documents"][idx],
            score=float(scores[idx]),
            source="bm25",
            bm25_rank=rank + 1,
        ))
    return chunks


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def _rrf_merge(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = config.RRF_K,
    vector_weight: float = config.VECTOR_WEIGHT,
    bm25_weight: float = config.BM25_WEIGHT,
) -> list[RetrievedChunk]:
    """Merge two ranked result lists using Reciprocal Rank Fusion.

    RRF score for a chunk = sum( weight / (k + rank) ) across both lists.
    Chunks appearing in only one list get a contribution of 0 from the other.
    """
    # Key: (file_path, start_line, end_line)
    merged: dict[tuple, RetrievedChunk] = {}

    for rank_1based, chunk in enumerate(vector_results, start=1):
        key = (chunk.file_path, chunk.start_line, chunk.end_line)
        rrf_score = vector_weight / (k + rank_1based)
        if key in merged:
            merged[key].score += rrf_score
            merged[key].source = "both"
            merged[key].vector_rank = rank_1based
        else:
            merged[key] = RetrievedChunk(
                file_path=chunk.file_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                text=chunk.text,
                score=rrf_score,
                source="vector",
                vector_rank=rank_1based,
            )

    for rank_1based, chunk in enumerate(bm25_results, start=1):
        key = (chunk.file_path, chunk.start_line, chunk.end_line)
        rrf_score = bm25_weight / (k + rank_1based)
        if key in merged:
            merged[key].score += rrf_score
            merged[key].source = "both"
            merged[key].bm25_rank = rank_1based
        else:
            merged[key] = RetrievedChunk(
                file_path=chunk.file_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                text=chunk.text,
                score=rrf_score,
                source="bm25",
                bm25_rank=rank_1based,
            )

    # Sort by RRF score descending
    return sorted(merged.values(), key=lambda c: c.score, reverse=True)


def _boost_active_file(
    merged: dict[tuple, "RetrievedChunk"],
    active_file: Optional[str],
) -> None:
    """F6: Multiply RRF scores for chunks from the user's active file.

    Modifies ``merged`` in place.  No-op if active_file is None.
    """
    if not active_file:
        return
    # Normalize path separators for comparison
    active_norm = active_file.replace("\\", "/")
    for chunk in merged.values():
        if chunk.file_path.replace("\\", "/") == active_norm:
            chunk.score *= config.ACTIVE_FILE_BOOST


def _fetch_lsp_chunks(
    lsp_references: list[dict],
) -> list["RetrievedChunk"]:
    """F7: Load chunks from Chroma that overlap with LSP reference locations.

    lsp_references is a list of {"file": str, "line": int} dicts coming from
    the VS Code extension's vscode.executeReferenceProvider call.  We look up
    chunks whose (file_path, start_line, end_line) range contains each
    reference line and return them as high-priority RetrievedChunk objects.
    """
    if not lsp_references:
        return []

    collection = _get_collection()
    lsp_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for ref in lsp_references:
        ref_file = ref.get("file", "").replace("\\", "/")
        ref_line = ref.get("line", 0)
        if not ref_file or not ref_line:
            continue

        try:
            # Fetch all chunks for this file, then filter by line range overlap
            results = collection.get(
                where={"file_path": ref_file},
                include=["documents", "metadatas"],
            )
            for i, doc_id in enumerate(results["ids"]):
                if doc_id in seen_ids:
                    continue
                meta = results["metadatas"][i]
                start_l = meta.get("start_line", 0)
                end_l   = meta.get("end_line", 0)
                if start_l <= ref_line <= end_l:
                    seen_ids.add(doc_id)
                    lsp_chunks.append(RetrievedChunk(
                        file_path=meta["file_path"],
                        start_line=start_l,
                        end_line=end_l,
                        text=results["documents"][i],
                        # Give LSP results the highest possible RRF score
                        # (equivalent to rank #1 in each search arm combined)
                        score=(config.VECTOR_WEIGHT + config.BM25_WEIGHT)
                              / (config.RRF_K + 1),
                        source="lsp",
                    ))
        except Exception:
            continue

    return lsp_chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def retrieve(
    query: str,
    top_k: int = config.TOP_K,
    active_file: Optional[str] = None,
    lsp_references: Optional[list[dict]] = None,
) -> list[RetrievedChunk]:
    """FR5: hybrid retrieval with RRF merge + FR10 threshold gating.

    F6: If active_file is set, boosts RRF scores for chunks from that file.
    F7: If lsp_references are provided, injects those exact chunks with
        high priority (they come from the TypeScript language server, so
        they are ground-truth references, not similarity guesses).

    Returns up to `top_k` chunks ranked by RRF score.
    If config.MIN_VECTOR_COSINE is set and the top dense cosine score is below
    that threshold, returns LSP reference chunks (if any) or [].
    """
    # Fetch more than top_k from each arm so RRF has enough candidates to merge
    fetch_k = top_k * 2

    vector_results = _vector_search(query, fetch_k)

    # FR10: pre-RRF dense cosine threshold gate
    if config.MIN_VECTOR_COSINE is not None:
        if not vector_results or vector_results[0].score < config.MIN_VECTOR_COSINE:
            if lsp_references:
                lsp_chunks = _fetch_lsp_chunks(lsp_references)
                if lsp_chunks:
                    return lsp_chunks[:top_k]
            return []

    bm25_results   = _bm25_search(query, fetch_k)

    merged = _rrf_merge(vector_results, bm25_results)
    # Convert list to dict for boost/injection mutations
    merged_dict: dict[tuple, RetrievedChunk] = {
        (c.file_path, c.start_line, c.end_line): c
        for c in merged
    }

    # F6: Boost active-file chunks
    _boost_active_file(merged_dict, active_file)

    # F7: Inject LSP reference chunks (may overwrite or add to merged set)
    if lsp_references:
        for lsp_chunk in _fetch_lsp_chunks(lsp_references):
            key = (lsp_chunk.file_path, lsp_chunk.start_line, lsp_chunk.end_line)
            if key in merged_dict:
                # Existing chunk gets the LSP score if it's higher
                if lsp_chunk.score > merged_dict[key].score:
                    merged_dict[key].score = lsp_chunk.score
                merged_dict[key].source = "lsp+" + merged_dict[key].source
            else:
                merged_dict[key] = lsp_chunk

    # Re-sort after mutations
    final = sorted(merged_dict.values(), key=lambda c: c.score, reverse=True)

    return final[:top_k]
