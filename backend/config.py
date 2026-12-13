"""
Central config for the backend. Phase 0 default: everything runs in MOCK_MODE
so Person 4 can build the extension against realistic /query, /reindex,
/health, /file-changed responses today, without waiting on Persons 1-3.

Each owning person flips their piece of MOCK_MODE off once their component
is real and wired in. See docs/API_CONTRACT.md "Field ownership" table.
"""

import os
from dotenv import load_dotenv
load_dotenv()

# --- Mock mode -----------------------------------------------------------
# True: routes return canned-but-realistic data (see api/mock_data.py)
# False: routes call into the real ingestion/retrieval/generation modules
#
# Flip per-component as each person finishes their piece, e.g. once
# ingestion is real but retrieval/generation aren't yet:
#   MOCK_INGESTION = False
#   MOCK_RETRIEVAL = True
#   MOCK_GENERATION = True
MOCK_MODE = os.getenv("MOCK_MODE", "true").lower() == "true"
MOCK_INGESTION = os.getenv("MOCK_INGESTION", str(MOCK_MODE)).lower() == "true"
MOCK_RETRIEVAL = os.getenv("MOCK_RETRIEVAL", str(MOCK_MODE)).lower() == "true"
MOCK_GENERATION = os.getenv("MOCK_GENERATION", str(MOCK_MODE)).lower() == "true"

# --- Models ----------------------------------------------------------------
EMBEDDING_MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"  # ARCHITECTURE.md §6
EMBEDDING_DIM = 768
EMBEDDING_MAX_TOKENS = 8192

GENERATION_MODEL_DEFAULT = "qwen2.5-coder:3b"   # ARCHITECTURE.md §2.3
GENERATION_MODEL_LARGE = "qwen2.5-coder:7b"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# --- Generation (Phase 3) -------------------------------------------------
MAX_HISTORY_TURNS = 2        # recent Q&A turns kept verbatim in prompt
MAX_DIGEST_CHARS = 1500      # running conversation digest character cap
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))  # seconds

# --- Storage -----------------------------------------------------------
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./.chroma")
CHROMA_COLLECTION_NAME = "codebase_chunks"

# HNSW vector-index tuning passed to ChromaDB/hnswlib at collection creation time.
# hnsw:M and hnsw:construction_ef are ONLY applied when the collection is first
# created on disk — they are permanently baked into the index graph structure.
# hnsw:search_ef is applied at query time and can be changed without re-indexing.
# NOTE: If you change hnsw:M or hnsw:construction_ef, delete the .chroma
# directory and re-run the indexer to rebuild the index with the new parameters.
CHROMA_HNSW_METADATA: dict = {
    "hnsw:space": "cosine",        # Cosine similarity for semantic code search
    "hnsw:construction_ef": 128,   # Deeper link analysis during index build (default: 100)
    "hnsw:search_ef": 64,          # Higher recall accuracy during retrieval (default: 10)
    "hnsw:M": 16,                  # Max bi-directional links per node; optimal for 768-dim (default: 16)
}

# --- Ingestion -----------------------------------------------------------
EXCLUDE_DIRS = {"node_modules", "dist", "build", ".git", "coverage"}
SUPPORTED_EXTENSIONS = {".js", ".jsx", ".ts", ".tsx"}

# --- Retrieval -----------------------------------------------------------
TOP_K = 5  # ARCHITECTURE.md §7 — starting point, tune after eval harness has real data
# FR10 / ARCHITECTURE.md §6: minimum top-1 dense vector cosine similarity
# required before running RRF fusion and returning results.
# Disabled by default (None) until calibrated from threshold sweep results.
_min_vector_cosine_env = os.getenv("MIN_VECTOR_COSINE", "").strip()
MIN_VECTOR_COSINE: float | None = (
    None
    if _min_vector_cosine_env.lower() in ("", "none")
    else float(_min_vector_cosine_env)
)

# Reciprocal Rank Fusion parameters (Phase 2)
RRF_K = int(os.getenv("RRF_K", "60"))           # standard RRF constant
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "1.0"))   # relative weight for BM25 arm
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "1.0")) # relative weight for vector arm

# F6: Active file boost — multiplier applied to RRF scores for chunks from the
# user's currently open file.  1.5x = active file chunks jump ~33% higher in
# the merged ranking.  Tune via env var after Phase 5/6 evaluation.
ACTIVE_FILE_BOOST = float(os.getenv("ACTIVE_FILE_BOOST", "1.5"))

# --- Server -----------------------------------------------------------
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8000"))
