"""
Realistic canned responses for MOCK_MODE. Shapes here must match
docs/API_CONTRACT.md exactly — if you change one, change the other.
"""

MOCK_ANSWER_TOKENS = [
    "The", " play/pause", " button's", " click", " handler", " lives", " in",
    " `PlayerControls.tsx`.", " It", " calls", " `togglePlayback()`", " from",
    " the", " `usePlayback`", " hook,", " which", " updates", " the", " audio",
    " element's", " `paused`", " state", " and", " re-renders", " the", " icon.",
]

MOCK_CITATIONS = [
    {"file": "src/components/PlayerControls.tsx", "start_line": 42, "end_line": 58},
    {"file": "src/hooks/usePlayback.ts", "start_line": 12, "end_line": 20},
]

MOCK_HEALTH = {
    "status": "ok",
    "ollama_reachable": True,
    "model_available": True,
    "model_name": "qwen2.5-coder:3b",
    "chroma_ready": True,
    "indexed_workspace": "/home/user/Song-Frontend",
    "chunk_count": 842,
}

MOCK_REINDEX_RESULT = {
    "status": "completed",
    "files_indexed": 214,
    "chunks_created": 842,
    "duration_ms": 51200,
}
