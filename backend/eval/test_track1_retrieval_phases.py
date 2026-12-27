"""Unit tests for backend/eval/track1_retrieval_phases.py."""

from __future__ import annotations

from eval.track1_retrieval_phases import (
    extract_query_identifiers,
    is_symbol_query,
    normalize_benchmark_items,
    verify_zero_non_gated_diffs,
)


def test_extract_query_identifiers_syntactic_only():
    q = "How does `createJSONStorage` work with setState() and StoreMutators or MAX_TOASTS?"
    ids = extract_query_identifiers(q)
    assert "createJSONStorage" in ids
    assert "setState" in ids
    assert "StoreMutators" in ids
    assert "MAX_TOASTS" in ids
    assert "How" not in ids
    assert "does" not in ids


def test_is_symbol_query_matches_extension_regex():
    assert is_symbol_query("What calls togglePlayback?") is True
    assert is_symbol_query("Where is usePlayerStore used?") is True
    assert is_symbol_query("How does the persist middleware save state?") is False


def test_normalize_benchmark_items_supports_song_human_schema():
    data = {
        "queries": [
            {
                "id": "SH-EU-A01",
                "question": "How do I like a song?",
                "answerable": True,
                "persona": "end_user",
                "ground_truth": {"file_path": "frontend/src/components/LikeButton.jsx", "start_line": 3, "end_line": 20},
                "evidence": "",
            },
            {
                "id": "SH-DEV-U01",
                "question": "How does WebRTC sync work?",
                "answerable": False,
                "persona": "developer",
                "ground_truth": None,
                "evidence": "0 hits",
            },
        ]
    }
    items = normalize_benchmark_items(data, "eval/benchmark_data/song_human.json")
    assert items[0]["correct_chunk_ids"] == ["frontend/src/components/LikeButton.jsx:3-20"]
    assert items[0]["persona"] == "end_user"
    assert items[1]["answerable"] is False
    assert items[1]["correct_chunk_ids"] == []


def test_verify_zero_non_gated_diffs_catches_mismatch():
    items = [
        {"id": "Q1"},
        {"id": "Q2"},
    ]
    base = [["a:1-5"], ["b:1-5"]]
    gated_ok = [["a:1-5"], []]
    gated_bad = [["c:1-5"], []]
    scores = [0.60, 0.40]

    assert verify_zero_non_gated_diffs(items, base, gated_ok, scores, 0.51) == []
    diffs = verify_zero_non_gated_diffs(items, base, gated_bad, scores, 0.51)
    assert len(diffs) == 1
    assert diffs[0]["id"] == "Q1"
