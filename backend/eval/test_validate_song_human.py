"""Unit tests for backend/eval/validate_song_human.py."""

from __future__ import annotations

import copy

from eval.validate_song_human import TARGET_COUNTS, validate_song_human


def _make_valid_dataset() -> dict:
    queries = []
    for (persona, ans), count in TARGET_COUNTS.items():
        tag = f"{'EU' if persona == 'end_user' else 'DEV'}-{'A' if ans else 'U'}"
        for i in range(1, count + 1):
            if ans:
                queries.append(
                    {
                        "id": f"SH-{tag}{i:02d}",
                        "question": f"Sample {persona} answerable question {i}?",
                        "answerable": True,
                        "persona": persona,
                        "ground_truth": {
                            "file_path": "frontend/src/App.jsx",
                            "start_line": 10,
                            "end_line": 20,
                        },
                        "evidence": "",
                    }
                )
            else:
                queries.append(
                    {
                        "id": f"SH-{tag}{i:02d}",
                        "question": f"Sample {persona} unanswerable question {i}?",
                        "answerable": False,
                        "persona": persona,
                        "ground_truth": None,
                        "evidence": f"rg 'feature_{tag}_{i}' returned 0 matches.",
                    }
                )
    return {"repo": "Song", "queries": queries}


def _valid_chroma_ranges() -> dict[str, list[tuple[int, int]]]:
    return {"frontend/src/App.jsx": [(1, 40)]}


def test_valid_dataset_passes():
    report = validate_song_human(
        _make_valid_dataset(),
        dev_questions=["Unrelated dev question?"],
        chroma_ranges=_valid_chroma_ranges(),
    )
    assert report["valid"] is True
    assert report["total"] == 40
    assert report["UNCOVERED_BY_INDEX"] == []
    assert report["duplicate_with_dev"] == []
    assert report["errors"] == []


def test_rejects_duplicate_with_dev_ignoring_case_and_punct():
    data = _make_valid_dataset()
    report = validate_song_human(
        data,
        dev_questions=["  sample   end_user answerable question 1  "],
        chroma_ranges=_valid_chroma_ranges(),
    )
    assert report["valid"] is False
    assert len(report["duplicate_with_dev"]) == 1


def test_rejects_uncovered_ground_truth():
    data = _make_valid_dataset()
    data["queries"][0]["ground_truth"] = {
        "file_path": "frontend/src/Missing.jsx",
        "start_line": 5,
        "end_line": 12,
    }
    report = validate_song_human(data, dev_questions=[], chroma_ranges=_valid_chroma_ranges())
    assert report["valid"] is False
    assert report["UNCOVERED_BY_INDEX"] == ["SH-EU-A01: frontend/src/Missing.jsx:5-12"]


def test_rejects_unanswerable_without_evidence_or_with_ground_truth():
    data = _make_valid_dataset()
    unans = next(q for q in data["queries"] if not q["answerable"])
    unans["evidence"] = "   "
    unans["ground_truth"] = {"file_path": "a.js", "start_line": 1, "end_line": 2}
    report = validate_song_human(data, dev_questions=[], chroma_ranges=_valid_chroma_ranges())
    assert report["valid"] is False
    assert any("ground_truth': null" in e for e in report["errors"])
    assert any("evidence" in e for e in report["errors"])


def test_rejects_wrong_persona_balance():
    data = _make_valid_dataset()
    bad = copy.deepcopy(data)
    bad["queries"].pop()
    report = validate_song_human(bad, dev_questions=[], chroma_ranges=_valid_chroma_ranges())
    assert report["valid"] is False
    assert any("Balance mismatch" in e for e in report["errors"])
