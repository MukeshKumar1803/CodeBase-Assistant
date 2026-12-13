"""
Run with: pytest eval/test_harness.py
No pipeline, no backend server, no model downloads needed — this is exactly
why the harness functions take plain data instead of live API calls.
"""

import pytest

import eval.harness as harness
from eval.harness import (
    TestCase, RunResult, recall_at_k, retrieval_precision, false_match_rate, run_report,
    _chunk_matches,
)


def _case(question, correct_ids):
    return TestCase(question=question, correct_chunk_ids=correct_ids)


def _result(case, retrieved_ids):
    return RunResult(
        test_case=case,
        retrieved_chunk_ids=retrieved_ids,
        answer_text="",
        citations=[],
        retrieval_latency_ms=50.0,
        generation_latency_ms=500.0,
    )


def test_recall_at_k_perfect():
    case = _case("q1", ["c1"])
    result = _result(case, ["c1", "c2", "c3"])
    assert recall_at_k([result], k=3) == 1.0


def test_recall_at_k_miss():
    case = _case("q1", ["c1"])
    result = _result(case, ["c2", "c3", "c4"])
    assert recall_at_k([result], k=3) == 0.0


def test_recall_at_k_ignores_unanswerable():
    # This is the exact bug the Pre-Phase-A run flagged: an unanswerable
    # query must not silently cap recall below what answerable queries earned.
    answerable = _result(_case("q1", ["c1"]), ["c1"])
    unanswerable = _result(_case("q2", []), [])
    assert recall_at_k([answerable, unanswerable], k=5) == 1.0


def test_false_match_rate_flags_confident_wrong_answers():
    # 2 unanswerable queries, one wrongly returns chunks anyway
    bad = _result(_case("nomatch1", []), ["c9"])
    good = _result(_case("nomatch2", []), [])
    assert false_match_rate([bad, good]) == 0.5


def test_false_match_rate_no_unanswerable_cases():
    result = _result(_case("q1", ["c1"]), ["c1"])
    assert false_match_rate([result]) == 0.0


def test_run_report_shape():
    case = _case("q1", ["c1"])
    result = _result(case, ["c1"])
    report = run_report([result], k=5)
    assert report["n_cases"] == 1
    assert "recall_at_5" in report
    assert "false_match_rate" in report
    assert "citation_accuracy" not in report
    assert "answer_relevance" in report


def test_citation_accuracy_removed():
    """citation_accuracy metric has been dropped from the eval harness."""
    assert not hasattr(harness, "citation_accuracy")


def test_chunk_matches_exact():
    """Exact chunk ID matching (file:start-end format)."""
    assert _chunk_matches("src/react.ts:42-58", "src/react.ts:42-58")
    assert not _chunk_matches("src/react.ts:42-58", "src/react.ts:10-20")


def test_chunk_matches_file_level():
    """File-level matching when correct_id has no line range."""
    assert _chunk_matches("src/react.ts:42-58", "src/react.ts")
    assert not _chunk_matches("src/react.ts:42-58", "src/vanilla.ts")


def test_recall_at_k_file_level_matching():
    """Recall works with file-path-only correct_chunk_ids (benchmark format)."""
    case = _case("q1", ["src/react.ts"])
    result = _result(case, ["src/react.ts:42-58", "src/other.ts:1-10"])
    assert recall_at_k([result], k=3) == 1.0


def test_chunk_matches_line_overlap():
    """Line-level IDs match when files match and line ranges overlap."""
    assert _chunk_matches("src/react.ts:42-58", "src/react.ts:50-70")
    assert _chunk_matches("src/react.ts:50-70", "src/react.ts:42-58")
    assert _chunk_matches("src/react.ts:45-50", "src/react.ts:42-58")
    assert _chunk_matches("src/react.ts:1-100", "src/react.ts:42-58")
    assert _chunk_matches("src/react.ts:42-58", "src/react.ts:58-70")
    assert _chunk_matches("src/react.ts:50", "src/react.ts:42-58")
    assert not _chunk_matches("src/react.ts:42-58", "src/react.ts:59-70")
    assert not _chunk_matches("src/react.ts:42-58", "src/vanilla.ts:42-58")


def test_chunk_matches_asymmetric_and_path_normalization():
    """Retrieved IDs without valid lines never match line-level ground truth."""
    assert not _chunk_matches("src/react.ts", "src/react.ts:42-58")
    assert not _chunk_matches("src/react.ts:58-42", "src/react.ts:42-58")
    assert not _chunk_matches("src/react.ts:bad", "src/react.ts:42-58")
    assert not _chunk_matches("src/react.ts:0-10", "src/react.ts:1-10")
    assert _chunk_matches("src\\react.ts:45-50", "src/react.ts:42-58")


@pytest.mark.parametrize(
    "bad_ground_truth",
    [
        "src/react.ts:58-42",
        "src/react.ts:0-10",
        "src/react.ts:0",
        "src/react.ts:abc",
        "src/react.ts:42-",
        "src/react.ts:-58",
        "src/react.ts:10-20-30",
        "src/react.ts:",
        ":42-58",
    ],
)
def test_chunk_matches_raises_on_invalid_ground_truth(bad_ground_truth):
    """Inverted or malformed ground-truth ranges raise ValueError."""
    with pytest.raises(ValueError):
        _chunk_matches("src/other.ts:1-10", bad_ground_truth)


def test_recall_and_precision_with_line_overlap():
    """recall_at_k and retrieval_precision credit overlapping line-level hits."""
    case = _case("q1", ["src/react.ts:42-58"])
    result = _result(case, ["src/other.ts:1-10", "src/react.ts:50-70"])
    assert recall_at_k([result], k=2) == 1.0
    assert retrieval_precision([result], k=2) == 0.5


def test_metrics_validate_ground_truth_when_retrieved_empty():
    """Invalid ground-truth ranges still raise even if retrieved_chunk_ids is empty."""
    case = _case("q1", ["src/react.ts:58-42"])
    result = _result(case, [])
    with pytest.raises(ValueError):
        recall_at_k([result], k=5)
    with pytest.raises(ValueError):
        retrieval_precision([result], k=5)
