"""
Run with: pytest eval/test_harness.py
No pipeline, no backend server, no model downloads needed — this is exactly
why the harness functions take plain data instead of live API calls.
"""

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
    assert "citation_accuracy" in report
    assert "answer_relevance" in report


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
