"""Unit tests for retrieval-only evaluation metrics (no Ollama or model downloads)."""

from eval.harness import RunResult, TestCase
from eval.retrieval_eval import (
    compute_arm_metrics,
    find_duplicate_chunk_coords,
    find_hybrid_misses_where_dense_hits,
    mean_reciprocal_rank,
    split_top_cosine_scores,
)


def _case(q: str, ids: list[str]) -> TestCase:
    return TestCase(question=q, correct_chunk_ids=ids)


def _result(case: TestCase, retrieved_ids: list[str]) -> RunResult:
    return RunResult(
        test_case=case,
        retrieved_chunk_ids=retrieved_ids,
        answer_text="",
        citations=[],
        retrieval_latency_ms=10.0,
        generation_latency_ms=0.0,
    )


def test_mean_reciprocal_rank_uses_overlap_and_ignores_unanswerable():
    c1 = _case("q1", ["a.js:10-20"])
    c2 = _case("q2", ["b.js:30-40"])
    c3 = _case("q3", ["c.js:50-60"])
    u1 = _case("unans", [])

    results = [
        _result(c1, ["a.js:15-25", "x.js:1-5"]),          # rank 1 -> 1.0
        _result(c2, ["x.js:1-5", "y.js:1-5", "b.js:35"]), # rank 3 -> 1/3
        _result(c3, ["x.js:1-5", "y.js:1-5"]),            # miss   -> 0.0
        _result(u1, ["x.js:1-5"]),                        # ignored
    ]

    expected = (1.0 + (1.0 / 3.0) + 0.0) / 3.0
    assert abs(mean_reciprocal_rank(results, k=5) - expected) < 1e-9


def test_compute_arm_metrics_reports_r1_r5_mrr_p5():
    c1 = _case("q1", ["a.js:10-20"])
    c2 = _case("q2", ["b.js:30-40"])
    u1 = _case("unans", [])

    results = [
        _result(c1, ["a.js:10-15", "x.js:1-5", "x.js:6-10", "x.js:11-15", "x.js:16-20"]),
        _result(c2, ["x.js:1-5", "b.js:35-45", "b.js:38-42", "x.js:6-10", "x.js:11-15"]),
        _result(u1, ["x.js:1-5"]),
    ]

    metrics = compute_arm_metrics(results)
    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_5"] == 1.0
    assert abs(metrics["mrr"] - 0.75) < 1e-9
    # q1 precision@5 = 1/5 = 0.2; q2 precision@5 = 2/5 = 0.4 -> avg = 0.3
    assert abs(metrics["precision_at_5"] - 0.3) < 1e-9


def test_split_top_cosine_scores_separates_answerable_and_unanswerable():
    entries = [
        {"question": "ans1", "answerable": True, "top_cosine": 0.72, "top_dense_id": "a.js:1-5"},
        {"question": "unans1", "answerable": False, "top_cosine": 0.41, "top_dense_id": "b.js:1-5"},
        {"question": "ans2", "answerable": True, "top_cosine": 0.60, "top_dense_id": "c.js:1-5"},
    ]

    split = split_top_cosine_scores(entries)
    assert len(split["answerable"]) == 2
    assert len(split["unanswerable"]) == 1
    assert split["answerable_summary"]["min"] == 0.60
    assert split["answerable_summary"]["max"] == 0.72
    assert abs(split["answerable_summary"]["mean"] - 0.66) < 1e-9
    assert split["unanswerable_summary"]["mean"] == 0.41


def test_find_duplicate_chunk_coords_detects_same_file_and_lines():
    ids = ["a.js::1-10", "a.js::1-10#2", "b.js::5-20"]
    metadatas = [
        {"file_path": "a.js", "start_line": 1, "end_line": 10},
        {"file_path": "a.js", "start_line": 1, "end_line": 10},
        {"file_path": "b.js", "start_line": 5, "end_line": 20},
    ]
    dups = find_duplicate_chunk_coords(ids, metadatas)
    assert len(dups) == 1
    assert dups[0]["coord"] == "a.js:1-10"
    assert dups[0]["count"] == 2
    assert dups[0]["chunk_ids"] == ["a.js::1-10", "a.js::1-10#2"]


def test_find_hybrid_misses_where_dense_hits():
    c1 = _case("q1", ["a.js:10-20"])
    c2 = _case("q2", ["b.js:10-20"])
    u1 = _case("u1", [])

    dense_results = [
        _result(c1, ["a.js:12-18", "x.js:1-5"]),
        _result(c2, ["b.js:10-20", "x.js:1-5"]),
        _result(u1, ["x.js:1-5"]),
    ]
    hybrid_results = [
        _result(c1, ["x.js:1-5", "y.js:1-5"]),
        _result(c2, ["x.js:1-5", "b.js:15-25"]),
        _result(u1, ["x.js:1-5"]),
    ]

    misses = find_hybrid_misses_where_dense_hits(dense_results, hybrid_results, k=5)
    assert len(misses) == 1
    assert misses[0]["question"] == "q1"
    assert misses[0]["dense_top_k"] == ["a.js:12-18", "x.js:1-5"]
    assert misses[0]["hybrid_top_k"] == ["x.js:1-5", "y.js:1-5"]
