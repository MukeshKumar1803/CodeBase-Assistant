"""Unit tests for eval_runner.load_benchmark validation and pre-run checks."""

import json
import pytest

from eval import eval_runner
from eval.eval_runner import load_benchmark, run_evaluation


def _write_benchmark(tmp_path, queries):
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    return str(benchmark_path)


def _create_workspace(tmp_path, files: dict[str, str]):
    ws = tmp_path / "workspace"
    ws.mkdir()
    for rel_path, content in files.items():
        full = ws / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    return str(ws)


def test_load_benchmark_valid_file_and_line_ranges(tmp_path):
    ws = _create_workspace(
        tmp_path,
        {
            "src/a.ts": "line1\nline2\nline3\nline4\nline5\n",
            "src/b.ts": "only1\nonly2\n",
        },
    )
    bm = _write_benchmark(
        tmp_path,
        [
            {"question": "q1", "correct_chunk_ids": ["src/a.ts:1-5"]},
            {"question": "q2", "correct_chunk_ids": ["src/b.ts"]},
            {"question": "q3", "correct_chunk_ids": ["src/b.ts:2"]},
            {"question": "q4", "correct_chunk_ids": []},
        ],
    )

    cases = load_benchmark(bm, ws)
    assert len(cases) == 4
    assert cases[0].correct_chunk_ids == ["src/a.ts:1-5"]
    assert cases[3].correct_chunk_ids == []


def test_load_benchmark_rejects_malformed_and_inverted_ranges(tmp_path):
    ws = _create_workspace(tmp_path, {"src/a.ts": "1\n2\n3\n"})
    bm = _write_benchmark(
        tmp_path,
        [
            {"question": "inverted", "correct_chunk_ids": ["src/a.ts:3-1"]},
            {"question": "malformed", "correct_chunk_ids": ["src/a.ts:abc"]},
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        load_benchmark(bm, ws)

    msg = str(exc_info.value)
    assert "src/a.ts:3-1" in msg
    assert "src/a.ts:abc" in msg


def test_load_benchmark_rejects_missing_workspace_files(tmp_path):
    ws = _create_workspace(tmp_path, {"src/a.ts": "1\n2\n"})
    outside = tmp_path / "outside.ts"
    outside.write_text("1\n2\n", encoding="utf-8")
    bm = _write_benchmark(
        tmp_path,
        [
            {"question": "missing", "correct_chunk_ids": ["src/missing.ts:1-2"]},
            {"question": "missing_file_only", "correct_chunk_ids": ["src/nope.ts"]},
            {"question": "escape", "correct_chunk_ids": ["../outside.ts:1-2"]},
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        load_benchmark(bm, ws)

    msg = str(exc_info.value)
    assert "src/missing.ts:1-2" in msg
    assert "src/nope.ts" in msg
    assert "../outside.ts:1-2" in msg


def test_load_benchmark_rejects_end_line_past_eof(tmp_path):
    ws = _create_workspace(tmp_path, {"src/a.ts": "1\n2\n3\n4\n5\n"})
    bm = _write_benchmark(
        tmp_path,
        [
            {"question": "past_eof_range", "correct_chunk_ids": ["src/a.ts:2-6"]},
            {"question": "past_eof_single", "correct_chunk_ids": ["src/a.ts:6"]},
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        load_benchmark(bm, ws)

    msg = str(exc_info.value)
    assert "src/a.ts:2-6" in msg
    assert "src/a.ts:6" in msg


def test_load_benchmark_reports_all_bad_entries_at_once(tmp_path):
    ws = _create_workspace(tmp_path, {"src/a.ts": "1\n2\n3\n"})
    bm = _write_benchmark(
        tmp_path,
        [
            {"question": "q1", "correct_chunk_ids": ["src/a.ts:3-2"]},
            {"question": "q2", "correct_chunk_ids": ["src/missing.ts"]},
            {
                "question": "q3",
                "correct_chunk_ids": ["src/a.ts:1-4", "src/a.ts:bad", "src/a.ts:1-2"],
            },
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        load_benchmark(bm, ws)

    msg = str(exc_info.value)
    for bad in ("src/a.ts:3-2", "src/missing.ts", "src/a.ts:1-4", "src/a.ts:bad"):
        assert bad in msg
    assert "src/a.ts:1-2" not in msg


def test_run_evaluation_validates_before_reindex_or_query(tmp_path, monkeypatch):
    ws = _create_workspace(tmp_path, {"src/a.ts": "1\n2\n"})
    bm = _write_benchmark(
        tmp_path,
        [{"question": "q1", "correct_chunk_ids": ["src/a.ts:1-10"]}],
    )

    called = []
    monkeypatch.setattr(eval_runner, "check_existing_index", lambda *a, **kw: called.append("check"))
    monkeypatch.setattr(eval_runner, "reindex_workspace", lambda *a, **kw: called.append("reindex"))
    monkeypatch.setattr(eval_runner, "run_query", lambda *a, **kw: called.append("query"))

    with pytest.raises(ValueError, match="src/a.ts:1-10"):
        run_evaluation(ws, bm)

    assert called == []
