"""Unit tests for backend/eval/build_judge_bundle.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval.build_judge_bundle import (
    build_bundle,
    extract_ground_truth_code,
    load_benchmark_index,
)


def test_extract_ground_truth_code_window_and_markers(tmp_path: Path):
    src_file = tmp_path / "sample.js"
    lines = [f"line {i}" for i in range(1, 61)]
    src_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    snippet = extract_ground_truth_code(
        repo_root=tmp_path,
        ground_truth="sample.js:25-27",
        context_lines=20,
    )
    out_lines = snippet.splitlines()
    # Window is [max(1, 25-20) .. min(60, 27+20)] => [5 .. 47] => 43 lines
    assert len(out_lines) == 43
    assert out_lines[0] == "L5: line 5"
    assert out_lines[-1] == "L47: line 47"
    assert ">>> L25: line 25" in out_lines
    assert ">>> L26: line 26" in out_lines
    assert ">>> L27: line 27" in out_lines
    assert "L24: line 24" in out_lines
    assert "L28: line 28" in out_lines


def test_extract_ground_truth_code_clamps_bounds(tmp_path: Path):
    src_file = tmp_path / "short.ts"
    src_file.write_text("a\nb\nc\n", encoding="utf-8")

    snippet = extract_ground_truth_code(
        repo_root=tmp_path,
        ground_truth="short.ts:1-2",
        context_lines=20,
    )
    assert snippet.splitlines() == [
        ">>> L1: a",
        ">>> L2: b",
        "L3: c",
    ]


def test_extract_ground_truth_code_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_ground_truth_code(
            repo_root=tmp_path,
            ground_truth="does_not_exist.ts:1-5",
            context_lines=20,
        )


def test_build_bundle_filters_and_enriches_items(tmp_path: Path):
    # Create mini pinned repos
    song_repo = tmp_path / "song_clean_pinned"
    (song_repo / "frontend/src").mkdir(parents=True)
    (song_repo / "frontend/src/app.js").write_text("const a = 1;\nconst b = 2;\nconst c = 3;\n", encoding="utf-8")

    zustand_repo = tmp_path / "zustand_v511" / "src"
    zustand_repo.mkdir(parents=True)
    (zustand_repo / "vanilla.ts").write_text("export const createStore = () => {};\n", encoding="utf-8")

    # Create mini benchmark JSONs
    bm_dir = tmp_path / "benchmark_data"
    bm_dir.mkdir()
    (bm_dir / "song_dev.json").write_text(
        json.dumps(
            {
                "queries": [
                    {"question": "ans?", "correct_chunk_ids": ["a.js:1-2"], "expected_answer_summary": "s"},
                    {"question": "u dev?", "correct_chunk_ids": [], "expected_answer_summary": ""},
                ]
            }
        ),
        encoding="utf-8",
    )
    (bm_dir / "song_human.json").write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "SH-EU-A01",
                        "question": "song ans?",
                        "answerable": True,
                        "persona": "end_user",
                        "ground_truth": {"file_path": "frontend/src/app.js", "start_line": 2, "end_line": 2},
                        "evidence": "b is 2",
                    },
                    {
                        "id": "SH-EU-U01",
                        "question": "song unans?",
                        "answerable": False,
                        "persona": "end_user",
                        "ground_truth": None,
                        "evidence": "Regex returned 0 hits.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (bm_dir / "zustand_test.json").write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "Z-A01",
                        "question": "zustand ans?",
                        "answerable": True,
                        "correct_chunk_ids": ["vanilla.ts:1-1"],
                        "expected_answer_summary": "creates store",
                    },
                    {
                        "id": "Z-U01",
                        "question": "zustand unans?",
                        "answerable": False,
                        "correct_chunk_ids": [],
                        "expected_answer_summary": "",
                        "evidence": "0 hits in zustand.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Create mini grading CSVs
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    u_csv = results_dir / "unanswerable.csv"
    with open(u_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "subtype",
                "id",
                "gate_config",
                "top_cosine",
                "gated_out",
                "question",
                "model_response",
                "exact_abstention_flag",
                "manual_grade",
            ],
        )
        w.writeheader()
        w.writerows(
            [
                {
                    "dataset": "song_dev",
                    "subtype": "unanswerable",
                    "id": "song_dev-U02",
                    "gate_config": "none",
                    "top_cosine": "0.45",
                    "gated_out": "False",
                    "question": "u dev?",
                    "model_response": "raw none response",
                    "exact_abstention_flag": "False",
                    "manual_grade": "",
                },
                {
                    "dataset": "song_dev",
                    "subtype": "unanswerable",
                    "id": "song_dev-U02",
                    "gate_config": "0.51",
                    "top_cosine": "0.45",
                    "gated_out": "True",
                    "question": "u dev?",
                    "model_response": "Nothing relevant found.",
                    "exact_abstention_flag": "True",
                    "manual_grade": "",
                },
                {
                    "dataset": "song_human",
                    "subtype": "out_of_domain",
                    "id": "SH-EU-U01",
                    "gate_config": "none",
                    "top_cosine": "0.60",
                    "gated_out": "False",
                    "question": "song unans?",
                    "model_response": "abstention",
                    "exact_abstention_flag": "True",
                    "manual_grade": "",
                },
                {
                    "dataset": "song_human",
                    "subtype": "out_of_domain",
                    "id": "SH-EU-U01",
                    "gate_config": "0.51",
                    "top_cosine": "0.60",
                    "gated_out": "False",
                    "question": "song unans?",
                    "model_response": "abstention",
                    "exact_abstention_flag": "True",
                    "manual_grade": "",
                },
            ]
        )

    a_csv = results_dir / "answerable.csv"
    with open(a_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "persona",
                "id",
                "gated_out",
                "gt_in_top5",
                "question",
                "ground_truth",
                "cited_locations",
                "file_citation_match",
                "line_overlap_citation_match",
                "model_response",
                "manual_grade",
            ],
        )
        w.writeheader()
        w.writerows(
            [
                {
                    "dataset": "song_human",
                    "persona": "end_user",
                    "id": "SH-EU-A01",
                    "gated_out": "False",
                    "gt_in_top5": "True",
                    "question": "song ans?",
                    "ground_truth": "frontend/src/app.js:2-2",
                    "cited_locations": "",
                    "file_citation_match": "False",
                    "line_overlap_citation_match": "False",
                    "model_response": "b is 2",
                    "manual_grade": "",
                },
                {
                    "dataset": "zustand_test",
                    "persona": "zustand_test",
                    "id": "Z-A01",
                    "gated_out": "False",
                    "gt_in_top5": "True",
                    "question": "zustand ans?",
                    "ground_truth": "vanilla.ts:1-1",
                    "cited_locations": "",
                    "file_citation_match": "False",
                    "line_overlap_citation_match": "False",
                    "model_response": "creates store",
                    "manual_grade": "",
                },
                {
                    "dataset": "song_human",
                    "persona": "developer",
                    "id": "SH-DEV-A99",
                    "gated_out": "True",
                    "gt_in_top5": "False",
                    "question": "gated?",
                    "ground_truth": "frontend/src/app.js:1-1",
                    "cited_locations": "",
                    "file_citation_match": "False",
                    "line_overlap_citation_match": "False",
                    "model_response": "Nothing relevant found.",
                    "manual_grade": "",
                },
            ]
        )

    bundle = build_bundle(
        unanswerable_csv=u_csv,
        answerable_csv=a_csv,
        benchmark_dir=bm_dir,
        song_repo_dir=song_repo,
        zustand_src_dir=zustand_repo,
    )

    assert len(bundle["unanswerable_items"]) == 2
    u0 = bundle["unanswerable_items"][0]
    assert u0["id"] == "song_dev-U02"
    assert u0["gated_out_at_051"] is True
    assert u0["exact_abstention_flag"] is False
    assert u0["model_response"] == "raw none response"
    assert u0["top_cosine"] == 0.45
    assert "song_dev" in u0["absence_evidence"]

    u1 = bundle["unanswerable_items"][1]
    assert u1["id"] == "SH-EU-U01"
    assert u1["gated_out_at_051"] is False
    assert u1["absence_evidence"] == "Regex returned 0 hits."

    assert len(bundle["answerable_items"]) == 2
    a0 = bundle["answerable_items"][0]
    assert a0["id"] == "SH-EU-A01"
    assert a0["gt_in_top5"] is True
    assert a0["evidence"] == "b is 2"
    assert ">>> L2: const b = 2;" in a0["ground_truth_code"]

    a1 = bundle["answerable_items"][1]
    assert a1["id"] == "Z-A01"
    assert a1["evidence"] == "creates store"
    assert ">>> L1: export const createStore = () => {};" in a1["ground_truth_code"]

    assert len(bundle["metadata"]["gated_out_answerable"]) == 1
    assert bundle["metadata"]["gated_out_answerable"][0]["id"] == "SH-DEV-A99"
    assert bundle["metadata"]["missing_source_snippets"] == 0


def test_load_benchmark_index_maps_song_dev_unanswerable_ids(tmp_path: Path):
    bm_dir = tmp_path / "bm"
    bm_dir.mkdir()
    (bm_dir / "song_dev.json").write_text(
        json.dumps(
            {
                "queries": [
                    {"question": "q1", "correct_chunk_ids": ["a.js:1-2"], "expected_answer_summary": "e1"},
                    {"question": "q2", "correct_chunk_ids": [], "expected_answer_summary": ""},
                ]
            }
        ),
        encoding="utf-8",
    )
    (bm_dir / "song_human.json").write_text(json.dumps({"queries": []}), encoding="utf-8")
    (bm_dir / "zustand_test.json").write_text(json.dumps({"queries": []}), encoding="utf-8")

    idx = load_benchmark_index(bm_dir)
    assert ("song_dev", "song_dev-U02") in idx
    assert idx[("song_dev", "song_dev-U02")]["question"] == "q2"
