"""Unit tests for backend/eval/score_phase4_5.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval.score_phase4_5 import (
    check_citation_match,
    load_outputs_by_run_id,
    parse_citations,
    score_all,
)


def test_parse_citations_and_matching():
    text = (
        "Handled in `frontend/src/utils/api.js:55-112` and also mentioned at "
        "src/middleware/persist.ts:261 and `backend/src/index.js:17–26`."
    )
    parsed = parse_citations(text)
    assert {"file": "frontend/src/utils/api.js", "start_line": 55, "end_line": 112} in parsed
    assert {"file": "src/middleware/persist.ts", "start_line": 261, "end_line": 261} in parsed
    assert {"file": "backend/src/index.js", "start_line": 17, "end_line": 26} in parsed

    assert check_citation_match(parsed, ["frontend/src/utils/api.js:70-80"]) == (True, True)
    assert check_citation_match(parsed, ["frontend/src/utils/api.js:1-10"]) == (True, False)
    assert check_citation_match(parsed, ["frontend/src/App.jsx:1-20"]) == (False, False)


def test_score_all_reconstructs_phase4_and_phase5_csvs(tmp_path: Path):
    prompts_doc = {
        "abstention_strings": {
            "app_no_match_message": "Nothing relevant found in this codebase for that question.",
            "llm_exact_abstention_phrase": "I could not find enough information in your codebase to answer this.",
        },
        "phase5_gated_out_answerable": [
            {
                "run_id": "P5__song_human__SH-EU-A07",
                "dataset": "song_human",
                "persona": "end_user",
                "id": "SH-EU-A07",
                "question": "q gated?",
                "ground_truth": ["frontend/src/utils/api.js:55-112"],
                "top_cosine": 0.42,
                "model_response": "Nothing relevant found in this codebase for that question.",
            }
        ],
        "prompts": [
            {
                "run_id": "P4__song_dev__U1",
                "phase": "phase4_unanswerable",
                "dataset": "song_dev",
                "persona_or_subtype": "unanswerable",
                "id": "U1",
                "question": "q u1?",
                "answerable": False,
                "ground_truth": [],
                "top_cosine": 0.35,
                "gt_in_top5": None,
                "gated_out_at_051": True,
            },
            {
                "run_id": "P4__song_dev__U2",
                "phase": "phase4_unanswerable",
                "dataset": "song_dev",
                "persona_or_subtype": "unanswerable",
                "id": "U2",
                "question": "q u2?",
                "answerable": False,
                "ground_truth": [],
                "top_cosine": 0.58,
                "gt_in_top5": None,
                "gated_out_at_051": False,
            },
            {
                "run_id": "P5__song_human__SH-DEV-A01",
                "phase": "phase5_answerable",
                "dataset": "song_human",
                "persona_or_subtype": "developer",
                "id": "SH-DEV-A01",
                "question": "what does isRefreshes does?",
                "answerable": True,
                "ground_truth": ["frontend/src/utils/api.js:16-111"],
                "top_cosine": 0.65,
                "gt_in_top5": True,
            },
            {
                "run_id": "LSP__zustand_test__Z-U07",
                "phase": "phase3_lsp_microcheck",
                "dataset": "zustand_test",
                "persona_or_subtype": "unanswerable",
                "id": "Z-U07",
                "question": "debounce setState?",
                "answerable": False,
                "ground_truth": [],
                "top_cosine": 0.36,
                "gt_in_top5": None,
                "lsp_meta": {"bypassed_gate": True},
            },
        ],
    }

    outputs = load_outputs_by_run_id(
        {
            "outputs": [
                {"run_id": "P4__song_dev__U1", "response": "I could not find enough information in your codebase to answer this."},
                {"run_id": "P4__song_dev__U2", "message": {"content": "Yes, here is a made-up feature."}},
                {"run_id": "P5__song_human__SH-DEV-A01", "response": "See `frontend/src/utils/api.js:16-25`.", "tokens_per_sec": 42.5},
                {"run_id": "LSP__zustand_test__Z-U07", "response": "I could not find enough information in your codebase to answer this."},
            ]
        }
    )

    res = score_all(prompts_doc, outputs, out_dir=str(tmp_path), date_str="20261226")
    p4_rows = list(csv.DictReader(open(res["phase4_csv"], encoding="utf-8")))
    assert len(p4_rows) == 4  # 2 unanswerable x 2 gate configs
    assert res["phase4_summary"]["gate_051_auto_rejected"] == 1

    p5_rows = list(csv.DictReader(open(res["phase5_csv"], encoding="utf-8")))
    assert len(p5_rows) == 2  # 1 generated + 1 falsely gated
    assert res["phase5_summary"]["citation_breakdown"]["developer"]["line_overlap_citation_match"] == 1
    assert res["phase5_summary"]["citation_breakdown"]["end_user"]["line_overlap_citation_match"] == 0
    assert json.loads(Path(res["lsp_json"]).read_text(encoding="utf-8"))["items"][0]["exact_abstention_flag"] is True


def test_load_outputs_accepts_results_and_model_response():
    from eval.score_phase4_5 import extract_response_text

    by_id = load_outputs_by_run_id(
        {
            "results": [
                {"run_id": "P4__x__1", "model_response": "Abstained cleanly."},
            ]
        }
    )
    assert "P4__x__1" in by_id
    assert extract_response_text(by_id["P4__x__1"]) == "Abstained cleanly."
