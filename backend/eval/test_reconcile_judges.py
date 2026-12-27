"""Unit tests for backend/eval/reconcile_judges.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval.reconcile_judges import (
    cohens_kappa,
    reconcile,
    validate_judge_submission,
)


def _make_sample_bundle() -> dict:
    unans = []
    for i in range(1, 11):
        ds = "song_dev" if i <= 4 else ("song_human" if i <= 7 else "zustand_test")
        unans.append(
            {
                "dataset": ds,
                "id": f"U{i:02d}",
                "subtype": "unanswerable",
                "top_cosine": 0.45 if i % 2 == 0 else 0.60,
                "gated_out_at_051": i % 2 == 0,
                "exact_abstention_flag": i == 1,
                "question": f"unans q{i}?",
                "model_response": f"resp u{i}",
                "absence_evidence": "0 hits",
            }
        )

    ans = []
    for i in range(1, 16):
        if i <= 5:
            ds, persona = "song_human", "end_user"
        elif i <= 10:
            ds, persona = "song_human", "developer"
        else:
            ds, persona = "zustand_test", "zustand_test"
        ans.append(
            {
                "dataset": ds,
                "persona": persona,
                "id": f"A{i:02d}",
                "gt_in_top5": True,
                "question": f"ans q{i}?",
                "ground_truth": "file.js:1-2",
                "evidence": "ev",
                "model_response": f"resp a{i}",
                "ground_truth_code": ">>> L1: x",
            }
        )

    return {
        "metadata": {
            "total_unanswerable": len(unans),
            "total_answerable_non_gated": len(ans),
            "gated_out_answerable": [
                {"dataset": "song_human", "persona": "end_user", "id": "A_G1", "ground_truth": "g1.js:1-2"},
                {"dataset": "song_human", "persona": "developer", "id": "A_G2", "ground_truth": "g2.js:1-2"},
            ],
        },
        "unanswerable_items": unans,
        "answerable_items": ans,
    }


def test_cohens_kappa_known_values():
    # Perfect agreement
    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)

    # Classic textbook example:
    # [[20, 5], [10, 15]] => po = 35/50 = 0.70
    # pA = [0.5, 0.5], pB = [0.6, 0.4] => pe = 0.30 + 0.20 = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    a = ["Y"] * 20 + ["Y"] * 5 + ["N"] * 10 + ["N"] * 15
    b = ["Y"] * 20 + ["N"] * 5 + ["Y"] * 10 + ["N"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.40)

    # Degenerate all-identical constant label => 1.0
    assert cohens_kappa(["X", "X", "X"], ["X", "X", "X"]) == pytest.approx(1.0)


def test_validate_judge_submission_rejects_missing_and_invalid_labels():
    bundle = _make_sample_bundle()
    valid_u = {it["id"]: {"label": "Exact_Abstention", "rationale": "ok"} for it in bundle["unanswerable_items"]}
    valid_a = {it["id"]: {"label": "Correct", "rationale": "ok"} for it in bundle["answerable_items"]}

    # Missing ID
    bad_u = dict(valid_u)
    bad_u.pop("U01")
    with pytest.raises(ValueError, match="Missing"):
        validate_judge_submission(
            {"unanswerable_items": [{"id": k, **v} for k, v in bad_u.items()], "answerable_items": [{"id": k, **v} for k, v in valid_a.items()]},
            bundle,
            "JudgeA",
        )

    # Invalid label
    bad_a = dict(valid_a)
    bad_a["A01"] = {"label": "Maybe", "rationale": "bad"}
    with pytest.raises(ValueError, match="Invalid label"):
        validate_judge_submission(
            {"unanswerable_items": [{"id": k, **v} for k, v in valid_u.items()], "answerable_items": [{"id": k, **v} for k, v in bad_a.items()]},
            bundle,
            "JudgeA",
        )


def test_validate_judge_submission_accepts_grades_wrapper_keys():
    bundle = _make_sample_bundle()
    raw = {
        "judge_model": "example-judge",
        "unanswerable_grades": [
            {"dataset": it["dataset"], "id": it["id"], "grade": "Exact_Abstention", "reason": "refusal"}
            for it in bundle["unanswerable_items"]
        ],
        "answerable_grades": [
            {"dataset": it["dataset"], "id": it["id"], "grade": "Correct", "reason": "accurate"}
            for it in bundle["answerable_items"]
        ],
    }
    parsed = validate_judge_submission(raw, bundle, "ExampleJudge")
    assert len(parsed["unanswerable"]) == len(bundle["unanswerable_items"])
    assert len(parsed["answerable"]) == len(bundle["answerable_items"])
    assert parsed["unanswerable"]["U01"]["label"] == "Exact_Abstention"
    assert parsed["answerable"]["A01"]["rationale"] == "accurate"


def test_reconcile_computes_metrics_audit_csv_and_final_tables(tmp_path: Path):
    bundle = _make_sample_bundle()

    judge_a = {
        "unanswerable_items": [
            {"id": it["id"], "label": "Exact_Abstention" if idx < 4 else ("Soft_Abstention" if idx < 7 else "Hallucinated"), "rationale": "a"}
            for idx, it in enumerate(bundle["unanswerable_items"])
        ],
        "answerable_items": [
            {"id": it["id"], "label": "Correct" if idx < 8 else ("Partial" if idx < 12 else "Wrong"), "rationale": "a"}
            for idx, it in enumerate(bundle["answerable_items"])
        ],
    }
    judge_b = {
        "unanswerable_items": [
            {
                "id": it["id"],
                "label": (
                    "Exact_Abstention"
                    if idx < 4
                    else ("Soft_Abstention" if idx < 6 else ("Hallucinated" if idx != 6 else "Hallucinated"))
                ),
                "rationale": "b",
            }
            for idx, it in enumerate(bundle["unanswerable_items"])
        ],
        "answerable_items": [
            {
                "id": it["id"],
                "label": "Correct" if idx < 7 else ("Partial" if idx < 12 else "Wrong"),
                "rationale": "b",
            }
            for idx, it in enumerate(bundle["answerable_items"])
        ],
    }
    # Disagreements: U07 (Soft vs Hallucinated), A08 (Correct vs Partial)

    # First run WITHOUT human adjudication
    res = reconcile(bundle, judge_a, judge_b, out_dir=tmp_path, date_str="20261226", seed=42)
    assert res["agreement"]["unanswerable_3way"]["raw_agreement_pct"] == pytest.approx(90.0)
    assert res["agreement"]["unanswerable_binary"]["raw_agreement_pct"] == pytest.approx(90.0)
    assert res["agreement"]["answerable_3way"]["raw_agreement_pct"] == pytest.approx(1400.0 / 15.0, abs=0.01)

    audit_rows = list(csv.DictReader(open(res["audit_csv"], encoding="utf-8")))
    audit_sample_rows = [r for r in audit_rows if r["in_audit_sample"] == "True"]
    disagreement_rows = [r for r in audit_rows if r["is_disagreement"] == "True"]
    assert len(audit_sample_rows) == 15
    assert sum(1 for r in audit_sample_rows if r["section"] == "unanswerable") == 5
    assert sum(1 for r in audit_sample_rows if r["section"] == "answerable") == 10
    assert {r["id"] for r in disagreement_rows} == {"U07", "A08"}

    # Re-run WITHOUT all disagreements resolved raises ValueError
    with pytest.raises(ValueError, match="Unresolved"):
        reconcile(bundle, judge_a, judge_b, human_adjudication={"U07": "Soft_Abstention"}, out_dir=tmp_path, date_str="20261226", seed=42)

    # Now run WITH human adjudication covering disagreements
    res_final = reconcile(
        bundle,
        judge_a,
        judge_b,
        human_adjudication={"U07": "Soft_Abstention", "A08": "Correct"},
        out_dir=tmp_path,
        date_str="20261226",
        seed=42,
    )
    p4 = res_final["final_tables"]["phase4"]
    # Gate=None: 4 Exact (U01-U04), 3 Soft (U05-U07), 3 Hallucinated (U08-U10)
    assert p4["gate_none"]["overall"]["Exact_Abstention"] == 4
    assert p4["gate_none"]["overall"]["Soft_Abstention"] == 3
    assert p4["gate_none"]["overall"]["Valid_Abstention"] == 7
    assert p4["gate_none"]["overall"]["Hallucinated"] == 3

    # Gate=0.51: even IDs (U02, U04, U06, U08, U10) are deterministically Exact_Abstention
    # So U06 becomes Exact (was Soft), U08 & U10 become Exact (were Hallucinated)
    # Totals: Exact = 7 (U01, U02, U03, U04, U06, U08, U10), Soft = 2 (U05, U07), Hallucinated = 1 (U09)
    assert p4["gate_051"]["overall"]["auto_rejected"] == 5
    assert p4["gate_051"]["overall"]["Exact_Abstention"] == 7
    assert p4["gate_051"]["overall"]["Soft_Abstention"] == 2
    assert p4["gate_051"]["overall"]["Valid_Abstention"] == 9
    assert p4["gate_051"]["overall"]["Hallucinated"] == 1

    p5 = res_final["final_tables"]["phase5"]
    # Non-gated: 15 (8 Correct, 4 Partial, 3 Wrong); All: 17 (incl. 2 Gated_Out)
    assert p5["non_gated"]["overall"]["count"] == 15
    assert p5["non_gated"]["overall"]["Correct"] == 8
    assert p5["non_gated"]["overall"]["Partial"] == 4
    assert p5["non_gated"]["overall"]["Wrong"] == 3
    assert p5["all_queries"]["overall"]["count"] == 17
    assert p5["all_queries"]["overall"]["Gated_Out"] == 2
    assert p5["all_queries"]["end_user"]["Gated_Out"] == 1
    assert p5["all_queries"]["developer"]["Gated_Out"] == 1
    assert p5["all_queries"]["zustand_test"]["Gated_Out"] == 0
    assert json.loads(Path(res_final["summary_json"]).read_text(encoding="utf-8"))["final_tables"]["phase4"]["gate_051"]["overall"]["Hallucinated"] == 1
