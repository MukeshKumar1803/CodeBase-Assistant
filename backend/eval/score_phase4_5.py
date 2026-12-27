"""Post-Colab scoring & CSV grading-sheet generator for Phases 4-5.

Combines:
  - phase4_5_prompts.json (the exact 90 exported prompts + metadata)
  - phase4_5_outputs.json (Colab T4 qwen2.5-coder:3b generations)
  - local_cpu_latency_slice_20261226.json (optional Ryzen 7 5800HS CPU slice)

Outputs (under backend/eval/results/):
  - phase4_summary_<date>.json
  - unanswerable_grading_<date>.csv (all 43 queries x Gate None & Gate 0.51)
  - phase5_summary_<date>.json
  - answerable_grading_<date>.csv (all 49 answerable incl. 5 falsely gated)
  - lsp_microcheck_summary_<date>.json (3 targeted LSP queries)

Usage (from backend/):
    python -m eval.score_phase4_5 \
        --prompts eval/results/phase4_5_prompts.json \
        --outputs eval/results/phase4_5_outputs.json \
        --cpu-slice eval/results/local_cpu_latency_slice_20261226.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Matches cited `path/to/file.ext:12-25` or `path/to/file.ext:12`
_CITATION_RE = re.compile(
    r"(?:`|\b|\()([A-Za-z0-9_.\-/\\]+\.(?:jsx|tsx|js|ts)):(\d+)(?:[\-\u2013\u2014](\d+))?(?:`|\b|\))"
)


def parse_citations(text: str) -> list[dict[str, Any]]:
    """Extract normalized file:line[-end] citations from a model response."""
    seen: set[tuple[str, int, int]] = set()
    citations: list[dict[str, Any]] = []
    for match in _CITATION_RE.finditer(text or ""):
        fp = match.group(1).replace("\\", "/").lstrip("./")
        start = int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        if start > end:
            start, end = end, start
        key = (fp, start, end)
        if key not in seen:
            seen.add(key)
            citations.append({"file": fp, "start_line": start, "end_line": end})
    return citations


def check_citation_match(
    parsed: list[dict[str, Any]],
    ground_truth_ids: list[str],
) -> tuple[bool, bool]:
    """Return ``(file_citation_match, line_overlap_citation_match)``."""
    file_match = False
    overlap_match = False
    for gt_id in ground_truth_ids:
        gt_norm = gt_id.replace("\\", "/")
        gt_file, rng = gt_norm.rsplit(":", 1)
        gt_s, gt_e = map(int, rng.split("-")) if "-" in rng else (int(rng), int(rng))
        for cit in parsed:
            if cit["file"] == gt_file:
                file_match = True
                if cit["start_line"] <= gt_e and gt_s <= cit["end_line"]:
                    overlap_match = True
    return file_match, overlap_match


def load_outputs_by_run_id(raw_outputs: Any) -> dict[str, dict[str, Any]]:
    """Accept dict keyed by run_id, list of dicts, {'outputs': [...]}, or {'results': [...]}."""
    if isinstance(raw_outputs, dict) and isinstance(raw_outputs.get("outputs"), list):
        items = raw_outputs["outputs"]
    elif isinstance(raw_outputs, dict) and isinstance(raw_outputs.get("results"), list):
        items = raw_outputs["results"]
    elif isinstance(raw_outputs, list):
        items = raw_outputs
    elif isinstance(raw_outputs, dict):
        out: dict[str, dict[str, Any]] = {}
        for k, v in raw_outputs.items():
            if isinstance(v, dict):
                out[k] = v
            else:
                out[k] = {"response": str(v)}
        return out
    else:
        raise ValueError("Unsupported outputs JSON shape.")

    by_id: dict[str, dict[str, Any]] = {}
    for row in items:
        rid = row.get("run_id")
        if not rid:
            raise ValueError(f"Output row missing run_id: {row!r}")
        by_id[rid] = row
    return by_id


def extract_response_text(row: dict[str, Any]) -> str:
    """Extract generated text across standard Ollama / Colab wrapper formats."""
    if isinstance(row.get("model_response"), str):
        return row["model_response"]
    if isinstance(row.get("output_text"), str):
        return row["output_text"]
    if isinstance(row.get("response"), str):
        return row["response"]
    msg = row.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    ollama_resp = row.get("ollama_response")
    if isinstance(ollama_resp, dict):
        m = ollama_resp.get("message")
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            return m["content"]
        if isinstance(ollama_resp.get("response"), str):
            return ollama_resp["response"]
    return ""


def _extract_tok_per_sec(row: dict[str, Any]) -> float | None:
    if isinstance(row.get("tokens_per_sec"), (int, float)):
        return float(row["tokens_per_sec"])
    ollama_resp = row.get("ollama_response") if isinstance(row.get("ollama_response"), dict) else row
    eval_count = ollama_resp.get("eval_count")
    eval_dur_ns = ollama_resp.get("eval_duration")
    if isinstance(eval_count, (int, float)) and isinstance(eval_dur_ns, (int, float)) and eval_dur_ns > 0:
        return float(eval_count) / (float(eval_dur_ns) / 1e9)
    return None


def _latency_summary(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def score_all(
    prompts_doc: dict[str, Any],
    outputs_by_id: dict[str, dict[str, Any]],
    cpu_slice_doc: dict[str, Any] | None = None,
    out_dir: str = ".",
    date_str: str = "20261226",
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    app_no_match = prompts_doc["abstention_strings"]["app_no_match_message"]
    llm_abstain = prompts_doc["abstention_strings"]["llm_exact_abstention_phrase"]
    prompts = prompts_doc["prompts"]

    missing = [p["run_id"] for p in prompts if p["run_id"] not in outputs_by_id]
    if missing:
        raise ValueError(f"Missing outputs for {len(missing)} run_id(s): {missing[:10]}")

    # ── Phase 4: Unanswerable CSV (43 x Gate None & Gate 0.51 = 86 rows) ──
    p4_prompts = [p for p in prompts if p["phase"] == "phase4_unanswerable"]
    p4_rows: list[dict[str, Any]] = []
    exact_llm_abstain_none = 0
    exact_llm_abstain_051 = 0
    gated_count_051 = 0

    for p in p4_prompts:
        out_row = outputs_by_id[p["run_id"]]
        text = extract_response_text(out_row)
        is_llm_abs = llm_abstain.lower() in text.lower()
        if is_llm_abs:
            exact_llm_abstain_none += 1

        p4_rows.append(
            {
                "dataset": p["dataset"],
                "subtype": p["persona_or_subtype"],
                "id": p["id"],
                "gate_config": "none",
                "top_cosine": p["top_cosine"],
                "gated_out": False,
                "question": p["question"],
                "model_response": text,
                "exact_abstention_flag": is_llm_abs,
                "manual_grade": "",
            }
        )

        gated = bool(p.get("gated_out_at_051"))
        if gated:
            gated_count_051 += 1
            text_051 = app_no_match
            abs_051 = True
        else:
            text_051 = text
            abs_051 = is_llm_abs
        if abs_051:
            exact_llm_abstain_051 += 1

        p4_rows.append(
            {
                "dataset": p["dataset"],
                "subtype": p["persona_or_subtype"],
                "id": p["id"],
                "gate_config": "0.51",
                "top_cosine": p["top_cosine"],
                "gated_out": gated,
                "question": p["question"],
                "model_response": text_051,
                "exact_abstention_flag": abs_051,
                "manual_grade": "",
            }
        )

    p4_csv = os.path.join(out_dir, f"unanswerable_grading_{date_str}.csv")
    with open(p4_csv, "w", newline="", encoding="utf-8") as f:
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
        w.writerows(p4_rows)

    p4_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_unanswerable": len(p4_prompts),
        "gate_051_auto_rejected": gated_count_051,
        "gate_051_auto_rejected_pct": round(100.0 * gated_count_051 / len(p4_prompts), 2) if p4_prompts else 0.0,
        "gate_none_exact_llm_abstention": exact_llm_abstain_none,
        "gate_051_combined_exact_abstention": exact_llm_abstain_051,
        "local_cpu_latency_slice": cpu_slice_doc.get("summary") if cpu_slice_doc else None,
        "grading_csv": p4_csv,
    }
    p4_json = os.path.join(out_dir, f"phase4_summary_{date_str}.json")
    with open(p4_json, "w", encoding="utf-8") as f:
        json.dump(p4_summary, f, indent=2)

    # ── Phase 5: Answerable CSV (44 non-gated + 5 falsely gated = 49 rows) ─
    p5_prompts = [p for p in prompts if p["phase"] == "phase5_answerable"]
    p5_gated = prompts_doc.get("phase5_gated_out_answerable", [])
    p5_rows: list[dict[str, Any]] = []
    colab_tps: list[float] = []

    for p in p5_prompts:
        out_row = outputs_by_id[p["run_id"]]
        text = extract_response_text(out_row)
        tps = _extract_tok_per_sec(out_row)
        if tps is not None:
            colab_tps.append(tps)
        parsed = parse_citations(text)
        f_match, ov_match = check_citation_match(parsed, p["ground_truth"])
        p5_rows.append(
            {
                "dataset": p["dataset"],
                "persona": p["persona_or_subtype"],
                "id": p["id"],
                "gated_out": False,
                "gt_in_top5": p["gt_in_top5"],
                "question": p["question"],
                "ground_truth": "; ".join(p["ground_truth"]),
                "cited_locations": "; ".join(f"{c['file']}:{c['start_line']}-{c['end_line']}" for c in parsed),
                "file_citation_match": f_match,
                "line_overlap_citation_match": ov_match,
                "model_response": text,
                "manual_grade": "",
            }
        )

    for g in p5_gated:
        p5_rows.append(
            {
                "dataset": g["dataset"],
                "persona": g["persona"],
                "id": g["id"],
                "gated_out": True,
                "gt_in_top5": False,
                "question": g["question"],
                "ground_truth": "; ".join(g["ground_truth"]),
                "cited_locations": "",
                "file_citation_match": False,
                "line_overlap_citation_match": False,
                "model_response": g["model_response"],
                "manual_grade": "",
            }
        )

    def _agg_citations(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        fc = sum(1 for r in subset if r["file_citation_match"])
        ov = sum(1 for r in subset if r["line_overlap_citation_match"])
        return {
            "count": n,
            "file_citation_match": fc,
            "file_citation_accuracy_pct": round(100.0 * fc / n, 2) if n else 0.0,
            "line_overlap_citation_match": ov,
            "line_overlap_citation_accuracy_pct": round(100.0 * ov / n, 2) if n else 0.0,
        }

    p5_breakdown = {
        "overall": _agg_citations(p5_rows),
        "end_user": _agg_citations([r for r in p5_rows if r["persona"] == "end_user"]),
        "developer": _agg_citations([r for r in p5_rows if r["persona"] == "developer"]),
        "zustand_test": _agg_citations([r for r in p5_rows if r["dataset"] == "zustand_test"]),
        "song_human_overall": _agg_citations([r for r in p5_rows if r["dataset"] == "song_human"]),
    }

    p5_csv = os.path.join(out_dir, f"answerable_grading_{date_str}.csv")
    with open(p5_csv, "w", newline="", encoding="utf-8") as f:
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
        w.writerows(p5_rows)

    p5_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_answerable": len(p5_rows),
        "non_gated_generated": len(p5_prompts),
        "falsely_gated_out": len(p5_gated),
        "citation_breakdown": p5_breakdown,
        "colab_tokens_per_sec": _latency_summary(colab_tps),
        "grading_csv": p5_csv,
    }
    p5_json = os.path.join(out_dir, f"phase5_summary_{date_str}.json")
    with open(p5_json, "w", encoding="utf-8") as f:
        json.dump(p5_summary, f, indent=2)

    # ── Targeted 3-query LSP micro-check ──────────────────────────────────
    lsp_prompts = [p for p in prompts if p["phase"] == "phase3_lsp_microcheck"]
    lsp_rows = []
    for p in lsp_prompts:
        text = extract_response_text(outputs_by_id[p["run_id"]])
        parsed = parse_citations(text)
        f_match, ov_match = check_citation_match(parsed, p["ground_truth"]) if p["answerable"] else (None, None)
        lsp_rows.append(
            {
                "run_id": p["run_id"],
                "dataset": p["dataset"],
                "id": p["id"],
                "answerable": p["answerable"],
                "question": p["question"],
                "top_cosine": p["top_cosine"],
                "lsp_meta": p.get("lsp_meta"),
                "gt_in_top5": p["gt_in_top5"],
                "file_citation_match": f_match,
                "line_overlap_citation_match": ov_match,
                "exact_abstention_flag": llm_abstain.lower() in text.lower(),
                "response_excerpt": text[:500],
                "model_response": text,
            }
        )
    lsp_json = os.path.join(out_dir, f"lsp_microcheck_summary_{date_str}.json")
    with open(lsp_json, "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now(timezone.utc).isoformat(), "items": lsp_rows}, f, indent=2)

    return {
        "phase4_json": p4_json,
        "phase4_csv": p4_csv,
        "phase5_json": p5_json,
        "phase5_csv": p5_csv,
        "lsp_json": lsp_json,
        "phase4_summary": p4_summary,
        "phase5_summary": p5_summary,
        "lsp_items": lsp_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Colab Phase 4-5 outputs and emit grading CSVs.")
    parser.add_argument("--prompts", default="eval/results/phase4_5_prompts.json")
    parser.add_argument("--outputs", default="eval/results/phase4_5_outputs.json")
    parser.add_argument("--cpu-slice", default="eval/results/local_cpu_latency_slice_20261226.json")
    parser.add_argument("--out-dir", default="eval/results")
    parser.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    args = parser.parse_args()

    prompts_doc = json.load(open(args.prompts, encoding="utf-8"))
    outputs_by_id = load_outputs_by_run_id(json.load(open(args.outputs, encoding="utf-8")))
    cpu_slice = json.load(open(args.cpu_slice, encoding="utf-8")) if os.path.exists(args.cpu_slice) else None

    res = score_all(prompts_doc, outputs_by_id, cpu_slice_doc=cpu_slice, out_dir=args.out_dir, date_str=args.date)
    print(f"Phase 4 JSON: {res['phase4_json']}")
    print(f"Phase 4 CSV : {res['phase4_csv']}")
    print(f"Phase 5 JSON: {res['phase5_json']}")
    print(f"Phase 5 CSV : {res['phase5_csv']}")
    print(f"LSP JSON    : {res['lsp_json']}")


if __name__ == "__main__":
    main()
