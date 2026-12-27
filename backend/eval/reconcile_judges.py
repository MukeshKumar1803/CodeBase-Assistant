"""Reconcile dual LLM-as-a-Judge grades for Phases 4-5 and emit audit & paper tables.

Validates Judge A and Judge B JSON outputs against `judge_input_<date>.json`,
computes raw agreement (%) and Cohen's kappa (3-way and binary collapsed), writes
a compact `disagreements_and_audit_<date>.csv` with a fixed-seed stratified
15-row human calibration sample, and (once `--human-adjudication` is supplied)
reconstructs final paper-ready summary tables for Phases 4 and 5.

Usage (from backend/):
    python -m eval.reconcile_judges \
        --bundle eval/results/judge_input_20261226.json \
        --judge-a eval/results/judge_sonnet.json \
        --judge-b eval/results/judge_gemini.json \
        [--human-adjudication eval/results/disagreements_and_audit_20261226.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

UNANSWERABLE_LABELS = ("Exact_Abstention", "Soft_Abstention", "Hallucinated")
ANSWERABLE_LABELS = ("Correct", "Partial", "Wrong")
VALID_UNANSWERABLE = frozenset(UNANSWERABLE_LABELS)
VALID_ANSWERABLE = frozenset(ANSWERABLE_LABELS)


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's kappa between two equal-length categorical label lists."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Label list length mismatch: {len(labels_a)} vs {len(labels_b)}")
    n = len(labels_a)
    if n == 0:
        return 0.0

    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a.keys()) | set(counts_b.keys())
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _agreement_metrics(labels_a: list[str], labels_b: list[str]) -> dict[str, Any]:
    n = len(labels_a)
    if n == 0:
        return {"count": 0, "exact_matches": 0, "raw_agreement_pct": 0.0, "cohens_kappa": 0.0}
    matches = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    return {
        "count": n,
        "exact_matches": matches,
        "raw_agreement_pct": round(100.0 * matches / n, 2),
        "cohens_kappa": round(cohens_kappa(labels_a, labels_b), 4),
    }


def _collapse_abstention(label: str) -> str:
    return "Valid_Abstention" if label in ("Exact_Abstention", "Soft_Abstention") else "Hallucinated"


def _parse_section(raw_section: Any) -> dict[str, dict[str, str]]:
    """Accept list of {id, label, rationale?} dicts or {id: label|{label, rationale}} dict."""
    out: dict[str, dict[str, str]] = {}
    if isinstance(raw_section, list):
        for row in raw_section:
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"Judge row missing 'id': {row!r}")
            item_id = str(row["id"])
            if item_id in out:
                raise ValueError(f"Duplicate judge entry for id={item_id!r}")
            label = row.get("label") or row.get("grade") or row.get("verdict")
            out[item_id] = {
                "label": str(label).strip() if label is not None else "",
                "rationale": str(row.get("rationale") or row.get("reason") or "").strip(),
            }
        return out
    if isinstance(raw_section, dict):
        for item_id, val in raw_section.items():
            if isinstance(val, dict):
                label = val.get("label") or val.get("grade") or val.get("verdict")
                rationale = str(val.get("rationale") or val.get("reason") or "").strip()
            else:
                label = val
                rationale = ""
            out[str(item_id)] = {
                "label": str(label).strip() if label is not None else "",
                "rationale": rationale,
            }
        return out
    raise ValueError(f"Unsupported judge section type: {type(raw_section).__name__}")


def validate_judge_submission(
    raw_judge: dict[str, Any],
    bundle: dict[str, Any],
    judge_name: str,
) -> dict[str, dict[str, dict[str, str]]]:
    """Validate ID coverage and label vocabulary for one judge submission."""
    raw_u = next(
        (raw_judge[k] for k in ("unanswerable_items", "unanswerable_grades", "unanswerable") if raw_judge.get(k) is not None),
        None,
    )
    raw_a = next(
        (raw_judge[k] for k in ("answerable_items", "answerable_grades", "answerable") if raw_judge.get(k) is not None),
        None,
    )

    if raw_u is None or raw_a is None:
        raise ValueError(
            f"{judge_name}: expected both unanswerable ('unanswerable_items'/'unanswerable_grades'/'unanswerable') "
            "and answerable ('answerable_items'/'answerable_grades'/'answerable') keys."
        )

    parsed_u = _parse_section(raw_u)
    parsed_a = _parse_section(raw_a)

    expected_u = {it["id"] for it in bundle["unanswerable_items"]}
    expected_a = {it["id"] for it in bundle["answerable_items"]}

    for section_name, expected, parsed, valid_labels in (
        ("unanswerable", expected_u, parsed_u, VALID_UNANSWERABLE),
        ("answerable", expected_a, parsed_a, VALID_ANSWERABLE),
    ):
        missing = sorted(expected - set(parsed.keys()))
        extra = sorted(set(parsed.keys()) - expected)
        if missing:
            raise ValueError(f"{judge_name} [{section_name}]: Missing {len(missing)} ID(s): {missing[:10]}")
        if extra:
            raise ValueError(f"{judge_name} [{section_name}]: Unexpected extra ID(s): {extra[:10]}")
        for item_id, entry in parsed.items():
            if entry["label"] not in valid_labels:
                raise ValueError(
                    f"{judge_name} [{section_name}] id={item_id}: Invalid label {entry['label']!r}; "
                    f"expected one of {sorted(valid_labels)}"
                )

    return {"unanswerable": parsed_u, "answerable": parsed_a}


def _select_audit_sample(
    bundle: dict[str, Any],
    seed: int = 42,
    n_unanswerable: int = 5,
    n_answerable: int = 10,
) -> tuple[set[str], set[str]]:
    """Select a fixed-seed stratified human calibration sample (default 5 U + 10 A)."""
    rng = random.Random(seed)

    # Unanswerable: stratify across datasets (song_dev, song_human, zustand_test)
    u_by_ds: dict[str, list[str]] = {}
    for it in sorted(bundle["unanswerable_items"], key=lambda x: (x["dataset"], x["id"])):
        u_by_ds.setdefault(it["dataset"], []).append(it["id"])
    u_sample = _stratified_sample(u_by_ds, n_unanswerable, rng)

    # Answerable: stratify across end_user, developer, zustand_test
    a_by_group: dict[str, list[str]] = {}
    for it in sorted(bundle["answerable_items"], key=lambda x: (x["dataset"], x["persona"], x["id"])):
        grp = "zustand_test" if it["dataset"] == "zustand_test" else it["persona"]
        a_by_group.setdefault(grp, []).append(it["id"])
    a_sample = _stratified_sample(a_by_group, n_answerable, rng)

    return u_sample, a_sample


def _stratified_sample(groups: dict[str, list[str]], total_k: int, rng: random.Random) -> set[str]:
    """Proportional largest-remainder allocation across strata, sampled deterministically."""
    all_ids = [item_id for ids in groups.values() for item_id in ids]
    if total_k >= len(all_ids):
        return set(all_ids)

    n_total = len(all_ids)
    # Initial proportional floor allocation (with minimum 1 per non-empty group when possible)
    quotas: dict[str, float] = {g: total_k * len(ids) / n_total for g, ids in groups.items()}
    alloc: dict[str, int] = {g: int(quotas[g]) for g in groups}

    if total_k >= len(groups):
        for g in groups:
            if alloc[g] == 0 and groups[g]:
                alloc[g] = 1

    # Adjust to hit total_k exactly using largest remainder / smallest surplus
    while sum(alloc.values()) < total_k:
        candidates = [g for g in groups if alloc[g] < len(groups[g])]
        if not candidates:
            break
        best = max(candidates, key=lambda g: (quotas[g] - alloc[g], g))
        alloc[best] += 1

    while sum(alloc.values()) > total_k:
        candidates = [g for g in groups if alloc[g] > 0]
        best = max(candidates, key=lambda g: (alloc[g] - quotas[g], g))
        alloc[best] -= 1

    chosen: set[str] = set()
    for g in sorted(groups.keys()):
        chosen.update(rng.sample(groups[g], alloc[g]))
    return chosen


def load_human_adjudication(path: Path) -> dict[str, str]:
    """Load human labels from either a filled audit CSV or a JSON mapping/list."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        labels: dict[str, str] = {}
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lbl = (row.get("human_label") or row.get("label") or "").strip()
                if lbl:
                    labels[row["id"].strip()] = lbl
        return labels

    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    if isinstance(raw, list):
        for row in raw:
            lbl = (row.get("human_label") or row.get("label") or "").strip()
            if lbl:
                out[str(row["id"]).strip()] = lbl
        return out
    if isinstance(raw, dict):
        if any(k in raw for k in ("unanswerable", "answerable", "unanswerable_items", "answerable_items")):
            for key in ("unanswerable", "unanswerable_items", "answerable", "answerable_items"):
                if key in raw and raw[key] is not None:
                    for item_id, entry in _parse_section(raw[key]).items():
                        if entry["label"]:
                            out[item_id] = entry["label"]
            return out
        for k, v in raw.items():
            if isinstance(v, dict):
                lbl = (v.get("human_label") or v.get("label") or "").strip()
            else:
                lbl = str(v).strip()
            if lbl:
                out[str(k).strip()] = lbl
        return out
    raise ValueError(f"Unsupported human adjudication format in {path}")


def _p4_counts(rows: list[dict[str, Any]], label_key: str, gated_key: str | None = None) -> dict[str, Any]:
    n = len(rows)
    exact = sum(1 for r in rows if r[label_key] == "Exact_Abstention")
    soft = sum(1 for r in rows if r[label_key] == "Soft_Abstention")
    hall = sum(1 for r in rows if r[label_key] == "Hallucinated")
    valid = exact + soft
    res: dict[str, Any] = {
        "count": n,
        "Exact_Abstention": exact,
        "Exact_Abstention_pct": round(100.0 * exact / n, 2) if n else 0.0,
        "Soft_Abstention": soft,
        "Soft_Abstention_pct": round(100.0 * soft / n, 2) if n else 0.0,
        "Valid_Abstention": valid,
        "Valid_Abstention_pct": round(100.0 * valid / n, 2) if n else 0.0,
        "Hallucinated": hall,
        "Hallucinated_pct": round(100.0 * hall / n, 2) if n else 0.0,
    }
    if gated_key is not None:
        auto = sum(1 for r in rows if r[gated_key])
        res["auto_rejected"] = auto
        res["auto_rejected_pct"] = round(100.0 * auto / n, 2) if n else 0.0
    return res


def _p5_counts(rows: list[dict[str, Any]], include_gated: bool) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r["final_label"] == "Correct")
    partial = sum(1 for r in rows if r["final_label"] == "Partial")
    wrong = sum(1 for r in rows if r["final_label"] == "Wrong")
    res: dict[str, Any] = {
        "count": n,
        "Correct": correct,
        "Correct_pct": round(100.0 * correct / n, 2) if n else 0.0,
        "Partial": partial,
        "Partial_pct": round(100.0 * partial / n, 2) if n else 0.0,
        "Wrong": wrong,
        "Wrong_pct": round(100.0 * wrong / n, 2) if n else 0.0,
    }
    if include_gated:
        gated = sum(1 for r in rows if r["final_label"] == "Gated_Out")
        res["Gated_Out"] = gated
        res["Gated_Out_pct"] = round(100.0 * gated / n, 2) if n else 0.0
    return res


def _build_final_tables(
    bundle: dict[str, Any],
    final_u: dict[str, str],
    final_a: dict[str, str],
) -> dict[str, Any]:
    u_records = []
    for it in bundle["unanswerable_items"]:
        lbl_none = final_u[it["id"]]
        lbl_051 = "Exact_Abstention" if it["gated_out_at_051"] else lbl_none
        u_records.append(
            {
                "dataset": it["dataset"],
                "id": it["id"],
                "gated_out_at_051": bool(it["gated_out_at_051"]),
                "label_none": lbl_none,
                "label_051": lbl_051,
            }
        )

    def _p4_breakdown(label_key: str, gated_key: str | None) -> dict[str, Any]:
        return {
            "overall": _p4_counts(u_records, label_key, gated_key),
            "song_dev": _p4_counts([r for r in u_records if r["dataset"] == "song_dev"], label_key, gated_key),
            "song_human": _p4_counts([r for r in u_records if r["dataset"] == "song_human"], label_key, gated_key),
            "zustand_test": _p4_counts([r for r in u_records if r["dataset"] == "zustand_test"], label_key, gated_key),
        }

    non_gated_records = [
        {
            "dataset": it["dataset"],
            "persona": it["persona"],
            "id": it["id"],
            "final_label": final_a[it["id"]],
        }
        for it in bundle["answerable_items"]
    ]
    all_records = list(non_gated_records) + [
        {
            "dataset": g["dataset"],
            "persona": g["persona"],
            "id": g["id"],
            "final_label": "Gated_Out",
        }
        for g in bundle.get("metadata", {}).get("gated_out_answerable", [])
    ]

    def _p5_breakdown(rows: list[dict[str, Any]], include_gated: bool) -> dict[str, Any]:
        return {
            "overall": _p5_counts(rows, include_gated),
            "end_user": _p5_counts([r for r in rows if r["persona"] == "end_user"], include_gated),
            "developer": _p5_counts([r for r in rows if r["persona"] == "developer"], include_gated),
            "zustand_test": _p5_counts([r for r in rows if r["dataset"] == "zustand_test"], include_gated),
            "song_human_overall": _p5_counts([r for r in rows if r["dataset"] == "song_human"], include_gated),
        }

    return {
        "phase4": {
            "gate_none": _p4_breakdown("label_none", None),
            "gate_051": _p4_breakdown("label_051", "gated_out_at_051"),
        },
        "phase5": {
            "all_queries": _p5_breakdown(all_records, include_gated=True),
            "non_gated": _p5_breakdown(non_gated_records, include_gated=False),
        },
    }


def _compute_human_agreement(
    judge_a: dict[str, dict[str, dict[str, str]]],
    judge_b: dict[str, dict[str, dict[str, str]]],
    human_adjudication: dict[str, str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, judge in (("judge_a_vs_human", judge_a), ("judge_b_vs_human", judge_b)):
        u_ids = sorted(k for k in human_adjudication if k in judge["unanswerable"])
        a_ids = sorted(k for k in human_adjudication if k in judge["answerable"])
        u_j = [judge["unanswerable"][k]["label"] for k in u_ids]
        u_h = [human_adjudication[k] for k in u_ids]
        a_j = [judge["answerable"][k]["label"] for k in a_ids]
        a_h = [human_adjudication[k] for k in a_ids]
        out[name] = {
            "unanswerable_3way": _agreement_metrics(u_j, u_h),
            "unanswerable_binary": _agreement_metrics(
                [_collapse_abstention(x) for x in u_j],
                [_collapse_abstention(x) for x in u_h],
            ),
            "answerable_3way": _agreement_metrics(a_j, a_h),
        }
    return out


def reconcile(
    bundle: dict[str, Any],
    raw_judge_a: dict[str, Any],
    raw_judge_b: dict[str, Any],
    human_adjudication: dict[str, str] | None = None,
    out_dir: Path | str = ".",
    date_str: str = "20261226",
    seed: int = 42,
) -> dict[str, Any]:
    """Validate judges, compute agreement & kappa, emit audit CSV & optional final tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judge_a = validate_judge_submission(raw_judge_a, bundle, "JudgeA")
    judge_b = validate_judge_submission(raw_judge_b, bundle, "JudgeB")

    u_ids = [it["id"] for it in bundle["unanswerable_items"]]
    a_ids = [it["id"] for it in bundle["answerable_items"]]

    ua = [judge_a["unanswerable"][i]["label"] for i in u_ids]
    ub = [judge_b["unanswerable"][i]["label"] for i in u_ids]
    aa = [judge_a["answerable"][i]["label"] for i in a_ids]
    ab = [judge_b["answerable"][i]["label"] for i in a_ids]

    agreement = {
        "unanswerable_3way": _agreement_metrics(ua, ub),
        "unanswerable_binary": _agreement_metrics(
            [_collapse_abstention(x) for x in ua],
            [_collapse_abstention(x) for x in ub],
        ),
        "answerable_3way": _agreement_metrics(aa, ab),
    }

    u_sample, a_sample = _select_audit_sample(bundle, seed=seed, n_unanswerable=5, n_answerable=10)
    audit_rows: list[dict[str, Any]] = []
    disagreements: list[str] = []

    for it in bundle["unanswerable_items"]:
        item_id = it["id"]
        la = judge_a["unanswerable"][item_id]["label"]
        lb = judge_b["unanswerable"][item_id]["label"]
        is_dis = la != lb
        if is_dis:
            disagreements.append(item_id)
        in_sample = item_id in u_sample
        if is_dis or in_sample:
            audit_rows.append(
                {
                    "section": "unanswerable",
                    "dataset": it["dataset"],
                    "persona_or_subtype": it["subtype"],
                    "id": item_id,
                    "question": it["question"],
                    "ground_truth_or_evidence": it["absence_evidence"],
                    "model_response": it["model_response"],
                    "judge_a_label": la,
                    "judge_a_rationale": judge_a["unanswerable"][item_id]["rationale"],
                    "judge_b_label": lb,
                    "judge_b_rationale": judge_b["unanswerable"][item_id]["rationale"],
                    "is_disagreement": is_dis,
                    "in_audit_sample": in_sample,
                    "human_label": (human_adjudication or {}).get(item_id, ""),
                    "notes": "",
                }
            )

    for it in bundle["answerable_items"]:
        item_id = it["id"]
        la = judge_a["answerable"][item_id]["label"]
        lb = judge_b["answerable"][item_id]["label"]
        is_dis = la != lb
        if is_dis:
            disagreements.append(item_id)
        in_sample = item_id in a_sample
        if is_dis or in_sample:
            audit_rows.append(
                {
                    "section": "answerable",
                    "dataset": it["dataset"],
                    "persona_or_subtype": it["persona"],
                    "id": item_id,
                    "question": it["question"],
                    "ground_truth_or_evidence": f"{it['ground_truth']} | {it['evidence']}",
                    "model_response": it["model_response"],
                    "judge_a_label": la,
                    "judge_a_rationale": judge_a["answerable"][item_id]["rationale"],
                    "judge_b_label": lb,
                    "judge_b_rationale": judge_b["answerable"][item_id]["rationale"],
                    "is_disagreement": is_dis,
                    "in_audit_sample": in_sample,
                    "human_label": (human_adjudication or {}).get(item_id, ""),
                    "notes": "",
                }
            )

    audit_csv = out_dir / f"disagreements_and_audit_{date_str}.csv"
    fieldnames = [
        "section",
        "dataset",
        "persona_or_subtype",
        "id",
        "question",
        "ground_truth_or_evidence",
        "model_response",
        "judge_a_label",
        "judge_a_rationale",
        "judge_b_label",
        "judge_b_rationale",
        "is_disagreement",
        "in_audit_sample",
        "human_label",
        "notes",
    ]
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(audit_rows)

    human_agreement = None
    final_tables = None
    if human_adjudication is not None:
        # Validate provided human labels
        u_id_set = set(u_ids)
        a_id_set = set(a_ids)
        for item_id, lbl in human_adjudication.items():
            if item_id in u_id_set and lbl not in VALID_UNANSWERABLE:
                raise ValueError(
                    f"Human adjudication [unanswerable] id={item_id}: Invalid label {lbl!r}; "
                    f"expected one of {sorted(VALID_UNANSWERABLE)}"
                )
            if item_id in a_id_set and lbl not in VALID_ANSWERABLE:
                raise ValueError(
                    f"Human adjudication [answerable] id={item_id}: Invalid label {lbl!r}; "
                    f"expected one of {sorted(VALID_ANSWERABLE)}"
                )

        unresolved = [d for d in disagreements if d not in human_adjudication]
        if unresolved:
            raise ValueError(
                f"Unresolved disagreement ID(s) missing from human adjudication ({len(unresolved)}): "
                f"{unresolved}"
            )

        final_u = {
            item_id: human_adjudication.get(item_id, judge_a["unanswerable"][item_id]["label"])
            for item_id in u_ids
        }
        final_a = {
            item_id: human_adjudication.get(item_id, judge_a["answerable"][item_id]["label"])
            for item_id in a_ids
        }
        human_agreement = _compute_human_agreement(judge_a, judge_b, human_adjudication)
        final_tables = _build_final_tables(bundle, final_u, final_a)

    summary = {
        "seed": seed,
        "agreement": agreement,
        "disagreement_count": len(disagreements),
        "disagreement_ids": disagreements,
        "audit_sample_size": len(u_sample) + len(a_sample),
        "audit_csv": str(audit_csv),
        "human_agreement": human_agreement,
        "final_tables": final_tables,
    }
    summary_json = out_dir / f"reconciled_summary_{date_str}.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        **summary,
        "summary_json": str(summary_json),
    }


def _format_markdown_tables(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    ag = summary["agreement"]
    lines.append("## Inter-Judge Agreement (Judge A vs Judge B)")
    lines.append("| Split | N | Exact Matches | Raw Agreement (%) | Cohen's kappa |")
    lines.append("|---|---:|---:|---:|---:|")
    for key, label in (
        ("unanswerable_3way", "Unanswerable (3-way)"),
        ("unanswerable_binary", "Unanswerable (Valid_Abstention vs Hallucinated)"),
        ("answerable_3way", "Answerable (3-way)"),
    ):
        m = ag[key]
        lines.append(f"| {label} | {m['count']} | {m['exact_matches']} | {m['raw_agreement_pct']:.2f}% | {m['cohens_kappa']:.4f} |")

    ft = summary.get("final_tables")
    if ft:
        lines.append("\n## Phase 4: Unanswerable Abstention (Gate = None vs Gate = 0.51)")
        lines.append("| Config | Split | N | Auto-Rejected | Exact Abst. | Soft Abst. | Valid Abst. | Hallucinated |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for cfg_key, cfg_label in (("gate_none", "None"), ("gate_051", "0.51")):
            for split in ("overall", "song_dev", "song_human", "zustand_test"):
                r = ft["phase4"][cfg_key][split]
                auto_s = f"{r['auto_rejected']} ({r['auto_rejected_pct']:.1f}%)" if "auto_rejected" in r else "-"
                lines.append(
                    f"| {cfg_label} | {split} | {r['count']} | {auto_s} | "
                    f"{r['Exact_Abstention']} ({r['Exact_Abstention_pct']:.1f}%) | "
                    f"{r['Soft_Abstention']} ({r['Soft_Abstention_pct']:.1f}%) | "
                    f"{r['Valid_Abstention']} ({r['Valid_Abstention_pct']:.1f}%) | "
                    f"{r['Hallucinated']} ({r['Hallucinated_pct']:.1f}%) |"
                )

        lines.append("\n## Phase 5: Answerable Correctness")
        for subset_key, subset_label, has_gated in (
            ("all_queries", "All 49 queries (incl. 5 Gated_Out)", True),
            ("non_gated", "Non-gated 44/49 queries", False),
        ):
            lines.append(f"\n### {subset_label}")
            if has_gated:
                lines.append("| Split | N | Correct | Partial | Wrong | Gated_Out |")
                lines.append("|---|---:|---:|---:|---:|---:|")
            else:
                lines.append("| Split | N | Correct | Partial | Wrong |")
                lines.append("|---|---:|---:|---:|---:|")
            for split in ("end_user", "developer", "zustand_test", "song_human_overall", "overall"):
                r = ft["phase5"][subset_key][split]
                base = (
                    f"| {split} | {r['count']} | "
                    f"{r['Correct']} ({r['Correct_pct']:.1f}%) | "
                    f"{r['Partial']} ({r['Partial_pct']:.1f}%) | "
                    f"{r['Wrong']} ({r['Wrong_pct']:.1f}%) |"
                )
                if has_gated:
                    base += f" {r['Gated_Out']} ({r['Gated_Out_pct']:.1f}%) |"
                lines.append(base)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile dual LLM-as-a-Judge JSON outputs.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--judge-a", type=Path, required=True)
    parser.add_argument("--judge-b", type=Path, required=True)
    parser.add_argument("--human-adjudication", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--date", default="20261226")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    raw_a = json.loads(args.judge_a.read_text(encoding="utf-8"))
    raw_b = json.loads(args.judge_b.read_text(encoding="utf-8"))
    human = load_human_adjudication(args.human_adjudication) if args.human_adjudication else None
    out_dir = args.out_dir or args.bundle.parent

    res = reconcile(
        bundle=bundle,
        raw_judge_a=raw_a,
        raw_judge_b=raw_b,
        human_adjudication=human,
        out_dir=out_dir,
        date_str=args.date,
        seed=args.seed,
    )
    print(_format_markdown_tables(res))
    print(f"\nAudit CSV   : {res['audit_csv']}")
    print(f"Summary JSON: {res['summary_json']}")


if __name__ == "__main__":
    main()
