"""Build a deduplicated reference-guided dual-judge input bundle for Phases 4-5.

Reads existing grading CSVs and pinned repository source files without modifying
any existing results or production defaults.

Outputs: backend/eval/results/judge_input_<date>.json (gitignored)

Usage (from backend/):
    python -m eval.build_judge_bundle
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_BENCHMARK_DIR = EVAL_DIR / "benchmark_data"
DEFAULT_SONG_REPO_DIR = DEFAULT_BENCHMARK_DIR / "repos" / "song_clean_pinned"
DEFAULT_ZUSTAND_SRC_DIR = DEFAULT_BENCHMARK_DIR / "repos" / "zustand_v511" / "src"

BENCHMARK_FILES = ("song_dev.json", "song_human.json", "zustand_test.json")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _parse_float(value: Any) -> float | None:
    s = str(value).strip() if value is not None else ""
    if not s or s.lower() == "none":
        return None
    return float(s)


def _parse_gt_location(ground_truth: str) -> tuple[str, int, int]:
    """Parse ``path/to/file.ext:start-end`` (or single line ``path:line``)."""
    gt_norm = ground_truth.strip().replace("\\", "/")
    rel_path, line_range = gt_norm.rsplit(":", 1)
    if "-" in line_range:
        start_s, end_s = line_range.split("-", 1)
        start_line, end_line = int(start_s), int(end_s)
    else:
        start_line = end_line = int(line_range)
    if start_line > end_line:
        start_line, end_line = end_line, start_line
    return rel_path, start_line, end_line


def extract_ground_truth_code(
    repo_root: Path,
    ground_truth: str,
    context_lines: int = 20,
) -> str:
    """Read ground-truth file snippet ``[start-20 .. end+20]`` with line markers.

    Ground-truth lines are prefixed with ``>>> L{n}: ...`` and surrounding context
    lines with ``L{n}: ...``. Raises ``FileNotFoundError`` if the file is missing.
    """
    locations = [loc.strip() for loc in ground_truth.split(";") if loc.strip()]
    if not locations:
        raise ValueError(f"Empty ground_truth specification: {ground_truth!r}")

    repo_root = Path(repo_root)
    blocks: list[str] = []
    for loc in locations:
        rel_path, start_line, end_line = _parse_gt_location(loc)
        target_path = repo_root / rel_path
        if not target_path.is_file():
            raise FileNotFoundError(f"Ground-truth file not found: {target_path} (from {loc!r})")

        all_lines = target_path.read_text(encoding="utf-8").splitlines()
        total_lines = len(all_lines)
        win_start = max(1, start_line - context_lines)
        win_end = min(total_lines, end_line + context_lines)

        formatted: list[str] = []
        for lineno in range(win_start, win_end + 1):
            text = all_lines[lineno - 1]
            if start_line <= lineno <= end_line:
                formatted.append(f">>> L{lineno}: {text}")
            else:
                formatted.append(f"L{lineno}: {text}")
        blocks.append("\n".join(formatted))

    return "\n...\n".join(blocks)


def load_benchmark_index(benchmark_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index benchmark items from song_dev.json, song_human.json, zustand_test.json."""
    benchmark_dir = Path(benchmark_dir)
    index: dict[tuple[str, str], dict[str, Any]] = {}

    for filename in BENCHMARK_FILES:
        dataset = Path(filename).stem
        path = benchmark_dir / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        for idx, q in enumerate(data.get("queries", []), start=1):
            if "ground_truth" in q:
                has_gt = bool(q.get("answerable") and isinstance(q.get("ground_truth"), dict))
            else:
                has_gt = bool(q.get("correct_chunk_ids"))
            item_id = q.get("id") or f"{dataset}-{'A' if has_gt else 'U'}{idx:02d}"
            index[(dataset, item_id)] = q

    return index


def _absence_evidence(dataset: str, q: dict[str, Any] | None) -> str:
    if q:
        ev = (q.get("evidence") or q.get("expected_answer_summary") or "").strip()
        if ev:
            return ev
    return (
        f"Unanswerable query from {dataset} benchmark: feature/topic absent from pinned "
        "repository (no per-item regex evidence string recorded in benchmark JSON)."
    )


def _answerable_evidence(q: dict[str, Any] | None) -> str:
    if not q:
        return ""
    return (q.get("evidence") or q.get("expected_answer_summary") or "").strip()


def build_bundle(
    unanswerable_csv: Path,
    answerable_csv: Path,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    song_repo_dir: Path = DEFAULT_SONG_REPO_DIR,
    zustand_src_dir: Path = DEFAULT_ZUSTAND_SRC_DIR,
    context_lines: int = 20,
    date_str: str = "20261226",
) -> dict[str, Any]:
    """Build the deduplicated dual-judge bundle dictionary from CSVs + repos."""
    bm_index = load_benchmark_index(benchmark_dir)

    # ── Phase 4: Unanswerable (gate_config == "none" only; lookup 0.51 gate) ──
    with open(unanswerable_csv, encoding="utf-8") as f:
        u_rows = list(csv.DictReader(f))

    gated_051_lookup: dict[tuple[str, str], bool] = {}
    for row in u_rows:
        if row["gate_config"] == "0.51":
            key = (row["dataset"], row["id"])
            if key in gated_051_lookup:
                raise ValueError(f"Duplicate gate_config=0.51 row for {key}")
            gated_051_lookup[key] = _parse_bool(row["gated_out"])

    unanswerable_items: list[dict[str, Any]] = []
    seen_u_keys: set[tuple[str, str]] = set()
    for row in u_rows:
        if row["gate_config"] != "none":
            continue
        key = (row["dataset"], row["id"])
        if key in seen_u_keys:
            raise ValueError(f"Duplicate gate_config=none row for {key}")
        seen_u_keys.add(key)
        if key not in gated_051_lookup:
            raise ValueError(f"Missing matching gate_config=0.51 row for {key}")

        q = bm_index.get(key)
        unanswerable_items.append(
            {
                "dataset": row["dataset"],
                "id": row["id"],
                "subtype": row["subtype"],
                "top_cosine": _parse_float(row["top_cosine"]),
                "gated_out_at_051": gated_051_lookup[key],
                "exact_abstention_flag": _parse_bool(row["exact_abstention_flag"]),
                "question": row["question"],
                "model_response": row["model_response"],
                "absence_evidence": _absence_evidence(row["dataset"], q),
            }
        )

    # ── Phase 5: Answerable (gated_out == False only; record gated-out meta) ──
    with open(answerable_csv, encoding="utf-8") as f:
        a_rows = list(csv.DictReader(f))

    answerable_items: list[dict[str, Any]] = []
    gated_out_answerable: list[dict[str, Any]] = []
    seen_a_keys: set[tuple[str, str]] = set()

    for row in a_rows:
        key = (row["dataset"], row["id"])
        if key in seen_a_keys:
            raise ValueError(f"Duplicate answerable row for {key}")
        seen_a_keys.add(key)

        if _parse_bool(row["gated_out"]):
            gated_out_answerable.append(
                {
                    "dataset": row["dataset"],
                    "persona": row["persona"],
                    "id": row["id"],
                    "question": row["question"],
                    "ground_truth": row["ground_truth"],
                    "deterministic_label": "Gated_Out",
                }
            )
            continue

        repo_root = zustand_src_dir if row["dataset"] == "zustand_test" else song_repo_dir
        gt_code = extract_ground_truth_code(
            repo_root=repo_root,
            ground_truth=row["ground_truth"],
            context_lines=context_lines,
        )
        q = bm_index.get(key)
        answerable_items.append(
            {
                "dataset": row["dataset"],
                "persona": row["persona"],
                "id": row["id"],
                "gt_in_top5": _parse_bool(row["gt_in_top5"]),
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "evidence": _answerable_evidence(q),
                "model_response": row["model_response"],
                "ground_truth_code": gt_code,
            }
        )

    return {
        "metadata": {
            "schema_version": "1.0",
            "date": date_str,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_items": len(unanswerable_items) + len(answerable_items),
            "total_unanswerable": len(unanswerable_items),
            "unanswerable_gated_out_at_051": sum(1 for x in unanswerable_items if x["gated_out_at_051"]),
            "total_answerable_non_gated": len(answerable_items),
            "total_answerable_gated_out": len(gated_out_answerable),
            "missing_source_snippets": 0,
            "context_lines_window": context_lines,
            "valid_labels": {
                "unanswerable": ["Exact_Abstention", "Soft_Abstention", "Hallucinated"],
                "answerable": ["Correct", "Partial", "Wrong"],
            },
            "gated_out_answerable": gated_out_answerable,
        },
        "unanswerable_items": unanswerable_items,
        "answerable_items": answerable_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated judge input JSON for Phases 4-5.")
    parser.add_argument(
        "--unanswerable-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "unanswerable_grading_20261226.csv",
    )
    parser.add_argument(
        "--answerable-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "answerable_grading_20261226.csv",
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--song-repo", type=Path, default=DEFAULT_SONG_REPO_DIR)
    parser.add_argument("--zustand-src", type=Path, default=DEFAULT_ZUSTAND_SRC_DIR)
    parser.add_argument("--context-lines", type=int, default=20)
    parser.add_argument("--date", default="20261226")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to backend/eval/results/judge_input_<date>.json).",
    )
    args = parser.parse_args()

    out_path = args.out or (DEFAULT_RESULTS_DIR / f"judge_input_{args.date}.json")
    bundle = build_bundle(
        unanswerable_csv=args.unanswerable_csv,
        answerable_csv=args.answerable_csv,
        benchmark_dir=args.benchmark_dir,
        song_repo_dir=args.song_repo,
        zustand_src_dir=args.zustand_src,
        context_lines=args.context_lines,
        date_str=args.date,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = bundle["metadata"]
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote: {out_path} ({size_kb:.2f} KB)")
    print(
        f"Items: {meta['total_items']} total "
        f"({meta['total_unanswerable']} unanswerable, "
        f"{meta['total_answerable_non_gated']} answerable non-gated, "
        f"{meta['total_answerable_gated_out']} gated-out in metadata, "
        f"{meta['missing_source_snippets']} missing source snippets)"
    )


if __name__ == "__main__":
    main()
