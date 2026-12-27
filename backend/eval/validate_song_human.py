"""Validator for the human-written `song_human.json` benchmark.

Checks:
1. Required fields per item: `id`, `question`, `answerable` (bool),
   `persona` ("end_user" | "developer"), `ground_truth`, `evidence`.
   - Answerable items: `ground_truth` must be a dict with non-empty `file_path`
     (workspace-relative, forward slashes) and positive integer `start_line`,
     `end_line` with `start_line <= end_line`.
   - Unanswerable items: `ground_truth` must be `null`, and `evidence` must be
     a non-empty string (or non-empty object/list) proving the feature is absent.
2. Exact target balance:
   - 14 answerable `end_user`
   - 15 answerable `developer`
   -  6 unanswerable `end_user`
   -  5 unanswerable `developer`
   (40 total items)
3. Unique IDs and unique normalized questions within `song_human.json`.
4. Zero duplicate questions (case/punctuation/whitespace-normalized) against
   `song_dev.json`.
5. Zero uncovered ground-truth ranges against `.chroma_song_clean_s1`
   (`UNCOVERED_BY_INDEX: []`).

Usage (from backend/):
    python -m eval.validate_song_human \
        --input eval/benchmark_data/song_human.json \
        --dev eval/benchmark_data/song_dev.json \
        --chroma-dir .chroma_song_clean_s1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

TARGET_COUNTS = {
    ("end_user", True): 14,
    ("developer", True): 15,
    ("end_user", False): 6,
    ("developer", False): 5,
}
REQUIRED_FIELDS = {"id", "question", "answerable", "persona", "ground_truth", "evidence"}
VALID_PERSONAS = {"end_user", "developer"}


def _normalize_question(text: str) -> str:
    """Lowercase, collapse whitespace, and strip trailing/inner punctuation for dedup."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _is_nonempty_evidence(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return False


def _load_chroma_ranges(chroma_dir: str, collection_name: str = "codebase_chunks") -> dict[str, list[tuple[int, int]]]:
    import chromadb

    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_collection(collection_name)
    docs = collection.get(include=["metadatas"])
    by_file: dict[str, list[tuple[int, int]]] = {}
    for meta in docs["metadatas"]:
        fp = str(meta["file_path"]).replace("\\", "/")
        by_file.setdefault(fp, []).append((int(meta["start_line"]), int(meta["end_line"])))
    return by_file


def validate_song_human(
    data: dict[str, Any],
    dev_questions: list[str] | None = None,
    chroma_ranges: dict[str, list[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    """Validate parsed `song_human.json` content and return a structured report."""
    errors: list[str] = []
    uncovered: list[str] = []
    duplicate_with_dev: list[dict[str, str]] = []
    duplicate_internal: list[dict[str, str]] = []
    counts: dict[tuple[str, bool], int] = {k: 0 for k in TARGET_COUNTS}

    queries = data.get("queries")
    if not isinstance(queries, list):
        return {
            "valid": False,
            "errors": ["Top-level 'queries' must be a list."],
            "counts": {f"{p}_{'answerable' if a else 'unanswerable'}": c for (p, a), c in counts.items()},
            "UNCOVERED_BY_INDEX": [],
            "duplicate_with_dev": [],
            "duplicate_internal": [],
        }

    dev_norm_map: dict[str, str] = {}
    for q in dev_questions or []:
        norm = _normalize_question(q)
        if norm:
            dev_norm_map[norm] = q

    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}

    for idx, item in enumerate(queries, start=1):
        prefix = f"Item #{idx}"
        if not isinstance(item, dict):
            errors.append(f"{prefix}: entry must be a JSON object.")
            continue

        missing = sorted(REQUIRED_FIELDS - set(item.keys()))
        if missing:
            errors.append(f"{prefix}: missing required field(s): {missing}")

        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            errors.append(f"{prefix}: 'id' must be a non-empty string.")
        else:
            prefix = f"Item #{idx} ({item_id})"
            if item_id in seen_ids:
                errors.append(f"{prefix}: duplicate id '{item_id}'.")
            seen_ids.add(item_id)

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{prefix}: 'question' must be a non-empty string.")
        else:
            norm_q = _normalize_question(question)
            if not norm_q:
                errors.append(f"{prefix}: 'question' contains no alphanumeric content.")
            else:
                if norm_q in seen_questions:
                    duplicate_internal.append(
                        {"id": str(item_id), "duplicate_of_id": seen_questions[norm_q], "question": question}
                    )
                    errors.append(f"{prefix}: duplicate question of {seen_questions[norm_q]}.")
                else:
                    seen_questions[norm_q] = str(item_id)

                if norm_q in dev_norm_map:
                    duplicate_with_dev.append(
                        {"id": str(item_id), "question": question, "dev_question": dev_norm_map[norm_q]}
                    )
                    errors.append(f"{prefix}: question duplicates song_dev.json entry.")

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            errors.append(f"{prefix}: 'answerable' must be a boolean (true/false).")

        persona = item.get("persona")
        if persona not in VALID_PERSONAS:
            errors.append(f"{prefix}: 'persona' must be one of {sorted(VALID_PERSONAS)}, got {persona!r}.")

        if persona in VALID_PERSONAS and isinstance(answerable, bool):
            counts[(persona, answerable)] += 1

        gt = item.get("ground_truth")
        evidence = item.get("evidence")

        if answerable is True:
            if not isinstance(gt, dict):
                errors.append(f"{prefix}: answerable item must have 'ground_truth' object.")
            else:
                fp = gt.get("file_path")
                start_line = gt.get("start_line")
                end_line = gt.get("end_line")
                gt_ok = True
                if not isinstance(fp, str) or not fp.strip():
                    errors.append(f"{prefix}: ground_truth.file_path must be a non-empty string.")
                    gt_ok = False
                elif os.path.isabs(fp) or re.match(r"^[A-Za-z]:[\\/]", fp):
                    errors.append(f"{prefix}: ground_truth.file_path must be workspace-relative, got {fp!r}.")
                    gt_ok = False
                if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
                    errors.append(f"{prefix}: ground_truth.start_line must be an integer >= 1.")
                    gt_ok = False
                if not isinstance(end_line, int) or isinstance(end_line, bool) or end_line < 1:
                    errors.append(f"{prefix}: ground_truth.end_line must be an integer >= 1.")
                    gt_ok = False
                if gt_ok and start_line > end_line:
                    errors.append(
                        f"{prefix}: ground_truth.start_line ({start_line}) > end_line ({end_line})."
                    )
                    gt_ok = False

                if gt_ok and chroma_ranges is not None:
                    fp_norm = fp.replace("\\", "/")
                    ranges = chroma_ranges.get(fp_norm, [])
                    covered = any(s <= end_line and start_line <= e for s, e in ranges)
                    if not covered:
                        coord = f"{fp_norm}:{start_line}-{end_line}"
                        uncovered.append(f"{item_id}: {coord}")
                        errors.append(f"{prefix}: ground_truth {coord} is NOT covered by Chroma index.")
        elif answerable is False:
            if gt is not None:
                errors.append(f"{prefix}: unanswerable item must have 'ground_truth': null.")
            if not _is_nonempty_evidence(evidence):
                errors.append(f"{prefix}: unanswerable item must include non-empty 'evidence' proof.")

    for (persona, ans), expected in TARGET_COUNTS.items():
        actual = counts[(persona, ans)]
        if actual != expected:
            label = f"{persona} / {'answerable' if ans else 'unanswerable'}"
            errors.append(f"Balance mismatch for {label}: expected {expected}, got {actual}.")

    expected_total = sum(TARGET_COUNTS.values())
    if len(queries) != expected_total:
        errors.append(f"Total item count mismatch: expected {expected_total}, got {len(queries)}.")

    return {
        "valid": len(errors) == 0,
        "total": len(queries),
        "counts": {
            f"{p}_{'answerable' if a else 'unanswerable'}": c
            for (p, a), c in counts.items()
        },
        "target_counts": {
            f"{p}_{'answerable' if a else 'unanswerable'}": c
            for (p, a), c in TARGET_COUNTS.items()
        },
        "UNCOVERED_BY_INDEX": uncovered,
        "duplicate_with_dev": duplicate_with_dev,
        "duplicate_internal": duplicate_internal,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate human-written song_human.json benchmark.")
    parser.add_argument("--input", default="eval/benchmark_data/song_human.json", help="Path to song_human.json")
    parser.add_argument("--dev", default="eval/benchmark_data/song_dev.json", help="Path to song_dev.json")
    parser.add_argument("--chroma-dir", default=".chroma_song_clean_s1", help="Path to clean Song Chroma index")
    parser.add_argument("--skip-index", action="store_true", help="Skip Chroma range coverage check")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        sys.exit(2)

    data = json.loads(input_path.read_text(encoding="utf-8"))

    dev_questions: list[str] = []
    dev_path = Path(args.dev)
    if dev_path.exists():
        dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
        dev_questions = [q.get("question", "") for q in dev_data.get("queries", [])]
    else:
        print(f"WARNING: dev benchmark not found at {dev_path}; skipping dev duplicate check.")

    chroma_ranges = None
    if not args.skip_index:
        chroma_ranges = _load_chroma_ranges(args.chroma_dir)

    report = validate_song_human(data, dev_questions=dev_questions, chroma_ranges=chroma_ranges)

    print("song_human.json Validation Report")
    print("=" * 40)
    print(f"Total items: {report['total']} (target: {sum(TARGET_COUNTS.values())})")
    print("Counts:", json.dumps(report["counts"], indent=2))
    print(f"UNCOVERED_BY_INDEX: {report['UNCOVERED_BY_INDEX']}")
    print(f"Duplicate with song_dev.json: {len(report['duplicate_with_dev'])}")
    print(f"Internal duplicates: {len(report['duplicate_internal'])}")
    if report["errors"]:
        print(f"\nErrors ({len(report['errors'])}):")
        for err in report["errors"]:
            print(f"  - {err}")
        sys.exit(1)

    print("\nSTATUS: VALID")
    sys.exit(0)


if __name__ == "__main__":
    main()
