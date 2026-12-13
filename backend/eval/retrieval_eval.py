"""Retrieval-only benchmark runner (BM25, dense, and hybrid RRF) without Ollama.

Runs against an existing Chroma index (or optionally reindexes a workspace) and
reports Recall@1, Recall@5, MRR, and Precision@5 for each retrieval arm, along
with per-query top cosine similarity scores split into answerable and
unanswerable queries.

Usage (from backend/):
    python -m eval.retrieval_eval --benchmark eval/benchmark_data/song_dev.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Allow running directly or via `python -m eval.retrieval_eval`
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval.eval_runner import RESULTS_DIR, load_benchmark
from eval.harness import (
    RunResult,
    TestCase,
    _answerable_results,
    _chunk_matches,
    recall_at_k,
    retrieval_precision,
)


def _chunk_to_id(chunk) -> str:
    return f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"


def mean_reciprocal_rank(results: list[RunResult], k: int = 5) -> float:
    """Mean Reciprocal Rank over answerable queries (using line-overlap matching)."""
    answerable = _answerable_results(results)
    if not answerable:
        return 0.0

    rr_sum = 0.0
    for r in answerable:
        for rank, ret_id in enumerate(r.retrieved_chunk_ids[:k], start=1):
            if any(_chunk_matches(ret_id, cid) for cid in r.test_case.correct_chunk_ids):
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(answerable)


def compute_arm_metrics(results: list[RunResult]) -> dict[str, float]:
    """Compute Recall@1, Recall@5, MRR@5, and Precision@5 for one retrieval arm."""
    return {
        "recall_at_1": recall_at_k(results, k=1),
        "recall_at_5": recall_at_k(results, k=5),
        "mrr": mean_reciprocal_rank(results, k=5),
        "precision_at_5": retrieval_precision(results, k=5),
    }


def _summarize_scores(scores: list[float]) -> dict[str, float] | None:
    if not scores:
        return None
    return {
        "count": len(scores),
        "min": min(scores),
        "median": statistics.median(scores),
        "mean": statistics.mean(scores),
        "max": max(scores),
    }


def split_top_cosine_scores(entries: list[dict]) -> dict:
    """Split per-query top cosine score records into answerable and unanswerable."""
    answerable = [e for e in entries if e["answerable"]]
    unanswerable = [e for e in entries if not e["answerable"]]

    ans_scores = [e["top_cosine"] for e in answerable if e["top_cosine"] is not None]
    unans_scores = [e["top_cosine"] for e in unanswerable if e["top_cosine"] is not None]

    return {
        "answerable": answerable,
        "unanswerable": unanswerable,
        "answerable_summary": _summarize_scores(ans_scores),
        "unanswerable_summary": _summarize_scores(unans_scores),
    }


def find_duplicate_chunk_coords(ids: list[str], metadatas: list[dict]) -> list[dict]:
    """Return any (file_path, start_line, end_line) coordinate shared by >1 chunk."""
    groups: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    for chunk_id, meta in zip(ids, metadatas):
        key = (meta["file_path"], meta["start_line"], meta["end_line"])
        groups[key].append(chunk_id)

    return [
        {
            "coord": f"{fp}:{start}-{end}",
            "count": len(cids),
            "chunk_ids": cids,
        }
        for (fp, start, end), cids in sorted(groups.items())
        if len(cids) > 1
    ]


def find_hybrid_misses_where_dense_hits(
    dense_results: list[RunResult],
    hybrid_results: list[RunResult],
    k: int = 5,
) -> list[dict]:
    """Return answerable queries where dense hits in top-k but hybrid misses."""
    misses = []
    for idx, (dense_r, hybrid_r) in enumerate(zip(dense_results, hybrid_results), start=1):
        correct_ids = dense_r.test_case.correct_chunk_ids
        if not correct_ids:
            continue
        dense_hit = any(
            _chunk_matches(ret_id, cid)
            for ret_id in dense_r.retrieved_chunk_ids[:k]
            for cid in correct_ids
        )
        hybrid_hit = any(
            _chunk_matches(ret_id, cid)
            for ret_id in hybrid_r.retrieved_chunk_ids[:k]
            for cid in correct_ids
        )
        if dense_hit and not hybrid_hit:
            misses.append(
                {
                    "index": idx,
                    "question": dense_r.test_case.question,
                    "correct_chunk_ids": correct_ids,
                    "dense_top_k": dense_r.retrieved_chunk_ids[:k],
                    "hybrid_top_k": hybrid_r.retrieved_chunk_ids[:k],
                }
            )
    return misses


def run_retrieval_eval(
    benchmark_path: str,
    workspace_path: str | None = None,
    reindex: bool = False,
    top_k: int = 5,
    chroma_dir: str | None = None,
) -> dict:
    """Run BM25, dense, and hybrid retrieval on a benchmark without Ollama."""
    # Ensure relative CHROMA_PERSIST_DIR (./.chroma) resolves from backend/
    os.chdir(BACKEND_DIR)

    import config
    import ingestion.indexer as indexer
    import retrieval.hybrid_search as hs

    if chroma_dir:
        config.CHROMA_PERSIST_DIR = chroma_dir
        indexer._chroma_client = None
        indexer._collection = None
        hs._chroma_client = None
        hs._collection = None
        hs.invalidate_bm25_cache()

    _bm25_search = hs._bm25_search
    _get_collection = hs._get_collection
    _vector_search = hs._vector_search
    retrieve = hs.retrieve

    cases: list[TestCase] = load_benchmark(benchmark_path, workspace_path)

    if reindex:
        if not workspace_path:
            raise ValueError("--workspace is required when --reindex is set")
        from ingestion.indexer import index_workspace

        print(f"[Reindex] Indexing {workspace_path}...")
        idx_res = index_workspace(os.path.abspath(workspace_path))
        print(f"  Indexed {idx_res.files_indexed} files, {idx_res.chunks_created} chunks")

    collection = _get_collection()
    chunk_count = collection.count()
    if chunk_count == 0:
        raise RuntimeError(
            "Chroma collection is empty. Index the target workspace first or pass --workspace --reindex."
        )

    arm_results: dict[str, list[RunResult]] = {
        "bm25": [],
        "dense": [],
        "hybrid": [],
    }
    cosine_entries: list[dict] = []

    for idx, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        bm25_chunks = _bm25_search(case.question, top_k=top_k)
        bm25_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        dense_chunks = _vector_search(case.question, top_k=top_k)
        dense_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        hybrid_chunks = retrieve(case.question, top_k=top_k)
        hybrid_ms = (time.perf_counter() - t2) * 1000

        for arm_name, chunks, ms in (
            ("bm25", bm25_chunks, bm25_ms),
            ("dense", dense_chunks, dense_ms),
            ("hybrid", hybrid_chunks, hybrid_ms),
        ):
            arm_results[arm_name].append(
                RunResult(
                    test_case=case,
                    retrieved_chunk_ids=[_chunk_to_id(c) for c in chunks],
                    answer_text="",
                    citations=[],
                    retrieval_latency_ms=ms,
                    generation_latency_ms=0.0,
                )
            )

        top_cosine = float(dense_chunks[0].score) if dense_chunks else None
        top_dense_id = _chunk_to_id(dense_chunks[0]) if dense_chunks else None
        top_hybrid_rrf = float(hybrid_chunks[0].score) if hybrid_chunks else None
        cosine_entries.append(
            {
                "index": idx,
                "question": case.question,
                "answerable": bool(case.correct_chunk_ids),
                "top_cosine": top_cosine,
                "top_dense_id": top_dense_id,
                "top_hybrid_rrf": top_hybrid_rrf,
            }
        )

    metrics = {arm: compute_arm_metrics(res) for arm, res in arm_results.items()}
    cosine_split = split_top_cosine_scores(cosine_entries)
    all_docs = collection.get(include=["metadatas"])
    indexed_files = sorted({m["file_path"] for m in all_docs["metadatas"]})
    duplicate_coords = find_duplicate_chunk_coords(all_docs["ids"], all_docs["metadatas"])
    hybrid_misses_dense_hits = find_hybrid_misses_where_dense_hits(
        arm_results["dense"], arm_results["hybrid"], k=top_k
    )

    report = {
        "benchmark_file": benchmark_path,
        "chunk_count": chunk_count,
        "indexed_files": indexed_files,
        "duplicate_chunk_coords": duplicate_coords,
        "n_cases": len(cases),
        "n_answerable": len(cosine_split["answerable"]),
        "n_unanswerable": len(cosine_split["unanswerable"]),
        "top_k": top_k,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "hybrid_misses_dense_hits": hybrid_misses_dense_hits,
        "cosine_scores": cosine_split,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = Path(benchmark_path).stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"retrieval_{stem}_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["output_file"] = out_path

    return report


def _print_report(report: dict) -> None:
    print(f"\nRetrieval-Only Evaluation ({report['benchmark_file']})")
    print(
        f"Chunks in Chroma: {report['chunk_count']} | "
        f"Queries: {report['n_cases']} "
        f"({report['n_answerable']} answerable, {report['n_unanswerable']} unanswerable)"
    )
    print("\nArm Metrics:")
    print(f"  {'Arm':<10} {'Recall@1':>10} {'Recall@5':>10} {'MRR':>10} {'Prec@5':>10}")
    print("  " + "-" * 54)
    for arm in ("bm25", "dense", "hybrid"):
        m = report["metrics"][arm]
        print(
            f"  {arm:<10} {m['recall_at_1']:>10.4f} {m['recall_at_5']:>10.4f} "
            f"{m['mrr']:>10.4f} {m['precision_at_5']:>10.4f}"
        )

    cos = report["cosine_scores"]
    print("\nTop Cosine Score Summary:")
    for label in ("answerable", "unanswerable"):
        s = cos[f"{label}_summary"]
        if s:
            print(
                f"  {label:<13} n={s['count']:<3} "
                f"min={s['min']:.4f}  median={s['median']:.4f}  "
                f"mean={s['mean']:.4f}  max={s['max']:.4f}"
            )

    for label in ("answerable", "unanswerable"):
        print(f"\nTop Cosine Scores — {label.upper()} ({len(cos[label])}):")
        for row in cos[label]:
            score_str = f"{row['top_cosine']:.4f}" if row["top_cosine"] is not None else "None"
            print(f"  [{row['index']:>2}] {score_str} | {row['top_dense_id']} | {row['question']}")

    print(f"\nIndexed Files ({len(report['indexed_files'])}):")
    for fp in report["indexed_files"]:
        print(f"  {fp}")

    dups = report["duplicate_chunk_coords"]
    print(f"\nDuplicate (file, start_line, end_line) Chunks: {len(dups)}")
    for d in dups:
        print(f"  {d['coord']} (count={d['count']}): {d['chunk_ids']}")

    misses = report["hybrid_misses_dense_hits"]
    print(f"\nHybrid Misses in Top-{report['top_k']} Where Dense Hits ({len(misses)}):")
    for m in misses:
        print(f"  [{m['index']:>2}] {m['question']}")
        print(f"       expected: {m['correct_chunk_ids']}")
        print(f"       dense:    {m['dense_top_k']}")
        print(f"       hybrid:   {m['hybrid_top_k']}")

    print(f"\nSaved report: {report['output_file']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval-only evaluation (BM25, dense, hybrid)")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark JSON")
    parser.add_argument("--workspace", default=None, help="Optional workspace path for path/line validation or --reindex")
    parser.add_argument("--reindex", action="store_true", help="Reindex workspace before running retrieval")
    parser.add_argument("--top-k", type=int, default=5, help="Cutoff k (default: 5)")
    parser.add_argument("--chroma-dir", default=None, help="Optional Chroma persistence dir override")
    args = parser.parse_args()

    report = run_retrieval_eval(
        benchmark_path=args.benchmark,
        workspace_path=args.workspace,
        reindex=args.reindex,
        top_k=args.top_k,
        chroma_dir=args.chroma_dir,
    )
    _print_report(report)


if __name__ == "__main__":
    main()
