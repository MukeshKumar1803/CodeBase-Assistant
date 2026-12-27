"""Track 1 Phases 1-3 Retrieval Evaluation Runner (no Ollama, no prod edits).

Covers:
  - Phase 1: BM25, Dense, Hybrid RRF (50/50), Hybrid RRF (70/30) across
    Clean AST and Line-Fallback indexes (MIN_VECTOR_COSINE=None, LSP=OFF, k=5).
    Reports overall + end_user/developer splits when persona labels exist.
  - Phase 2: Zero-shot pre-RRF cosine gate transfer (frozen 0.51 and 0.47 on
    AST; frozen 0.47 on Line-Fallback), asserting 0 non-gated diffs vs None.
  - Phase 3: Leak-free Trigger Source A LSP boosting (2x2: LSP OFF/ON x
    Gate None/frozen), reporting both:
      (i)  any_ident: any explicit code identifier token in case.question
      (ii) symbol_query: LspHelper.isSymbolQuery(question) + identifier token
    Uses the real TypeScript Language Service via eval/lsp_extractor.js.

Usage (from backend/):
    python -m eval.track1_retrieval_phases
    python -m eval.track1_retrieval_phases --include-song-human
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval.eval_runner import RESULTS_DIR, _validate_benchmark_queries
from eval.harness import RunResult, TestCase, _chunk_matches, recall_at_k, retrieval_precision
from eval.retrieval_eval import _chunk_to_id, compute_arm_metrics, find_duplicate_chunk_coords, mean_reciprocal_rank

# Exact mirror of extension/src/lspHelper.ts LspHelper.isSymbolQuery()
_SYMBOL_QUERY_PATTERNS = [
    re.compile(r"\b(?:what\s+calls|who\s+calls|calls\s+to)\b", re.I),
    re.compile(r"\b(?:where\s+is|where\s+are)\b.{0,40}\b(?:used|called|imported|referenced)\b", re.I),
    re.compile(r"\b(?:all\s+references?|find\s+references?|references?\s+to)\b", re.I),
    re.compile(r"\b(?:what\s+does|how\s+does)\b.{0,30}\b(?:function|method|hook|component)\b", re.I),
    re.compile(r"\b(?:imports?\s+of|who\s+imports?)\b", re.I),
]

_BACKTICK_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)\(?\)?`")
_CALL_SYNTAX_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\(\)")
_SNAKE_CASE_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+)\b")
_CAMEL_CASE_RE = re.compile(r"\b([a-z][a-z0-9]*[A-Z][A-Za-z0-9]*)\b")
_MULTI_CAP_PASCAL_RE = re.compile(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b")
_ALL_CAPS_CONST_RE = re.compile(r"\b([A-Z]{2,}_[A-Z0-9_]+)\b")

_PINNED_COMMITS = {
    "song_frontend": "1ee2943a3333229fe463a100502b959210a87f39",
    "song_backend": "9904a5446ff4fb7b43332928712a68e9a0cc1ee6",
    "zustand_tag": "v5.1.1",
    "zustand_sha": "599b8d288c51ce2b395bbeb27f2f6f53bef2fbc9",
}


def is_symbol_query(question: str) -> bool:
    """Exact Python mirror of extension/src/lspHelper.ts LspHelper.isSymbolQuery()."""
    return any(p.search(question) for p in _SYMBOL_QUERY_PATTERNS)


def extract_query_identifiers(question: str) -> list[str]:
    """Extract explicit code-identifier tokens strictly from the query string.

    Purely syntactic rules — never inspects ground-truth files or metadata.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for rx in (
        _BACKTICK_RE,
        _CALL_SYNTAX_RE,
        _SNAKE_CASE_RE,
        _CAMEL_CASE_RE,
        _MULTI_CAP_PASCAL_RE,
        _ALL_CAPS_CONST_RE,
    ):
        for match in rx.finditer(question):
            tok = match.group(1)
            if tok and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
    return ordered


def normalize_benchmark_items(data: dict[str, Any], benchmark_path: str) -> list[dict[str, Any]]:
    """Load both standard benchmark JSON and `song_human.json` schema seamlessly."""
    items: list[dict[str, Any]] = []
    raw_queries = data["queries"]
    stem = Path(benchmark_path).stem

    for idx, q in enumerate(raw_queries, start=1):
        # Support song_human.json schema (ground_truth dict / null) and standard schema
        if "ground_truth" in q:
            gt = q["ground_truth"]
            if q.get("answerable") and isinstance(gt, dict):
                cids = [f"{gt['file_path']}:{gt['start_line']}-{gt['end_line']}"]
            else:
                cids = []
        else:
            cids = list(q.get("correct_chunk_ids", []))

        item_id = q.get("id") or f"{stem}-{'A' if cids else 'U'}{idx:02d}"
        items.append(
            {
                "id": item_id,
                "index": idx,
                "question": q["question"],
                "answerable": bool(cids),
                "persona": q.get("persona"),
                "category": q.get("category"),
                "correct_chunk_ids": cids,
                "expected_answer_summary": q.get("expected_answer_summary", ""),
            }
        )
    return items


def _to_run_result(item: dict[str, Any], chunk_ids: list[str]) -> RunResult:
    return RunResult(
        test_case=TestCase(
            question=item["question"],
            correct_chunk_ids=item["correct_chunk_ids"],
            expected_answer_summary=item["expected_answer_summary"],
        ),
        retrieved_chunk_ids=chunk_ids,
        answer_text="",
        citations=[],
        retrieval_latency_ms=0.0,
        generation_latency_ms=0.0,
    )


def verify_zero_non_gated_diffs(
    items: list[dict[str, Any]],
    baseline_ids: list[list[str]],
    gated_ids: list[list[str]],
    top_cosines: list[float | None],
    threshold: float,
) -> list[dict[str, Any]]:
    """Assert that every query passing the gate produces identical results to None."""
    diffs = []
    for item, base, gated, score in zip(items, baseline_ids, gated_ids, top_cosines):
        if score is not None and score >= threshold:
            if base != gated:
                diffs.append(
                    {
                        "id": item["id"],
                        "top_cosine": score,
                        "baseline": base,
                        "gated": gated,
                    }
                )
    return diffs


def _summarize(scores: list[float]) -> dict[str, float] | None:
    if not scores:
        return None
    return {
        "count": len(scores),
        "min": round(min(scores), 4),
        "median": round(statistics.median(scores), 4),
        "mean": round(statistics.mean(scores), 4),
        "max": round(max(scores), 4),
    }


def _git_sha(path: str) -> str:
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def _extract_lsp_references(workspace_dir: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    extractor = os.path.join(os.path.dirname(__file__), "lsp_extractor.js")
    payload = {
        "workspace_dir": os.path.abspath(workspace_dir),
        "queries": [
            {
                "id": item["id"],
                "symbols": extract_query_identifiers(item["question"]),
            }
            for item in items
        ],
    }
    proc = subprocess.run(
        ["node", extractor],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _hit_top_k(chunk_ids: list[str], correct_ids: list[str], k: int = 5) -> bool:
    return any(_chunk_matches(r, c) for r in chunk_ids[:k] for c in correct_ids)


def _compute_splits(items: list[dict[str, Any]], results_by_id: dict[str, RunResult]) -> dict[str, dict[str, float]]:
    all_res = [results_by_id[it["id"]] for it in items]
    out: dict[str, dict[str, float]] = {"overall": compute_arm_metrics(all_res)}
    personas = sorted({it["persona"] for it in items if it.get("persona")})
    for persona in personas:
        p_res = [results_by_id[it["id"]] for it in items if it.get("persona") == persona]
        out[persona] = compute_arm_metrics(p_res)
    return out


def _compare_dense_vs_hybrid(
    items: list[dict[str, Any]],
    dense_map: dict[str, list[str]],
    hybrid_map: dict[str, list[str]],
    k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    dense_hits_hybrid_misses = []
    hybrid_hits_dense_misses = []
    for it in items:
        if not it["answerable"]:
            continue
        d_ids = dense_map[it["id"]]
        h_ids = hybrid_map[it["id"]]
        d_hit = _hit_top_k(d_ids, it["correct_chunk_ids"], k)
        h_hit = _hit_top_k(h_ids, it["correct_chunk_ids"], k)
        entry = {
            "id": it["id"],
            "question": it["question"],
            "correct_chunk_ids": it["correct_chunk_ids"],
            "dense_top_k": d_ids[:k],
            "hybrid_top_k": h_ids[:k],
        }
        if d_hit and not h_hit:
            dense_hits_hybrid_misses.append(entry)
        elif h_hit and not d_hit:
            hybrid_hits_dense_misses.append(entry)
    return {
        "dense_hits_hybrid_misses": dense_hits_hybrid_misses,
        "hybrid_hits_dense_misses": hybrid_hits_dense_misses,
    }


def _evaluate_dataset_on_index(
    dataset_name: str,
    benchmark_path: str,
    workspace_dir: str,
    chroma_dir: str,
    chunker_label: str,
    gate_thresholds: list[float],
    lsp_primary_gate: float,
    top_k: int = 5,
) -> dict[str, Any]:
    import config
    import ingestion.embedder as embedder
    import retrieval.hybrid_search as hs

    os.chdir(BACKEND_DIR)

    # Reset Chroma & BM25 cache for this index
    config.CHROMA_PERSIST_DIR = chroma_dir
    hs._chroma_client = None
    hs._collection = None
    hs.invalidate_bm25_cache()

    # Cache query embeddings in-process (exact same model & math; avoids re-embedding identical queries)
    _orig_embed_query = hs.embed_query
    _vec_cache: dict[str, list[float]] = {}

    def _cached_embed_query(q: str) -> list[float]:
        if q not in _vec_cache:
            _vec_cache[q] = _orig_embed_query(q)
        return _vec_cache[q]

    hs.embed_query = _cached_embed_query

    try:
        data = json.load(open(benchmark_path, encoding="utf-8"))
        items = normalize_benchmark_items(data, benchmark_path)

        # Validate ground-truth coordinates against actual workspace files
        norm_for_val = [
            {"question": it["question"], "correct_chunk_ids": it["correct_chunk_ids"]}
            for it in items
        ]
        _validate_benchmark_queries(norm_for_val, workspace_dir)

        col = hs._get_collection()
        all_docs = col.get(include=["metadatas"])
        metas = all_docs["metadatas"]
        chunk_count = col.count()
        files_count = len({m["file_path"] for m in metas})
        dups = find_duplicate_chunk_coords(all_docs["ids"], metas)
        chunk_methods = dict(collections.Counter(m.get("chunk_method") for m in metas))

        # ── PHASE 1: Retrieval Arm & Persona Breakdown ────────────────────
        config.MIN_VECTOR_COSINE = None
        arm_specs = [
            ("bm25", 1.0, 1.0),
            ("dense", 1.0, 1.0),
            ("hybrid_50_50", 1.0, 1.0),
            ("hybrid_70_30", 0.7, 0.3),
        ]
        phase1_ids: dict[str, dict[str, list[str]]] = {name: {} for name, _, _ in arm_specs}
        phase1_results: dict[str, dict[str, RunResult]] = {name: {} for name, _, _ in arm_specs}
        top_cosine_map: dict[str, float | None] = {}
        top_dense_id_map: dict[str, str | None] = {}

        for it in items:
            q = it["question"]
            qid = it["id"]

            bm25_c = hs._bm25_search(q, top_k=top_k)
            dense_c = hs._vector_search(q, top_k=top_k)
            top_cosine_map[qid] = float(dense_c[0].score) if dense_c else None
            top_dense_id_map[qid] = _chunk_to_id(dense_c[0]) if dense_c else None

            config.VECTOR_WEIGHT, config.BM25_WEIGHT = 1.0, 1.0
            hyb50_c = hs.retrieve(q, top_k=top_k)

            # Weight override for 70/30 (Dense=0.7, BM25=0.3) via _rrf_merge directly
            # Note: hs._rrf_merge binds default arg values at import time, so pass explicitly!
            bm25_fetch = hs._bm25_search(q, top_k=top_k * 2)
            dense_fetch = hs._vector_search(q, top_k=top_k * 2)
            hyb70_c = hs._rrf_merge(
                dense_fetch,
                bm25_fetch,
                k=config.RRF_K,
                vector_weight=0.7,
                bm25_weight=0.3,
            )[:top_k]

            for name, chs in (
                ("bm25", bm25_c),
                ("dense", dense_c),
                ("hybrid_50_50", hyb50_c),
                ("hybrid_70_30", hyb70_c),
            ):
                ids = [_chunk_to_id(c) for c in chs]
                phase1_ids[name][qid] = ids
                phase1_results[name][qid] = _to_run_result(it, ids)

        phase1_metrics = {
            name: _compute_splits(items, res_map)
            for name, res_map in phase1_results.items()
        }
        phase1_diffs = {
            "hybrid_50_50_vs_dense": _compare_dense_vs_hybrid(items, phase1_ids["dense"], phase1_ids["hybrid_50_50"], top_k),
            "hybrid_70_30_vs_dense": _compare_dense_vs_hybrid(items, phase1_ids["dense"], phase1_ids["hybrid_70_30"], top_k),
        }

        # ── PHASE 2: Zero-Shot Pre-RRF Cosine Gate Transfer ───────────────
        config.VECTOR_WEIGHT, config.BM25_WEIGHT = 1.0, 1.0
        base_hybrid_list = [phase1_ids["hybrid_50_50"][it["id"]] for it in items]
        top_cos_list = [top_cosine_map[it["id"]] for it in items]
        ans_scores = [top_cosine_map[it["id"]] for it in items if it["answerable"] and top_cosine_map[it["id"]] is not None]
        unans_scores = [top_cosine_map[it["id"]] for it in items if not it["answerable"] and top_cosine_map[it["id"]] is not None]

        phase2_gates: dict[str, Any] = {}
        for thr in gate_thresholds:
            config.MIN_VECTOR_COSINE = thr
            gated_ids_list: list[list[str]] = []
            gated_res_list: list[RunResult] = []
            false_rejected_ans = []
            non_rejected_unans = []
            unans_rej_count = 0

            for it in items:
                qid = it["id"]
                score = top_cosine_map[qid]
                chunks = hs.retrieve(it["question"], top_k=top_k)
                ids = [_chunk_to_id(c) for c in chunks]
                gated_ids_list.append(ids)
                gated_res_list.append(_to_run_result(it, ids))
                was_gated = len(ids) == 0

                if it["answerable"] and was_gated:
                    false_rejected_ans.append(
                        {"id": qid, "top_cosine": round(score, 4) if score is not None else None, "question": it["question"]}
                    )
                elif not it["answerable"]:
                    if was_gated:
                        unans_rej_count += 1
                    else:
                        non_rejected_unans.append(
                            {
                                "id": qid,
                                "top_cosine": round(score, 4) if score is not None else None,
                                "top_dense_id": top_dense_id_map[qid],
                                "question": it["question"],
                            }
                        )

            non_gated_diffs = verify_zero_non_gated_diffs(
                items, base_hybrid_list, gated_ids_list, top_cos_list, thr
            )
            n_ans = len(ans_scores)
            n_unans = len(unans_scores)
            phase2_gates[f"{thr:.2f}"] = {
                "threshold": thr,
                "non_gated_diffs_count": len(non_gated_diffs),
                "non_gated_diffs": non_gated_diffs,
                "unans_rejected": unans_rej_count,
                "unans_total": n_unans,
                "unans_rejected_pct": round(100.0 * unans_rej_count / n_unans, 2) if n_unans else 0.0,
                "ans_falsely_rejected": len(false_rejected_ans),
                "ans_total": n_ans,
                "ans_falsely_rejected_pct": round(100.0 * len(false_rejected_ans) / n_ans, 2) if n_ans else 0.0,
                "recall_at_1": round(recall_at_k(gated_res_list, 1), 4),
                "recall_at_5": round(recall_at_k(gated_res_list, 5), 4),
                "mrr": round(mean_reciprocal_rank(gated_res_list, 5), 4),
                "falsely_rejected_answerable": false_rejected_ans,
                "non_rejected_unanswerable": non_rejected_unans,
            }

        # ── PHASE 3: Leak-Free Trigger Source A LSP 2x2 Matrix ────────────
        lsp_data = _extract_lsp_references(workspace_dir, items)
        phase3_modes: dict[str, Any] = {}

        for mode_name in ("any_ident", "symbol_query"):
            mode_out: dict[str, Any] = {}
            per_query_lsp_meta = []
            non_empty_hits = 0

            for gate_label, gate_val in (("none", None), (f"{lsp_primary_gate:.2f}", lsp_primary_gate)):
                config.MIN_VECTOR_COSINE = gate_val
                off_res: list[RunResult] = []
                on_res: list[RunResult] = []
                rescued_ans: list[dict[str, Any]] = []
                leaked_unans: list[dict[str, Any]] = []
                lsp_hit_count = 0

                for it in items:
                    qid = it["id"]
                    q_lsp = lsp_data["results"][qid]
                    syms = extract_query_identifiers(it["question"])
                    sq_match = is_symbol_query(it["question"])
                    triggered = bool(syms) if mode_name == "any_ident" else (sq_match and bool(syms))
                    refs = q_lsp["references"] if triggered else []
                    # Anti-leakage invariant: no active_file passed (Trigger Source B skipped)
                    lsp_chunks = hs._fetch_lsp_chunks(refs) if refs else []
                    if lsp_chunks:
                        lsp_hit_count += 1

                    c_off = hs.retrieve(it["question"], top_k=top_k, active_file=None, lsp_references=None)
                    c_on = hs.retrieve(it["question"], top_k=top_k, active_file=None, lsp_references=refs or None)
                    ids_off = [_chunk_to_id(c) for c in c_off]
                    ids_on = [_chunk_to_id(c) for c in c_on]
                    off_res.append(_to_run_result(it, ids_off))
                    on_res.append(_to_run_result(it, ids_on))

                    score = top_cosine_map[qid]
                    below_gate = gate_val is not None and (score is None or score < gate_val)
                    bypassed_gate = below_gate and bool(c_on)

                    if bypassed_gate:
                        rec = {
                            "id": qid,
                            "top_cosine": round(score, 4) if score is not None else None,
                            "resolved_symbols": q_lsp["resolved_symbols"],
                            "n_refs": len(refs),
                            "n_lsp_chunks": len(lsp_chunks),
                            "on_ids": ids_on,
                            "hit_correct": _hit_top_k(ids_on, it["correct_chunk_ids"], top_k) if it["answerable"] else None,
                            "question": it["question"],
                        }
                        if it["answerable"]:
                            rescued_ans.append(rec)
                        else:
                            leaked_unans.append(rec)

                    if gate_label == "none":
                        per_query_lsp_meta.append(
                            {
                                "id": qid,
                                "answerable": it["answerable"],
                                "extracted_symbols": syms,
                                "is_symbol_query": sq_match,
                                "triggered": triggered,
                                "resolved_symbols": q_lsp["resolved_symbols"],
                                "n_refs": len(refs),
                                "n_lsp_chunks": len(lsp_chunks),
                            }
                        )

                if gate_label == "none":
                    non_empty_hits = lsp_hit_count

                m_off = compute_arm_metrics(off_res)
                m_on = compute_arm_metrics(on_res)
                mode_out[f"gate_{gate_label}"] = {
                    "gate": gate_val,
                    "lsp_off": m_off,
                    "lsp_on": m_on,
                    "delta_r1": round(m_on["recall_at_1"] - m_off["recall_at_1"], 4),
                    "delta_r5": round(m_on["recall_at_5"] - m_off["recall_at_5"], 4),
                    "delta_mrr": round(m_on["mrr"] - m_off["mrr"], 4),
                    "lsp_rescued_answerable": rescued_ans,
                    "lsp_leaked_unanswerable": leaked_unans,
                }

            phase3_modes[mode_name] = {
                "pct_queries_with_lsp_hits": round(100.0 * non_empty_hits / len(items), 2) if items else 0.0,
                "queries_with_lsp_hits": non_empty_hits,
                "total_queries": len(items),
                "results": mode_out,
                "per_query": per_query_lsp_meta,
            }

        # Reset runtime config overrides cleanly
        config.MIN_VECTOR_COSINE = None
        config.VECTOR_WEIGHT = 1.0
        config.BM25_WEIGHT = 1.0

        return {
            "dataset": dataset_name,
            "benchmark_file": benchmark_path,
            "workspace_dir": workspace_dir,
            "chunker_label": chunker_label,
            "chroma_dir": chroma_dir,
            "files_count": files_count,
            "chunk_count": chunk_count,
            "duplicate_count": len(dups),
            "chunk_methods": chunk_methods,
            "n_cases": len(items),
            "n_answerable": len(ans_scores),
            "n_unanswerable": len(unans_scores),
            "ts_version": lsp_data["ts_version"],
            "lsp_indexed_files": lsp_data["indexed_files"],
            "phase1": {
                "metrics": phase1_metrics,
                "dense_vs_hybrid_diffs": phase1_diffs,
            },
            "phase2": {
                "cosine_summary": {
                    "answerable": _summarize(ans_scores),
                    "unanswerable": _summarize(unans_scores),
                },
                "gates": phase2_gates,
            },
            "phase3": {
                "primary_gate": lsp_primary_gate,
                "modes": phase3_modes,
            },
        }
    finally:
        hs.embed_query = _orig_embed_query
        config.MIN_VECTOR_COSINE = None
        config.VECTOR_WEIGHT = 1.0
        config.BM25_WEIGHT = 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 Phases 1-3 retrieval evaluation.")
    parser.add_argument(
        "--include-song-human",
        action="store_true",
        help="Include eval/benchmark_data/song_human.json (validated before running).",
    )
    parser.add_argument(
        "--only-dataset",
        choices=["song_dev", "song_human", "zustand_test"],
        default=None,
        help="Optionally run only one dataset (e.g. to append song_human later).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Retrieval cutoff k (default: 5).",
    )
    args = parser.parse_args()

    os.chdir(BACKEND_DIR)

    datasets = [
        (
            "song_dev",
            "eval/benchmark_data/song_dev.json",
            "eval/benchmark_data/repos/song_clean_pinned",
            ".chroma_song_ast_s1",
            ".chroma_song_clean_s1",
        ),
        (
            "zustand_test",
            "eval/benchmark_data/zustand_test.json",
            "eval/benchmark_data/repos/zustand_v511/src",
            ".chroma_zustand_ast_v511",
            ".chroma_zustand_v511",
        ),
    ]

    song_human_path = "eval/benchmark_data/song_human.json"
    if args.include_song_human or args.only_dataset == "song_human":
        if not os.path.exists(song_human_path):
            raise FileNotFoundError(f"Missing {song_human_path}")
        from eval.validate_song_human import _load_chroma_ranges, validate_song_human

        sh_data = json.load(open(song_human_path, encoding="utf-8"))
        sd_data = json.load(open("eval/benchmark_data/song_dev.json", encoding="utf-8"))
        val = validate_song_human(
            sh_data,
            dev_questions=[q["question"] for q in sd_data["queries"]],
            chroma_ranges=_load_chroma_ranges(".chroma_song_ast_s1"),
        )
        if not val["valid"]:
            raise ValueError(f"song_human.json failed validation: {val['errors']}")
        datasets.insert(
            1,
            (
                "song_human",
                song_human_path,
                "eval/benchmark_data/repos/song_clean_pinned",
                ".chroma_song_ast_s1",
                ".chroma_song_clean_s1",
            ),
        )

    if args.only_dataset:
        datasets = [d for d in datasets if d[0] == args.only_dataset]

    all_runs: dict[str, Any] = {}
    for ds_name, bm_path, ws_dir, ast_dir, fb_dir in datasets:
        print(f"\n=== Running {ds_name} on AST ({ast_dir}) ===", flush=True)
        ast_out = _evaluate_dataset_on_index(
            dataset_name=ds_name,
            benchmark_path=bm_path,
            workspace_dir=ws_dir,
            chroma_dir=ast_dir,
            chunker_label="ast",
            gate_thresholds=[0.51, 0.47],
            lsp_primary_gate=0.51,
            top_k=args.top_k,
        )
        print(f"=== Running {ds_name} on Line-Fallback ({fb_dir}) ===", flush=True)
        fb_out = _evaluate_dataset_on_index(
            dataset_name=ds_name,
            benchmark_path=bm_path,
            workspace_dir=ws_dir,
            chroma_dir=fb_dir,
            chunker_label="line_fallback",
            gate_thresholds=[0.47],
            lsp_primary_gate=0.47,
            top_k=args.top_k,
        )
        all_runs[ds_name] = {"ast": ast_out, "line_fallback": fb_out}

    date_str = datetime.now().strftime("%Y%m%d")
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "codebase_assistant_sha": _git_sha(REPO_ROOT),
        "target_repo_commits": _PINNED_COMMITS,
        "retrieval_config": {
            "top_k": args.top_k,
            "rrf_k": 60,
            "arms": {
                "bm25": "BM25Okapi + code-aware tokenize()",
                "dense": "jinaai/jina-embeddings-v2-base-code",
                "hybrid_50_50": {"vector_weight": 1.0, "bm25_weight": 1.0},
                "hybrid_70_30": {"vector_weight": 0.7, "bm25_weight": 0.3},
            },
            "frozen_gates": {"ast": 0.51, "ast_cross_chunker_check": 0.47, "line_fallback": 0.47},
            "lsp_protocol": "Trigger Source A only (query-text identifiers via ts.LanguageService); Trigger Source B disabled",
        },
        "datasets": all_runs,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = f"_{args.only_dataset}" if args.only_dataset else ""
    out_path = os.path.join(RESULTS_DIR, f"track1_phases1_3{suffix}_{date_str}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved Track 1 Phases 1-3 report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
