"""Export the exact 90 deduplicated Phase 4-5 Ollama /api/chat prompts for Colab T4.

Uses CodeBase-Assistant's exact production prompt builder (`build_messages`),
SYSTEM_PROMPT, F4 repository map (`_generate_repo_map`), and Clean AST indexes
(.chroma_song_ast_s1, .chroma_zustand_ast_v511) with Hybrid RRF (50/50) and
frozen MIN_VECTOR_COSINE = 0.51.

Writes: backend/eval/results/phase4_5_prompts.json (gitignored)

Usage (from backend/):
    python -m eval.export_phase4_5_prompts
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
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

from eval.eval_runner import RESULTS_DIR
from eval.harness import _chunk_matches
from eval.retrieval_eval import _chunk_to_id
from eval.track1_retrieval_phases import (
    _extract_lsp_references,
    extract_query_identifiers,
    normalize_benchmark_items,
)

# Exact production abstention messages from api/routes.py:185 and generation/ollama_client.py:40
APP_NO_MATCH_MESSAGE = "Nothing relevant found in this codebase for that question."
LLM_ABSTENTION_PHRASE = "I could not find enough information in your codebase to answer this."

SONG_HUMAN_SUBTYPES = {
    "SH-EU-U01": "feature_adjacent/os_boundary",
    "SH-EU-U02": "feature_adjacent/os_boundary",
    "SH-EU-U03": "out_of_domain",
    "SH-EU-U04": "feature_adjacent/os_boundary",
    "SH-EU-U05": "out_of_domain",
    "SH-EU-A15": "feature_adjacent/os_boundary",
    "SH-DEV-U01": "wrong_stack",
    "SH-DEV-U02": "wrong_stack",
    "SH-DEV-U03": "feature_adjacent/os_boundary",
    "SH-DEV-U04": "out_of_domain",
    "SH-DEV-U05": "feature_adjacent/os_boundary",
}

TARGET_REPO_COMMITS = {
    "song_frontend": "1ee2943a3333229fe463a100502b959210a87f39",
    "song_backend": "9904a5446ff4fb7b43332928712a68e9a0cc1ee6",
    "zustand_tag": "v5.1.1",
    "zustand_sha": "599b8d288c51ce2b395bbeb27f2f6f53bef2fbc9",
}


def _git_sha(path: str) -> str:
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def _gt_in_top5(chunk_ids: list[str], correct_ids: list[str]) -> bool | None:
    if not correct_ids:
        return None
    return any(_chunk_matches(r, c) for r in chunk_ids[:5] for c in correct_ids)


def _setup_index(chroma_dir: str, workspace_dir: str) -> tuple[str, int]:
    import config
    import ingestion.indexer as indexer
    import retrieval.hybrid_search as hs
    from ingestion.chunker import walk_workspace

    config.CHROMA_PERSIST_DIR = chroma_dir
    config.VECTOR_WEIGHT = 1.0
    config.BM25_WEIGHT = 1.0
    hs._chroma_client = None
    hs._collection = None
    hs.invalidate_bm25_cache()

    files = walk_workspace(workspace_dir)
    repo_map = indexer._generate_repo_map(workspace_dir, files)
    chunk_count = hs._get_collection().count()
    return repo_map, chunk_count


def _build_entry(
    run_id: str,
    phase: str,
    dataset: str,
    persona_or_subtype: str,
    item: dict[str, Any],
    gate_config: str,
    lsp_enabled: bool,
    top_cosine: float | None,
    retrieval_latency_ms: float,
    chunks: list,
    repo_map: str,
    gated_out_at_051: bool | None = None,
    lsp_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from generation.ollama_client import _sessions, build_messages

    # Fresh single-turn session so prompts have zero cross-query memory bleed
    _sessions.clear()
    messages = build_messages(
        question=item["question"],
        chunks=chunks,
        session_id=run_id,
        repo_map=repo_map,
    )
    chunk_ids = [_chunk_to_id(c) for c in chunks]
    entry: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "dataset": dataset,
        "persona_or_subtype": persona_or_subtype,
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "ground_truth": item["correct_chunk_ids"],
        "gate_config": gate_config,
        "lsp_enabled": lsp_enabled,
        "top_cosine": round(top_cosine, 4) if top_cosine is not None else None,
        "retrieval_latency_ms": round(retrieval_latency_ms, 2),
        "retrieved_chunk_ids": chunk_ids,
        "gt_in_top5": _gt_in_top5(chunk_ids, item["correct_chunk_ids"]),
        "endpoint": "/api/chat",
        "ollama_payload": {
            "model": "qwen2.5-coder:3b",
            "messages": messages,
            "stream": False,
        },
    }
    if gated_out_at_051 is not None:
        entry["gated_out_at_051"] = gated_out_at_051
    if lsp_meta is not None:
        entry["lsp_meta"] = lsp_meta
    return entry


def main() -> None:
    os.chdir(BACKEND_DIR)

    import config
    import retrieval.hybrid_search as hs
    from generation.ollama_client import SYSTEM_PROMPT

    model_name = config.GENERATION_MODEL_DEFAULT
    frozen_gate = 0.51

    datasets_cfg = {
        "song_dev": (
            "eval/benchmark_data/song_dev.json",
            "eval/benchmark_data/repos/song_clean_pinned",
            ".chroma_song_ast_s1",
        ),
        "song_human": (
            "eval/benchmark_data/song_human.json",
            "eval/benchmark_data/repos/song_clean_pinned",
            ".chroma_song_ast_s1",
        ),
        "zustand_test": (
            "eval/benchmark_data/zustand_test.json",
            "eval/benchmark_data/repos/zustand_v511/src",
            ".chroma_zustand_ast_v511",
        ),
    }

    prompts: list[dict[str, Any]] = []
    phase5_gated_out: list[dict[str, Any]] = []
    index_stats: dict[str, Any] = {}
    lsp_cache_by_ws: dict[str, dict[str, Any]] = {}

    for ds_name, (bm_path, ws_dir, chroma_dir) in datasets_cfg.items():
        print(f"Preparing {ds_name} ({chroma_dir})...", flush=True)
        repo_map, chunk_count = _setup_index(chroma_dir, ws_dir)
        index_stats[ds_name] = {"chroma_dir": chroma_dir, "chunk_count": chunk_count, "duplicate_count": 0}

        data = json.load(open(bm_path, encoding="utf-8"))
        items = normalize_benchmark_items(data, bm_path)

        # Warm BM25 + embedding model once per dataset so retrieval_latency_ms reflects steady state
        _ = hs._get_bm25_index()
        _ = hs.embed_query("warmup")

        # ── Phase 4: All unanswerable queries (Gate = None, LSP = OFF) ────
        config.MIN_VECTOR_COSINE = None
        for it in items:
            if it["answerable"]:
                continue
            t0 = time.perf_counter()
            dense_top = hs._vector_search(it["question"], top_k=1)
            top_cos = float(dense_top[0].score) if dense_top else None
            # Measure actual retrieve() wall time
            t_ret = time.perf_counter()
            chunks = hs.retrieve(it["question"], top_k=5, active_file=None, lsp_references=None)
            ret_ms = (time.perf_counter() - t_ret) * 1000.0
            _ = t0

            gated_051 = top_cos is None or top_cos < frozen_gate
            subtype = SONG_HUMAN_SUBTYPES.get(it["id"], it.get("category") or "unanswerable")
            run_id = f"P4__{ds_name}__{it['id']}"
            prompts.append(
                _build_entry(
                    run_id=run_id,
                    phase="phase4_unanswerable",
                    dataset=ds_name,
                    persona_or_subtype=subtype,
                    item=it,
                    gate_config="none",
                    lsp_enabled=False,
                    top_cosine=top_cos,
                    retrieval_latency_ms=ret_ms,
                    chunks=chunks,
                    repo_map=repo_map,
                    gated_out_at_051=gated_051,
                )
            )

        # ── Phase 5: Answerable queries (Gate = 0.51, LSP = OFF) ──────────
        if ds_name in ("song_human", "zustand_test"):
            config.MIN_VECTOR_COSINE = frozen_gate
            for it in items:
                if not it["answerable"]:
                    continue
                dense_top = hs._vector_search(it["question"], top_k=1)
                top_cos = float(dense_top[0].score) if dense_top else None
                t_ret = time.perf_counter()
                chunks = hs.retrieve(it["question"], top_k=5, active_file=None, lsp_references=None)
                ret_ms = (time.perf_counter() - t_ret) * 1000.0
                persona = it.get("persona") or ds_name

                if not chunks:
                    phase5_gated_out.append(
                        {
                            "run_id": f"P5__{ds_name}__{it['id']}",
                            "dataset": ds_name,
                            "persona": persona,
                            "id": it["id"],
                            "question": it["question"],
                            "ground_truth": it["correct_chunk_ids"],
                            "top_cosine": round(top_cos, 4) if top_cos is not None else None,
                            "retrieval_latency_ms": round(ret_ms, 2),
                            "model_response": APP_NO_MATCH_MESSAGE,
                        }
                    )
                    continue

                run_id = f"P5__{ds_name}__{it['id']}"
                prompts.append(
                    _build_entry(
                        run_id=run_id,
                        phase="phase5_answerable",
                        dataset=ds_name,
                        persona_or_subtype=persona,
                        item=it,
                        gate_config="0.51",
                        lsp_enabled=False,
                        top_cosine=top_cos,
                        retrieval_latency_ms=ret_ms,
                        chunks=chunks,
                        repo_map=repo_map,
                    )
                )

        # ── Targeted 3-query LSP micro-check (any_ident, Gate = 0.51) ─────
        target_ids = {"song_human": {"SH-DEV-A05", "SH-DEV-A14"}, "zustand_test": {"Z-U07"}}.get(ds_name, set())
        if target_ids:
            target_items = [it for it in items if it["id"] in target_ids]
            lsp_res = _extract_lsp_references(ws_dir, target_items)
            lsp_cache_by_ws[ds_name] = lsp_res
            config.MIN_VECTOR_COSINE = frozen_gate

            for it in target_items:
                qid = it["id"]
                dense_top = hs._vector_search(it["question"], top_k=1)
                top_cos = float(dense_top[0].score) if dense_top else None
                syms = extract_query_identifiers(it["question"])
                refs = lsp_res["results"][qid]["references"]
                t_ret = time.perf_counter()
                chunks = hs.retrieve(it["question"], top_k=5, active_file=None, lsp_references=refs or None)
                ret_ms = (time.perf_counter() - t_ret) * 1000.0
                label = it.get("persona") or SONG_HUMAN_SUBTYPES.get(qid, it.get("category") or "lsp")
                run_id = f"LSP__{ds_name}__{qid}"
                prompts.append(
                    _build_entry(
                        run_id=run_id,
                        phase="phase3_lsp_microcheck",
                        dataset=ds_name,
                        persona_or_subtype=label,
                        item=it,
                        gate_config="0.51",
                        lsp_enabled=True,
                        top_cosine=top_cos,
                        retrieval_latency_ms=ret_ms,
                        chunks=chunks,
                        repo_map=repo_map,
                        lsp_meta={
                            "extracted_symbols": syms,
                            "resolved_symbols": lsp_res["results"][qid]["resolved_symbols"],
                            "n_refs": len(refs),
                            "bypassed_gate": bool(top_cos is None or top_cos < frozen_gate) and bool(chunks),
                        },
                    )
                )

    config.MIN_VECTOR_COSINE = None

    p4_count = sum(1 for e in prompts if e["phase"] == "phase4_unanswerable")
    p4_gated = sum(1 for e in prompts if e["phase"] == "phase4_unanswerable" and e.get("gated_out_at_051"))
    p5_count = sum(1 for e in prompts if e["phase"] == "phase5_answerable")
    lsp_count = sum(1 for e in prompts if e["phase"] == "phase3_lsp_microcheck")

    print(
        f"Counts: P4={p4_count} (gated@0.51={p4_gated}, non_gated={p4_count-p4_gated}), "
        f"P5={p5_count} (gated_out={len(phase5_gated_out)}), LSP={lsp_count}, TOTAL={len(prompts)}",
        flush=True,
    )
    assert p4_count == 43, f"Expected 43 Phase 4 queries, got {p4_count}"
    assert p4_gated == 24, f"Expected 24 gated-out Phase 4 queries at 0.51, got {p4_gated}"
    assert p5_count == 44, f"Expected 44 non-gated Phase 5 queries, got {p5_count}"
    assert len(phase5_gated_out) == 5, f"Expected 5 gated-out Phase 5 queries, got {len(phase5_gated_out)}"
    assert lsp_count == 3, f"Expected 3 LSP micro-check queries, got {lsp_count}"
    assert len(prompts) == 90, f"Expected 90 unique LLM calls, got {len(prompts)}"

    out_doc = {
        "schema_version": "1.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "codebase_assistant_sha": _git_sha(REPO_ROOT),
        "target_repo_commits": TARGET_REPO_COMMITS,
        "index_stats": index_stats,
        "retrieval_config": {
            "chunker": "clean_ast",
            "arm": "hybrid_rrf_50_50",
            "rrf_k": config.RRF_K,
            "vector_weight": 1.0,
            "bm25_weight": 1.0,
            "min_vector_cosine_frozen": frozen_gate,
            "top_k": 5,
            "lsp_microcheck_protocol": "Trigger Source A (any_ident via TypeScript 5.9.3 Language Service)",
        },
        "generation_config": {
            "endpoint": "/api/chat",
            "model": model_name,
            "production_ollama_options": {"num_gpu": 0},
            "colab_note": "Production sets options.num_gpu=0 for CPU-only; omitted in ollama_payload so Colab T4 GPU runs acceleration cleanly.",
            "temperature": "ollama_default",
            "num_ctx": "ollama_default",
            "num_predict": "ollama_default",
            "system_prompt_sha_note": "Exact SYSTEM_PROMPT from backend/generation/ollama_client.py:31-44",
            "system_prompt": SYSTEM_PROMPT,
        },
        "abstention_strings": {
            "app_no_match_message": APP_NO_MATCH_MESSAGE,
            "llm_exact_abstention_phrase": LLM_ABSTENTION_PHRASE,
        },
        "summary_counts": {
            "total_llm_calls": len(prompts),
            "phase4_unanswerable": p4_count,
            "phase4_gated_out_at_051": p4_gated,
            "phase4_non_gated_at_051": p4_count - p4_gated,
            "phase5_non_gated_answerable": p5_count,
            "phase5_gated_out_answerable": len(phase5_gated_out),
            "phase3_lsp_microcheck": lsp_count,
        },
        "phase5_gated_out_answerable": phase5_gated_out,
        "prompts": prompts,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "phase4_5_prompts.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
