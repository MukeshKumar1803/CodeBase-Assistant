"""
Phase 5 Eval Runner — drives the live backend (/reindex + /query) to produce
RunResult objects for the eval harness metrics.

Usage:
    python -m eval.eval_runner --workspace <path> --benchmark <path_to_benchmark.json>
    python -m eval.eval_runner --workspace <path> --benchmark <path> --skip-reindex
    python -m eval.eval_runner --workspace <path> --benchmark <path> --force-reindex

Requires the backend to be running:
    MOCK_MODE=false uvicorn main:app --port 8000
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

# Allow running from backend/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.harness import TestCase, RunResult, _parse_chunk_id, run_report

BASE_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _count_file_lines(file_path: str, cache: dict[str, int]) -> int:
    """Return the 1-indexed line count of a file, caching per path."""
    if file_path not in cache:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            cache[file_path] = sum(1 for _ in f)
    return cache[file_path]


def _validate_benchmark_queries(queries: list[dict], workspace_path: str | None) -> None:
    """Validate every ground-truth chunk ID across all queries, raising one ValueError with all errors."""
    workspace_abs = os.path.abspath(workspace_path) if workspace_path is not None else None
    line_count_cache: dict[str, int] = {}
    errors: list[str] = []

    for idx, q in enumerate(queries, 1):
        question = q.get("question", "")
        for chunk_id in q.get("correct_chunk_ids", []):
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                errors.append(f"query #{idx} ({question!r}): {chunk_id!r} — empty or non-string ground-truth ID")
                continue

            try:
                file_part, line_range = _parse_chunk_id(chunk_id, strict=True)
            except ValueError as e:
                errors.append(f"query #{idx} ({question!r}): {chunk_id!r} — {e}")
                continue

            if workspace_abs is None:
                continue

            if os.path.isabs(file_part):
                errors.append(f"query #{idx} ({question!r}): {chunk_id!r} — file path must be workspace-relative")
                continue

            full_path = os.path.abspath(os.path.join(workspace_abs, file_part))
            try:
                in_workspace = os.path.commonpath([workspace_abs, full_path]) == workspace_abs
            except ValueError:
                in_workspace = False

            if not in_workspace:
                errors.append(f"query #{idx} ({question!r}): {chunk_id!r} — file path escapes workspace")
                continue

            if not os.path.isfile(full_path):
                errors.append(f"query #{idx} ({question!r}): {chunk_id!r} — file does not exist in workspace: {file_part}")
                continue

            if line_range is not None:
                line_count = _count_file_lines(full_path, line_count_cache)
                if line_range[1] > line_count:
                    errors.append(
                        f"query #{idx} ({question!r}): {chunk_id!r} — end line {line_range[1]} "
                        f"exceeds file length {line_count} in {file_part}"
                    )

    if errors:
        raise ValueError(
            "Invalid benchmark ground-truth IDs:\n"
            + "\n".join(f"  - {err}" for err in errors)
        )


def load_benchmark(benchmark_path: str, workspace_path: str | None = None) -> list[TestCase]:
    """Load and validate benchmark questions from a JSON file."""
    with open(benchmark_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    queries = data["queries"]
    _validate_benchmark_queries(queries, workspace_path)

    cases = []
    for q in queries:
        cases.append(TestCase(
            question=q["question"],
            correct_chunk_ids=q.get("correct_chunk_ids", []),
            expected_answer_summary=q.get("expected_answer_summary", ""),
        ))
    return cases


def check_existing_index(workspace_path: str) -> dict | None:
    """Check /health to see if the workspace is already indexed.

    Returns the health data if workspace is indexed with chunks > 0,
    None otherwise.
    """
    try:
        resp = httpx.get(f"{BASE_URL}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            indexed_ws = data.get("indexed_workspace", "")
            chunk_count = data.get("chunk_count", 0)
            # Normalize paths for comparison (Windows backslash vs forward slash)
            if indexed_ws and chunk_count > 0:
                norm_indexed = os.path.normpath(indexed_ws).lower()
                norm_target = os.path.normpath(workspace_path).lower()
                if norm_indexed == norm_target:
                    return {"chunk_count": chunk_count, "indexed_workspace": indexed_ws}
    except Exception:
        pass
    return None


def reindex_workspace(workspace_path: str) -> dict:
    """Call /reindex and return the result."""
    print(f"\n[Reindex] Indexing workspace: {workspace_path}")
    start = time.time()
    resp = httpx.post(
        f"{BASE_URL}/reindex",
        json={"workspace_path": workspace_path},
        timeout=300,
    )
    resp.raise_for_status()
    elapsed = time.time() - start
    result = resp.json()
    print(f"  ✓ {result.get('files_indexed', 0)} files, "
          f"{result.get('chunks_created', 0)} chunks in {elapsed:.1f}s")
    return result


def run_query(question: str, session_id: str, workspace_path: str) -> dict:
    """
    Call /query via SSE stream, collecting:
    - answer tokens
    - citations
    - timing split (retrieval = time to first token, generation = rest)
    """
    result = {
        "tokens": [],
        "citations": [],
        "events": [],
        "retrieval_latency_ms": 0,
        "generation_latency_ms": 0,
        "error": None,
        "no_match": False,
    }

    start_time = time.time()
    first_token_time = None

    try:
        with httpx.stream(
            "POST",
            f"{BASE_URL}/query",
            json={"session_id": session_id, "question": question, "workspace_path": workspace_path},
            timeout=180,
        ) as resp:
            if resp.status_code != 200:
                result["error"] = f"HTTP {resp.status_code}"
                return result

            buffer = ""
            for chunk in resp.iter_text():
                # Normalize \r\n → \n (sse_starlette sends \r\n on Windows)
                buffer += chunk.replace("\r\n", "\n")
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    for line in frame.split("\n"):
                        if line.startswith("data:"):
                            json_str = line[len("data:"):].strip()
                            try:
                                event = json.loads(json_str)
                                result["events"].append(event)
                                event_type = event.get("type")

                                if event_type == "token":
                                    if first_token_time is None:
                                        first_token_time = time.time()
                                    result["tokens"].append(event.get("content", ""))

                                elif event_type == "citations":
                                    result["citations"] = event.get("citations", [])

                                elif event_type == "no_match":
                                    result["no_match"] = True

                                elif event_type == "error":
                                    result["error"] = event.get("message", "Unknown error")

                            except json.JSONDecodeError:
                                pass

    except httpx.ConnectError:
        result["error"] = f"Cannot connect to backend at {BASE_URL}"
    except httpx.ReadTimeout:
        result["error"] = "Query timed out (180s)"
    except Exception as e:
        result["error"] = str(e)

    end_time = time.time()

    # Split timing: retrieval = start → first token, generation = first token → end
    if first_token_time:
        result["retrieval_latency_ms"] = (first_token_time - start_time) * 1000
        result["generation_latency_ms"] = (end_time - first_token_time) * 1000
    else:
        # No tokens received (no_match or error) — all time is retrieval
        result["retrieval_latency_ms"] = (end_time - start_time) * 1000
        result["generation_latency_ms"] = 0

    return result


def build_chunk_id(citation: dict) -> str:
    """Build a chunk ID from a citation, matching the format used in benchmarks."""
    return f"{citation['file']}:{citation['start_line']}-{citation['end_line']}"


def run_evaluation(
    workspace_path: str,
    benchmark_path: str,
    repo_name: str | None = None,
    force_reindex: bool = False,
    skip_reindex: bool = False,
) -> dict:
    """Run a full evaluation: reindex → query all benchmark questions → compute metrics."""
    workspace = os.path.abspath(workspace_path)
    benchmark = load_benchmark(benchmark_path, workspace)
    name = repo_name or Path(workspace).name

    print(f"\n{'=' * 60}")
    print(f"  Evaluating: {name}")
    print(f"  Workspace: {workspace}")
    print(f"  Benchmark: {benchmark_path} ({len(benchmark)} questions)")
    print(f"{'=' * 60}")

    # Step 1: Reindex (smart — skip if already indexed unless forced)
    reindex_result = {"files_indexed": 0, "chunks_created": 0, "duration_ms": 0}

    if skip_reindex:
        existing = check_existing_index(workspace)
        if existing:
            print(f"\n[Reindex] Skipped (--skip-reindex). "
                  f"Using existing index: {existing['chunk_count']} chunks")
            reindex_result["chunks_created"] = existing["chunk_count"]
        else:
            print(f"\n[Reindex] --skip-reindex specified but no existing index found. Reindexing...")
            reindex_result = reindex_workspace(workspace)
    elif not force_reindex:
        existing = check_existing_index(workspace)
        if existing:
            print(f"\n[Reindex] Workspace already indexed ({existing['chunk_count']} chunks). "
                  f"Skipping. Use --force-reindex to re-index.")
            reindex_result["chunks_created"] = existing["chunk_count"]
        else:
            reindex_result = reindex_workspace(workspace)
    else:
        reindex_result = reindex_workspace(workspace)

    # Step 2: Run each benchmark question
    results: list[RunResult] = []
    session_id = f"eval-{name}-{int(time.time())}"

    for i, case in enumerate(benchmark, 1):
        q_label = case.question[:60]
        print(f"\n[{i}/{len(benchmark)}] {q_label}...")

        query_result = run_query(case.question, session_id, workspace)

        if query_result["error"]:
            print(f"  ✗ Error: {query_result['error']}")
        elif query_result["no_match"]:
            print(f"  → No match (FR10 path)")
        else:
            n_tokens = len(query_result["tokens"])
            n_citations = len(query_result["citations"])
            print(f"  ✓ {n_tokens} tokens, {n_citations} citations "
                  f"({query_result['retrieval_latency_ms']:.0f}ms retrieval, "
                  f"{query_result['generation_latency_ms']:.0f}ms generation)")

        # Convert citations to chunk IDs for harness comparison
        retrieved_ids = [build_chunk_id(c) for c in query_result["citations"]]

        results.append(RunResult(
            test_case=case,
            retrieved_chunk_ids=retrieved_ids,
            answer_text="".join(query_result["tokens"]),
            citations=query_result["citations"],
            retrieval_latency_ms=query_result["retrieval_latency_ms"],
            generation_latency_ms=query_result["generation_latency_ms"],
        ))

        # Use a fresh session for each question to avoid multi-turn effects in eval
        session_id = f"eval-{name}-{int(time.time())}-q{i}"

    # Step 3: Compute metrics
    report = run_report(results, k=5)
    report["repo"] = name
    report["workspace_path"] = workspace
    report["benchmark_file"] = benchmark_path
    report["timestamp"] = datetime.now(timezone.utc).isoformat()
    report["reindex"] = {
        "files_indexed": reindex_result.get("files_indexed", 0),
        "chunks_created": reindex_result.get("chunks_created", 0),
        "duration_ms": reindex_result.get("duration_ms", 0),
    }


    # Step 5: Print summary
    print(f"\n{'=' * 60}")
    print(f"  Results: {name}")
    print(f"{'=' * 60}")
    for key, value in report.items():
        if key not in ("repo", "workspace_path", "benchmark_file", "timestamp", "reindex"):
            print(f"  {key}: {value}")

    # Step 6: Save report
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(RESULTS_DIR, f"{name}_{timestamp}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved: {report_path}")

    # Also save per-question details for debugging
    details_path = os.path.join(RESULTS_DIR, f"{name}_{timestamp}_details.json")
    details = []
    for r in results:
        details.append({
            "question": r.test_case.question,
            "correct_chunk_ids": r.test_case.correct_chunk_ids,
            "retrieved_chunk_ids": r.retrieved_chunk_ids,
            "answer_text": r.answer_text[:500],  # truncate for readability
            "citations": r.citations,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "generation_latency_ms": r.generation_latency_ms,
        })
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print(f"  Details saved: {details_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 5 Eval Runner")
    parser.add_argument("--workspace", required=True, help="Path to JS/TS workspace")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark JSON")
    parser.add_argument("--name", default=None, help="Repo name (defaults to directory name)")
    reindex_group = parser.add_mutually_exclusive_group()
    reindex_group.add_argument("--force-reindex", action="store_true",
                               help="Force reindex even if workspace is already indexed")
    reindex_group.add_argument("--skip-reindex", action="store_true",
                               help="Skip reindex (use existing index or reindex only if missing)")
    args = parser.parse_args()

    try:
        run_evaluation(
            args.workspace, args.benchmark, args.name,
            force_reindex=args.force_reindex,
            skip_reindex=args.skip_reindex,
        )
    except KeyboardInterrupt:
        print("\n\n  ⚠ Interrupted by user (Ctrl+C). Partial results not saved.")
        sys.exit(1)


if __name__ == "__main__":
    main()
