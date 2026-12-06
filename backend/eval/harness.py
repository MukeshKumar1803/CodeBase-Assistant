"""
Person 4 starting point — build this FIRST, per TASK_BREAKDOWN.md ("Person 4's
evaluation harness work starts before the pipeline exists").

Structure follows TESTING_EVALUATION_PLAN.md's metric list exactly. Each
metric function takes plain data (not live API calls) so it can be unit
tested against fixtures before /query exists for real, and reused unchanged
across Phase A/B/C.

A starting synthetic test set belongs in eval/benchmark_data/ — the format
below (question + correct_chunk_ids, correct_chunk_ids: [] for the
deliberately-unanswerable ones) matches what the Pre-Phase-A benchmark run
already used (see ARCHITECTURE.md §6), so existing benchmark data can be
reused/extended rather than rebuilt from scratch.

Phase 5 additions:
  - citation_accuracy(): verifies cited file+line ranges contain real code
  - answer_relevance(): Ollama-as-judge (7b model) with a fixed 1-5 rubric
"""

import json
import os
import re
import logging
from dataclasses import dataclass, field

try:
    import httpx
except ImportError:
    httpx = None  # graceful fallback for unit tests that don't need httpx

logger = logging.getLogger(__name__)


@dataclass
class TestCase:
    __test__ = False  # Prevent pytest from collecting this as a test class
    question: str
    correct_chunk_ids: list[str]  # [] means "no correct answer exists" (tests FR10)
    expected_answer_summary: str = ""  # for answer-relevance rubric scoring, not exact match


@dataclass
class RunResult:
    test_case: TestCase
    retrieved_chunk_ids: list[str]
    answer_text: str
    citations: list[dict]
    retrieval_latency_ms: float
    generation_latency_ms: float


def _chunk_matches(retrieved_id: str, correct_id: str) -> bool:
    """Flexible matching: supports both exact chunk IDs and file-level IDs.

    If correct_id contains ':', do exact match (e.g., "src/react.ts:42-58").
    If correct_id is file-path only (e.g., "src/react.ts"), match any chunk
    from that file — this is the format used in benchmark JSONs.
    """
    if ":" in correct_id:
        return retrieved_id == correct_id
    # File-level match: check if the retrieved chunk's file matches
    retrieved_file = retrieved_id.split(":")[0] if ":" in retrieved_id else retrieved_id
    return retrieved_file == correct_id


# --- Metrics, per TESTING_EVALUATION_PLAN.md "Eval Harness" section --------

def recall_at_k(results: list[RunResult], k: int) -> float:
    """Fraction of answerable queries where a correct chunk appeared in top-k.
    Deliberately-unanswerable queries (correct_chunk_ids == []) are excluded
    here, not scored as automatic misses — see false_match_rate() for those.
    Caveat learned the hard way in the Pre-Phase-A run: don't let unanswerable
    queries silently cap this metric's ceiling below 1.0 without knowing why.
    """
    answerable = [r for r in results if r.test_case.correct_chunk_ids]
    if not answerable:
        return 0.0
    hits = sum(
        1 for r in answerable
        if any(
            _chunk_matches(ret_id, correct_id)
            for ret_id in r.retrieved_chunk_ids[:k]
            for correct_id in r.test_case.correct_chunk_ids
        )
    )
    return hits / len(answerable)


def retrieval_precision(results: list[RunResult], k: int) -> float:
    """Of the top-k retrieved, how much was actually relevant, averaged across queries."""
    answerable = [r for r in results if r.test_case.correct_chunk_ids]
    if not answerable:
        return 0.0
    precisions = []
    for r in answerable:
        top_k = r.retrieved_chunk_ids[:k]
        if not top_k:
            precisions.append(0.0)
            continue
        relevant = sum(
            1 for ret_id in top_k
            if any(_chunk_matches(ret_id, cid) for cid in r.test_case.correct_chunk_ids)
        )
        precisions.append(relevant / len(top_k))
    return sum(precisions) / len(precisions)


def false_match_rate(results: list[RunResult]) -> float:
    """For unanswerable queries (correct_chunk_ids == []), how often the
    system returned something anyway instead of a no-match response.
    This is the metric the Pre-Phase-A run flagged as missing — it's what
    should drive the FR10 similarity threshold once real score data exists.
    """
    unanswerable = [r for r in results if not r.test_case.correct_chunk_ids]
    if not unanswerable:
        return 0.0
    false_matches = sum(1 for r in unanswerable if r.retrieved_chunk_ids)
    return false_matches / len(unanswerable)


def citation_accuracy(results: list[RunResult], workspace_path: str = "") -> float:
    """Does the cited file/line range actually contain relevant code?

    Phase 5 implementation: Two checks combined —
    1. File existence: does the cited file exist in the workspace?
    2. Chunk match: does the citation match a known-correct chunk ID?

    For answerable queries only (unanswerable queries with no citations
    are not counted as wrong here — they correctly have no citations).
    """
    answerable = [r for r in results if r.test_case.correct_chunk_ids]
    if not answerable:
        return 0.0

    accurate_count = 0
    for r in answerable:
        if not r.citations:
            continue  # no citations = inaccurate for an answerable question

        has_accurate_citation = False
        for c in r.citations:
            file_path = c.get("file", "")
            start_line = c.get("start_line", 0)
            end_line = c.get("end_line", 0)

            # Build the chunk ID the same way benchmarks define them
            citation_id = f"{file_path}:{start_line}-{end_line}"

            # Check 1: Does this citation match a known-correct chunk?
            if any(_chunk_matches(citation_id, cid) for cid in r.test_case.correct_chunk_ids):
                has_accurate_citation = True
                break

            # Check 2: Does the cited file exist and have content at those lines?
            if workspace_path:
                full_path = os.path.join(workspace_path, file_path)
                if os.path.isfile(full_path):
                    try:
                        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                            lines = f.readlines()
                        if start_line > 0 and end_line <= len(lines):
                            cited_text = "".join(lines[start_line - 1 : end_line]).strip()
                            if len(cited_text) > 10:  # not just whitespace
                                # Check if any correct chunk's file appears in this citation
                                for correct_id in r.test_case.correct_chunk_ids:
                                    correct_file = correct_id.split(":")[0]
                                    if correct_file == file_path:
                                        has_accurate_citation = True
                                        break
                    except Exception:
                        pass

            if has_accurate_citation:
                break

        if has_accurate_citation:
            accurate_count += 1

    return accurate_count / len(answerable)


# ── Answer Relevance: Ollama-as-Judge ─────────────────────────────────────

# Use 7b model as judge — more capable than the 3b generation model,
# providing more independent evaluation. Slower (~7 tok/s) but judge
# calls are one-shot, not streaming, so speed is acceptable.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5-coder:7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:54727")

JUDGE_RUBRIC = """\
You are evaluating the quality of a code assistant's answer. Rate it 1-5:

1 - WRONG: Completely wrong, hallucinated code, or answered a different question.
2 - POOR: Partially relevant but contains major factual errors about the code.
3 - OKAY: Relevant to the question but incomplete, vague, or imprecise.
4 - GOOD: Correct answer with minor issues (e.g., slightly incomplete explanation).
5 - EXCELLENT: Correct, well-explained, properly cites relevant files/lines.

Respond with ONLY a single digit (1-5), nothing else."""


def _judge_single(question: str, answer: str, expected: str) -> int | None:
    """Ask the judge model to rate a single Q&A pair. Returns 1-5 or None on failure."""
    if httpx is None:
        return None

    prompt = (
        f"Question: {question}\n\n"
        f"Expected answer direction: {expected or 'Not specified'}\n\n"
        f"Assistant's answer:\n{answer[:2000]}\n\n"  # cap to avoid huge prompts
        f"{JUDGE_RUBRIC}"
    )

    try:
        resp = httpx.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": JUDGE_MODEL, "prompt": prompt, "stream": False},
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json().get("response", "").strip()
        # Extract the first digit 1-5 from the response
        match = re.search(r"[1-5]", text)
        if match:
            return int(match.group())
        return None
    except Exception as e:
        logger.warning(f"Judge call failed: {e}")
        return None


def answer_relevance(results: list[RunResult]) -> dict:
    """Rate answer quality using Ollama-as-judge (7b model) with a fixed 1-5 rubric.

    Uses qwen2.5-coder:7b as judge (configurable via JUDGE_MODEL env var).
    This is a more capable model than the 3b used for generation, providing
    somewhat independent evaluation. Known limitation: same model family
    means potential self-evaluation bias — documented, acceptable for v1.

    Returns a dict with avg score and per-question scores for transparency.
    Only scores answerable questions that received an answer (not no_match/error).
    """
    answerable_with_answers = [
        r for r in results
        if r.test_case.correct_chunk_ids and r.answer_text.strip()
    ]

    if not answerable_with_answers:
        return {"avg_score": 0.0, "n_scored": 0, "scores": [], "judge_model": JUDGE_MODEL}

    scores = []
    for r in answerable_with_answers:
        score = _judge_single(
            r.test_case.question,
            r.answer_text,
            r.test_case.expected_answer_summary,
        )
        if score is not None:
            scores.append({"question": r.test_case.question[:80], "score": score})

    avg = sum(s["score"] for s in scores) / len(scores) if scores else 0.0

    return {
        "avg_score": round(avg, 2),
        "n_scored": len(scores),
        "n_attempted": len(answerable_with_answers),
        "scores": scores,
        "judge_model": JUDGE_MODEL,
    }


def average_latency_ms(results: list[RunResult]) -> dict:
    if not results:
        return {"retrieval_ms": 0.0, "generation_ms": 0.0}
    return {
        "retrieval_ms": sum(r.retrieval_latency_ms for r in results) / len(results),
        "generation_ms": sum(r.generation_latency_ms for r in results) / len(results),
    }


def run_report(results: list[RunResult], k: int = 5, workspace_path: str = "") -> dict:
    """One call to get everything TESTING_EVALUATION_PLAN.md asks a Phase run to report."""
    report = {
        "n_cases": len(results),
        "n_answerable": len([r for r in results if r.test_case.correct_chunk_ids]),
        "n_unanswerable": len([r for r in results if not r.test_case.correct_chunk_ids]),
        f"recall_at_{k}": recall_at_k(results, k),
        f"precision_at_{k}": retrieval_precision(results, k),
        "false_match_rate": false_match_rate(results),
        "latency_ms": average_latency_ms(results),
    }

    # Phase 5 metrics — attempt but don't fail the report if dependencies
    # are missing (e.g., Ollama not running for answer_relevance)
    try:
        report["citation_accuracy"] = citation_accuracy(results, workspace_path)
    except Exception as e:
        report["citation_accuracy"] = f"skipped: {e}"

    try:
        report["answer_relevance"] = answer_relevance(results)
    except Exception as e:
        report["answer_relevance"] = f"skipped: {e}"

    return report
