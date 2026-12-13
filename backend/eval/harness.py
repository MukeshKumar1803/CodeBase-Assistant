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


_LINE_RANGE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")


def _parse_chunk_id(chunk_id: str, *, strict: bool = False) -> tuple[str, tuple[int, int] | None]:
    """Split a chunk ID into (normalized_file, (start_line, end_line) | None).

    When strict=True (ground-truth IDs), inverted or malformed line ranges
    raise ValueError. When strict=False (retrieved IDs), an invalid range
    returns (normalized_id, None) so malformed retrieved IDs never match.
    """
    normalized = chunk_id.replace("\\", "/")
    if ":" not in normalized:
        return normalized, None

    file_part, suffix = normalized.rsplit(":", 1)
    # Preserve Windows drive-letter prefix when no line suffix is present (e.g. "C:/foo.ts")
    if len(file_part) == 1 and file_part.isalpha() and suffix.startswith("/"):
        return normalized, None

    if not file_part:
        if strict:
            raise ValueError(f"Malformed chunk ID (empty file path): {chunk_id!r}")
        return normalized, None

    match = _LINE_RANGE_RE.match(suffix)
    if not match:
        if strict:
            raise ValueError(f"Malformed line range in chunk ID: {chunk_id!r}")
        return normalized, None

    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) is not None else start
    if start < 1 or end < 1 or start > end:
        if strict:
            raise ValueError(f"Invalid line range in chunk ID: {chunk_id!r}")
        return normalized, None

    return file_part, (start, end)


def _chunk_matches(retrieved_id: str, correct_id: str) -> bool:
    """Match retrieved chunks against ground-truth IDs.

    - Line-level ground truth (e.g. "src/react.ts:42-58") matches when the
      retrieved chunk has a valid line range in the same file that overlaps
      the ground-truth range. Retrieved IDs without lines never match.
    - File-level ground truth (e.g. "src/react.ts") matches any retrieved
      chunk from that file.
    - Inverted or malformed line ranges in correct_id raise ValueError.
    """
    cor_file, cor_range = _parse_chunk_id(correct_id, strict=True)
    ret_file, ret_range = _parse_chunk_id(retrieved_id, strict=False)
    if ret_file != cor_file:
        return False
    if cor_range is None:
        return True
    if ret_range is None:
        return False
    return ret_range[0] <= cor_range[1] and cor_range[0] <= ret_range[1]


# --- Metrics, per TESTING_EVALUATION_PLAN.md "Eval Harness" section --------

def _answerable_results(results: list[RunResult]) -> list[RunResult]:
    """Return answerable results after validating ground-truth chunk IDs."""
    answerable = [r for r in results if r.test_case.correct_chunk_ids]
    for r in answerable:
        for cid in r.test_case.correct_chunk_ids:
            _parse_chunk_id(cid, strict=True)
    return answerable


def recall_at_k(results: list[RunResult], k: int) -> float:
    """Fraction of answerable queries where a correct chunk appeared in top-k.
    Deliberately-unanswerable queries (correct_chunk_ids == []) are excluded
    here, not scored as automatic misses — see false_match_rate() for those.
    Caveat learned the hard way in the Pre-Phase-A run: don't let unanswerable
    queries silently cap this metric's ceiling below 1.0 without knowing why.
    """
    answerable = _answerable_results(results)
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
    answerable = _answerable_results(results)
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


def run_report(results: list[RunResult], k: int = 5) -> dict:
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

    # Phase 5 metric — attempt but don't fail the report if dependencies
    # are missing (e.g., Ollama not running for answer_relevance)
    try:
        report["answer_relevance"] = answer_relevance(results)
    except Exception as e:
        report["answer_relevance"] = f"skipped: {e}"

    return report
