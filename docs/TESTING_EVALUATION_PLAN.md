# Testing & Evaluation Plan

## Philosophy

Measure before setting targets. Numeric success criteria (e.g. "recall@5 = 0.8") defined before any real measurement exists are guesses, not goals. This plan builds the measurement tool first, then uses it to set real targets.

## Pre-Phase-A: Embedding Model Selection (already run)

Before the full harness existed, a scoped retrieval-only benchmark (34 chunks / 38 queries, real Song-Frontend code) compared UniXcoder, jina-embeddings-v2-base-code, and CodeXEmbed-400M. Result and rationale are documented in `ARCHITECTURE.md` §6 — jina-embeddings-v2-base-code selected. Treat this as directional, not a substitute for Phase A once the full pipeline exists: n=38 is small, and the run tested raw embedding retrieval only, not the hybrid BM25+vector merge that ships in `/query`.

It surfaced one concrete open item the full Phase A build should resolve: with 4 unanswerable queries in the test set, none of the three models showed a distinguishable low-confidence signal — all returned 5 chunks regardless of relevance, because there was no similarity-score threshold, only top-k. **Add "false-match rate on unanswerable queries" as a Phase A metric**, and use it to set the similarity threshold FR10 needs. Don't ship "zero relevant chunks retrieved" handling based on top-k alone — it will never trigger.

## Eval Harness (build this first — owned by Person 4, starts in Phase 0)

Before the pipeline exists, define:
- A fixed set of test questions with known-correct answers and known-correct source locations (file + line range)
- Metrics to capture per run:
  - **Retrieval recall@k** — did the correct chunk appear in the top-k retrieved results?
  - **Retrieval precision** — how much of the top-k was actually relevant?
  - **End-to-end latency** — split into retrieval time and generation time separately, since they have very different bottlenecks
  - **Citation accuracy** — does the cited file/line actually contain the relevant code?
  - **Answer relevance** — rubric-based scoring (e.g. 1–5 scale) or LLM-as-judge, applied consistently across runs
  - **False-match rate** — for queries with no correct chunk in the corpus, how often retrieval returns something anyway above the relevance threshold (drives the FR10 "nothing relevant found" cutoff — see Pre-Phase-A note below)

## Three-Phase Evaluation

### Phase A — Synthetic Benchmark
Small, hand-crafted JS/TS snippets with known Q&A pairs. Purpose: validate the pipeline is *correct*, not yet whether it generalizes. Catches bugs in chunking, retrieval, and citation logic in a controlled setting where you already know the right answer.

### Phase B — Open-Source Repos
Pull real, varied JS/TS open-source repositories. Purpose: test generalization beyond your own hand-crafted examples — different coding styles, project structures, and edge cases you didn't anticipate.

### Phase C — Your Own Repos
Test on your own real projects (e.g. Song-Frontend). Purpose: the actual dogfooding test — does this genuinely help you answer real questions about a real codebase you know intimately, so you can judge correctness firsthand?

## Setting Concrete Targets

Once Phase A results exist, define actual numeric targets for Phase B and C based on the measured baseline — not arbitrary numbers picked in advance. Example candidate metrics to formalize at that point:
- Recall@5 threshold
- Maximum acceptable end-to-end latency for a typical query
- Minimum citation accuracy rate

## Vector Store Sanity Check

Chroma was already selected based on feature fit (see `ARCHITECTURE.md` §5), not a comparative benchmark. Once integrated, measure its query latency against your own repo's actual chunk count as a sanity check — this confirms performance is acceptable, it is not a re-opening of the FAISS/Chroma/Qdrant decision.

## Known Testing Gaps (documented, not solved in v1)

- No testing planned against codebases larger than what's available in Phase B/C — no claims made about behavior at 10,000+ file scale
- Cross-file staleness (see `REQUIREMENTS.md` §6) is not covered by any test in this plan, since it's an explicitly deferred limitation
