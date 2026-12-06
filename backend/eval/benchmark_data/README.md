# Benchmark data

The Pre-Phase-A embedding-selection run (ARCHITECTURE.md §6) already built a
34-chunk / 38-query set from real Song-Frontend code, including 4 deliberately
unanswerable queries. That set lives in the earlier working session, not in
this handoff's file set — **track it down and drop it in this folder** rather
than rebuilding it; it's real work already done (and TESTING_EVALUATION_PLAN.md
explicitly says to extend it, not replace it, for Phase A).

Expected format (matches `eval/harness.py`'s `TestCase`):

```json
{
  "chunks": [
    {"id": "c001", "file_path": "src/components/PlayerControls.tsx", "start_line": 42, "end_line": 58, "text": "..."}
  ],
  "queries": [
    {"question": "Where is play/pause handled?", "correct_chunk_ids": ["c001"]},
    {"question": "How does the app connect to Bluetooth speakers?", "correct_chunk_ids": []}
  ]
}
```

Phase A target per TESTING_EVALUATION_PLAN.md: expand from 34/38 using more
of your own repos — n=38 is too small to detect small differences between
candidates, which is exactly why this was called directional, not final, in
ARCHITECTURE.md §6.
