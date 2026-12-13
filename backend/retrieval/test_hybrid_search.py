"""Unit tests for code-aware BM25 tokenization and FR10 gate in retrieval.hybrid_search."""

import config
from retrieval import hybrid_search
from retrieval.hybrid_search import RetrievedChunk, tokenize


def test_tokenize_user_examples():
    assert tokenize("refresh_token") == ["refresh_token", "refresh", "token"]
    assert tokenize("authLimiter,") == ["authlimiter", "auth", "limiter"]
    assert tokenize("JWTToken") == ["jwttoken", "jwt", "token"]


def test_tokenize_camel_pascal_acronyms_and_snake_case():
    assert tokenize("XMLHttpRequest") == ["xmlhttprequest", "xml", "http", "request"]
    assert tokenize("getAPI") == ["getapi", "get", "api"]
    assert tokenize("SCREAMING_SNAKE_CASE") == ["screaming_snake_case", "screaming", "snake", "case"]
    assert tokenize("HTML5Parser") == ["html5parser", "html", "5", "parser"]
    assert tokenize("320kbps") == ["320kbps", "320", "kbps"]


def test_tokenize_punctuation_and_plain_words():
    assert tokenize("token") == ["token"]
    assert tokenize("Token") == ["token"]
    assert tokenize("HTTP") == ["http"]
    assert tokenize("____") == []
    assert tokenize("_isTransitioning") == ["_istransitioning", "is", "transitioning"]
    assert tokenize("app.use('/api/auth', authRoutes);") == [
        "app",
        "use",
        "api",
        "auth",
        "authroutes",
        "auth",
        "routes",
    ]


def test_bm25_arm_uses_tokenize_for_index_and_query(monkeypatch):
    """Natural-language 'auth limiter' matches 'authLimiter,' and 'refresh token' matches 'refresh_token'."""
    docs = [
        "export const authLimiter = rateLimit({ max: 10 });",
        "const { refresh_token } = req.body;",
        "console.log('unrelated playback helper');",
    ]
    metadatas = [
        {"file_path": "a.js", "start_line": 1, "end_line": 1},
        {"file_path": "b.js", "start_line": 1, "end_line": 1},
        {"file_path": "c.js", "start_line": 1, "end_line": 1},
    ]

    class FakeCollection:
        def count(self):
            return len(docs)

        def get(self, include=None):
            return {"ids": ["1", "2", "3"], "documents": docs, "metadatas": metadatas}

    monkeypatch.setattr(hybrid_search, "_get_collection", lambda: FakeCollection())
    hybrid_search.invalidate_bm25_cache()

    res_limiter = hybrid_search._bm25_search("auth limiter", top_k=3)
    assert res_limiter
    assert res_limiter[0].file_path == "a.js"

    res_refresh = hybrid_search._bm25_search("refresh token", top_k=3)
    assert res_refresh
    assert res_refresh[0].file_path == "b.js"



def _chunk(path: str, start: int, end: int, score: float, source: str = "vector") -> RetrievedChunk:
    return RetrievedChunk(
        file_path=path,
        start_line=start,
        end_line=end,
        text=f"code in {path}:{start}-{end}",
        score=score,
        source=source,
        vector_rank=1 if source == "vector" else None,
        bm25_rank=1 if source == "bm25" else None,
    )


def test_similarity_threshold_removed_and_gate_disabled_by_default():
    assert not hasattr(config, "SIMILARITY_THRESHOLD")
    assert hasattr(config, "MIN_VECTOR_COSINE")
    assert config.MIN_VECTOR_COSINE is None


def test_retrieve_below_threshold_returns_empty_before_rrf(monkeypatch):
    vec_chunks = [_chunk("a.ts", 1, 10, score=0.40)]
    bm25_called = False
    rrf_called = False

    def fake_bm25(query, top_k):
        nonlocal bm25_called
        bm25_called = True
        return [_chunk("b.ts", 1, 10, score=5.0, source="bm25")]

    def fake_rrf(*args, **kwargs):
        nonlocal rrf_called
        rrf_called = True
        return []

    monkeypatch.setattr(config, "MIN_VECTOR_COSINE", 0.45)
    monkeypatch.setattr(hybrid_search, "_vector_search", lambda q, k: vec_chunks)
    monkeypatch.setattr(hybrid_search, "_bm25_search", fake_bm25)
    monkeypatch.setattr(hybrid_search, "_rrf_merge", fake_rrf)

    assert hybrid_search.retrieve("unrelated question", top_k=5) == []
    assert not bm25_called
    assert not rrf_called


def test_retrieve_above_and_at_threshold_returns_merged(monkeypatch):
    for top_score in (0.45, 0.72):
        vec_chunks = [_chunk("a.ts", 1, 10, score=top_score)]
        bm25_chunks = [_chunk("b.ts", 1, 10, score=3.0, source="bm25")]

        monkeypatch.setattr(config, "MIN_VECTOR_COSINE", 0.45)
        monkeypatch.setattr(hybrid_search, "_vector_search", lambda q, k: vec_chunks)
        monkeypatch.setattr(hybrid_search, "_bm25_search", lambda q, k: bm25_chunks)

        res = hybrid_search.retrieve("valid question", top_k=5)
        assert len(res) == 2
        assert {c.file_path for c in res} == {"a.ts", "b.ts"}


def test_retrieve_below_threshold_with_lsp_chunks_returns_lsp_only(monkeypatch):
    vec_chunks = [_chunk("a.ts", 1, 10, score=0.30)]
    lsp_chunks = [_chunk("lsp_target.ts", 20, 40, score=0.032, source="lsp")]
    bm25_called = False
    rrf_called = False

    def fake_bm25(*args, **kwargs):
        nonlocal bm25_called
        bm25_called = True
        return [_chunk("weak_bm25.ts", 1, 10, score=5.0, source="bm25")]

    def fake_rrf(*args, **kwargs):
        nonlocal rrf_called
        rrf_called = True
        return []

    monkeypatch.setattr(config, "MIN_VECTOR_COSINE", 0.45)
    monkeypatch.setattr(hybrid_search, "_vector_search", lambda q, k: vec_chunks)
    monkeypatch.setattr(hybrid_search, "_bm25_search", fake_bm25)
    monkeypatch.setattr(hybrid_search, "_rrf_merge", fake_rrf)
    monkeypatch.setattr(hybrid_search, "_fetch_lsp_chunks", lambda refs: lsp_chunks)

    res = hybrid_search.retrieve(
        "what does this symbol do?",
        top_k=5,
        lsp_references=[{"file": "lsp_target.ts", "line": 25}],
    )
    assert res == lsp_chunks
    assert not bm25_called
    assert not rrf_called


def test_retrieve_below_threshold_with_empty_lsp_chunks_returns_empty(monkeypatch):
    monkeypatch.setattr(config, "MIN_VECTOR_COSINE", 0.45)
    monkeypatch.setattr(hybrid_search, "_vector_search", lambda q, k: [_chunk("a.ts", 1, 10, score=0.30)])
    monkeypatch.setattr(hybrid_search, "_fetch_lsp_chunks", lambda refs: [])

    res = hybrid_search.retrieve(
        "unrelated",
        top_k=5,
        lsp_references=[{"file": "missing.ts", "line": 10}],
    )
    assert res == []


def test_retrieve_empty_vector_results_and_unset_gate(monkeypatch):
    monkeypatch.setattr(config, "MIN_VECTOR_COSINE", 0.45)
    monkeypatch.setattr(hybrid_search, "_vector_search", lambda q, k: [])
    assert hybrid_search.retrieve("empty index", top_k=5) == []

    lsp_chunks = [_chunk("lsp.ts", 1, 5, score=0.032, source="lsp")]
    monkeypatch.setattr(hybrid_search, "_fetch_lsp_chunks", lambda refs: lsp_chunks)
    assert hybrid_search.retrieve("empty vec with lsp", top_k=5, lsp_references=[{"file": "lsp.ts", "line": 2}]) == lsp_chunks

    monkeypatch.setattr(config, "MIN_VECTOR_COSINE", None)
    monkeypatch.setattr(hybrid_search, "_bm25_search", lambda q, k: [_chunk("b.ts", 1, 5, score=2.0, source="bm25")])
    res = hybrid_search.retrieve("bm25 only when gate unset", top_k=5)
    assert len(res) == 1 and res[0].file_path == "b.ts"
