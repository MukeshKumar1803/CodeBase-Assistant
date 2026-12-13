"""Unit tests for code-aware BM25 tokenization in retrieval.hybrid_search."""

from retrieval import hybrid_search
from retrieval.hybrid_search import tokenize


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
