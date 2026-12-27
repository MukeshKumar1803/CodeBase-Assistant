"""Unit tests for Tree-sitter AST chunking in backend/ingestion/chunker.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingestion.chunker import _HAS_TREE_SITTER, chunk_file


def test_tree_sitter_initialized():
    assert _HAS_TREE_SITTER is True


@pytest.mark.parametrize(
    "filename,source",
    [
        (
            "sample.js",
            "export function add(a, b) {\n  return a + b;\n}\n\nexport const sub = (a, b) => a - b;\n",
        ),
        (
            "Sample.jsx",
            "export function Button({ label }) {\n  return <button>{label}</button>;\n}\n",
        ),
        (
            "sample.ts",
            "export interface User { id: string; }\n\nexport function greet(user: User): string {\n  return `Hello, ${user.id}`;\n}\n",
        ),
        (
            "Sample.tsx",
            "type Props = { name: string };\n\nexport function Card({ name }: Props) {\n  return <div>{name}</div>;\n}\n",
        ),
    ],
)
def test_js_ts_files_produce_ast_chunks(tmp_path: Path, filename: str, source: str):
    target = tmp_path / filename
    target.write_text(source, encoding="utf-8")

    chunks = chunk_file(target, tmp_path)

    assert chunks, f"Expected non-empty chunks for {filename}"
    assert all(c.chunk_method == "ast" for c in chunks), (
        f"Expected all chunks for {filename} to use 'ast', got {[c.chunk_method for c in chunks]}"
    )


def test_syntax_error_falls_back_to_line_chunking(tmp_path: Path):
    target = tmp_path / "broken.ts"
    target.write_text("export function broken( { return ;;;", encoding="utf-8")

    chunks = chunk_file(target, tmp_path)

    assert chunks
    assert all(c.chunk_method == "line_fallback" for c in chunks)


def test_oversized_function_and_statement_block_respect_max_chunk_chars(tmp_path: Path):
    from ingestion.chunker import MAX_CHUNK_CHARS

    body_lines = [
        f"  const value_{i} = computeStep({i}, input) + {i * 3};"
        for i in range(120)
    ]
    source = "export function hugePipeline(input) {\n" + "\n".join(body_lines) + "\n  return value_0;\n}\n"
    target = tmp_path / "huge.js"
    target.write_text(source, encoding="utf-8")

    chunks = chunk_file(target, tmp_path)

    assert len(chunks) > 1
    assert all(c.chunk_method == "ast" for c in chunks)
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks), (
        f"Found oversized chunk(s): {[len(c.text) for c in chunks if len(c.text) > MAX_CHUNK_CHARS]}"
    )


def test_inline_trailing_comments_produce_no_duplicate_coords(tmp_path: Path):
    source = (
        "const SAAVN = process.env.SAAVN_URL; // server-side only, never sent to browser\n"
        "export function getUrl() {\n"
        "  return SAAVN;\n"
        "}\n"
        "let _isTransitioning = false; // guard flag\n"
        "export function isBusy() {\n"
        "  return _isTransitioning;\n"
        "}\n"
    )
    target = tmp_path / "inlineComments.js"
    target.write_text(source, encoding="utf-8")

    chunks = chunk_file(target, tmp_path)
    coords = [(c.file_path, c.start_line, c.end_line) for c in chunks]

    assert chunks
    assert all(c.chunk_method == "ast" for c in chunks)
    assert len(coords) == len(set(coords)), f"Duplicate chunk coordinates found: {coords}"
    assert any("server-side only" in c.text and "SAAVN" in c.text for c in chunks)
    assert any("guard flag" in c.text and "_isTransitioning" in c.text for c in chunks)

