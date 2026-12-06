"""
AST-aware chunking using tree-sitter directly.

Covers FR1 (walk + exclude) and FR2 (AST-aware chunking, line-based fallback).

Why we dropped CodeSplitter in favour of direct tree-sitter:
  CodeSplitter returned raw text chunks without line spans, forcing us to
  reverse-engineer them via text.find() — which breaks on duplicate functions
  and produces wrong citation ranges.  Using the tree-sitter API directly
  gives us exact (row, col) spans from the parser, eliminating the hack.

Chunking strategy:
  1. Walk the top-level children of the AST.
  2. "Interesting" nodes (functions, classes, exports, store declarations, etc.)
     each become their own chunk, including any leading JSDoc/line comment.
  3. Small adjacent nodes below MIN_CHUNK_CHARS (imports, type aliases, bare
     re-exports) are batched together until the batch reaches MIN_CHUNK_CHARS
     or an interesting node resets the batch.
  4. Chunks that still exceed MAX_CHUNK_CHARS (very large functions) are split
     at their direct children, again with the same grouping logic.
  5. Files that tree-sitter can't parse fall back to fixed-size line windows.

Requires: pip install tree-sitter tree-sitter-languages pathspec
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import pathspec

import config

# ---------------------------------------------------------------------------
# tree-sitter setup
# ---------------------------------------------------------------------------
try:
    from tree_sitter_languages import get_language, get_parser
    _HAS_TREE_SITTER = True
except ImportError:
    _HAS_TREE_SITTER = False

# Language name per file extension
_LANGUAGE_FOR_EXT = {
    ".js":  "javascript",
    ".jsx": "javascript",
    ".ts":  "typescript",
    ".tsx": "tsx",
}

# AST node types that are semantically "interesting" — each gets its own chunk
# (or is the split point inside a large chunk).
_INTERESTING_TYPES = {
    # Functions
    "function_declaration",
    "function",
    "arrow_function",
    "method_definition",
    "generator_function_declaration",
    # Classes
    "class_declaration",
    "class",
    "abstract_class_declaration",
    # Variables / consts (may contain store definitions, hooks, etc.)
    "lexical_declaration",
    "variable_declaration",
    # Exports
    "export_statement",
    "export_default_declaration",
    # Expressions at statement level (e.g. `module.exports = ...`)
    "expression_statement",
    # TS-specific
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
    "ambient_declaration",
}

# Chunks smaller than this are batched with adjacent small chunks
MIN_CHUNK_CHARS = 200
# Chunks larger than this are split at their inner children
MAX_CHUNK_CHARS = 1500
# Fallback line-window settings (used when tree-sitter fails)
LINE_CHUNK_SIZE    = 40   # lines per chunk
LINE_CHUNK_OVERLAP = 5    # overlap between chunks


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    file_path:    str   # relative to workspace root
    start_line:   int   # 1-indexed, inclusive
    end_line:     int   # 1-indexed, inclusive
    text:         str
    chunk_method: str   # "ast" | "line_fallback"


# ---------------------------------------------------------------------------
# Workspace walking
# ---------------------------------------------------------------------------
def _load_gitignore_spec(workspace_root: Path) -> pathspec.PathSpec:
    gitignore_path = workspace_root / ".gitignore"
    lines: list[str] = []
    if gitignore_path.exists():
        lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def walk_workspace(workspace_root: str) -> list[Path]:
    """FR1: walk the workspace, respecting .gitignore + the hardcoded exclude list."""
    root = Path(workspace_root)
    spec = _load_gitignore_spec(root)
    results: list[Path] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in config.SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(root)
        if any(part in config.EXCLUDE_DIRS for part in rel.parts):
            continue
        if spec.match_file(str(rel)):
            continue
        results.append(path)

    return results


# ---------------------------------------------------------------------------
# Fallback: fixed-size line windows
# ---------------------------------------------------------------------------
def _line_fallback_chunk(text: str, file_path: str) -> list[Chunk]:
    """FR2 fallback: fixed-size line windows with overlap."""
    lines = text.splitlines()
    chunks: list[Chunk] = []
    start = 0
    while start < len(lines):
        end = min(start + LINE_CHUNK_SIZE, len(lines))
        chunk_text = "\n".join(lines[start:end])
        if chunk_text.strip():
            chunks.append(Chunk(
                file_path=file_path,
                start_line=start + 1,
                end_line=end,
                text=chunk_text,
                chunk_method="line_fallback",
            ))
        if end == len(lines):
            break
        start += LINE_CHUNK_SIZE - LINE_CHUNK_OVERLAP
    return chunks


# ---------------------------------------------------------------------------
# AST-based chunking helpers
# ---------------------------------------------------------------------------
def _node_text(source_bytes: bytes, node) -> str:
    """Extract the source text for a tree-sitter node."""
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _node_start_line(node) -> int:
    """1-indexed start line for a node."""
    return node.start_point[0] + 1


def _node_end_line(node) -> int:
    """1-indexed end line for a node."""
    return node.end_point[0] + 1


def _find_leading_comment(node, all_children: list) -> Optional[object]:
    """
    Return the immediately preceding comment node (JSDoc or line comment)
    if it exists and is directly adjacent to `node` (no blank lines between).
    """
    idx = all_children.index(node)
    if idx == 0:
        return None
    prev = all_children[idx - 1]
    if prev.type not in ("comment", "template_literal"):
        return None
    # Only attach if comment ends on the line immediately before the node starts
    gap = node.start_point[0] - prev.end_point[0]
    if gap <= 1:
        return prev
    return None


def _make_chunk(source_bytes: bytes, file_path: str,
                start_node, end_node, leading_comment=None) -> Chunk:
    """Build a Chunk from a node range, optionally including a leading comment."""
    start = leading_comment if leading_comment else start_node
    text = source_bytes[start.start_byte:end_node.end_byte].decode("utf-8", errors="replace")
    return Chunk(
        file_path=file_path,
        start_line=_node_start_line(start),
        end_line=_node_end_line(end_node),
        text=text,
        chunk_method="ast",
    )


def _split_large_node(source_bytes: bytes, file_path: str, node) -> list[Chunk]:
    """
    A node exceeded MAX_CHUNK_CHARS.  Split at its direct children using the
    same grouping logic as the top-level walker, then fall back to line windows
    if the node has too few children to split meaningfully.
    """
    children = [c for c in node.children if c.is_named]
    if len(children) < 2:
        # Can't split further — emit as one chunk even if large
        text = _node_text(source_bytes, node)
        return [Chunk(
            file_path=file_path,
            start_line=_node_start_line(node),
            end_line=_node_end_line(node),
            text=text,
            chunk_method="ast",
        )]

    return _group_nodes_into_chunks(source_bytes, file_path, children)


def _group_nodes_into_chunks(source_bytes: bytes, file_path: str,
                              nodes: list) -> list[Chunk]:
    """
    Core grouping logic: walk `nodes`, batch small ones, emit interesting
    ones as their own chunks (with leading comments attached), and split
    oversized ones recursively.
    """
    chunks: list[Chunk] = []
    batch_start: Optional[object] = None
    batch_end:   Optional[object] = None
    batch_chars = 0

    def flush_batch():
        nonlocal batch_start, batch_end, batch_chars
        if batch_start is None:
            return
        text = source_bytes[batch_start.start_byte:batch_end.end_byte].decode("utf-8", errors="replace")
        if text.strip():
            chunks.append(Chunk(
                file_path=file_path,
                start_line=_node_start_line(batch_start),
                end_line=_node_end_line(batch_end),
                text=text,
                chunk_method="ast",
            ))
        batch_start = batch_end = None
        batch_chars = 0

    for node in nodes:
        if not node.is_named:
            continue

        node_chars = node.end_byte - node.start_byte
        leading_comment = _find_leading_comment(node, nodes)

        if node.type in _INTERESTING_TYPES:
            # Flush any accumulated batch first
            flush_batch()

            # Build this chunk, including leading comment
            chunk = _make_chunk(source_bytes, file_path, node, node,
                                leading_comment=leading_comment)

            if len(chunk.text) > MAX_CHUNK_CHARS:
                # Too large — split at children
                chunks.extend(_split_large_node(source_bytes, file_path, node))
            else:
                chunks.append(chunk)
        else:
            # Small/uninteresting node — accumulate into batch
            if batch_start is None:
                batch_start = node
            batch_end = node
            batch_chars += node_chars

            if batch_chars >= MIN_CHUNK_CHARS:
                flush_batch()

    flush_batch()
    return chunks


# ---------------------------------------------------------------------------
# Public chunking API
# ---------------------------------------------------------------------------
def chunk_file(path: Path, workspace_root: Path) -> list[Chunk]:
    """FR2: AST-aware chunking via tree-sitter, falling back to line-based."""
    rel_path = str(path.relative_to(workspace_root)).replace("\\", "/")
    text = path.read_text(encoding="utf-8", errors="ignore")

    if not text.strip():
        return []

    language_name = _LANGUAGE_FOR_EXT.get(path.suffix)

    if _HAS_TREE_SITTER and language_name:
        try:
            language = get_language(language_name)
            parser = get_parser(language_name)
            source_bytes = text.encode("utf-8")
            tree = parser.parse(source_bytes)
            root = tree.root_node

            # Only use AST result if the tree parsed without errors
            if not root.has_error:
                top_level = [c for c in root.children if c.is_named]
                chunks = _group_nodes_into_chunks(source_bytes, rel_path, top_level)
                if chunks:
                    return chunks
            # Fall through if no chunks produced or tree had errors
        except Exception:
            pass  # fall through to line-based

    return _line_fallback_chunk(text, rel_path)


def chunk_workspace(workspace_root: str) -> list[Chunk]:
    root = Path(workspace_root)
    all_chunks: list[Chunk] = []
    for path in walk_workspace(workspace_root):
        all_chunks.extend(chunk_file(path, root))
    return all_chunks


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    result = chunk_workspace(target)
    print(f"{len(result)} chunks from {target}")
    ast_count = sum(1 for c in result if c.chunk_method == "ast")
    fb_count  = sum(1 for c in result if c.chunk_method == "line_fallback")
    print(f"  {ast_count} AST chunks, {fb_count} line-fallback chunks")
    for c in result[:10]:
        print(f"  {c.file_path}:{c.start_line}-{c.end_line} ({c.chunk_method}, {len(c.text)} chars)")
