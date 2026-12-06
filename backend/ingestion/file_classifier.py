"""
Heuristic file classifier for JS/TS source files.

Inspects file content via lightweight pattern matching (no AST required)
to produce a structured FileInfo describing the file's architectural role.
This is used by indexer.py to prepend meta-context headers to every chunk
before embedding, giving Jina and Qwen structural orientation.

Design: ~20 ordered rules, first match wins.  Rules are intentionally
coarse — the goal is "correct 80% of the time" structural classification,
not perfect AST-level analysis.  Files that don't match any specific rule
fall through to a generic "Module" classification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class FileInfo:
    file_type: str              # e.g. "Zustand Store", "React Component", "Express Router"
    exports: list[str]          # top-level named exports detected via regex
    description: str            # single-line architectural description


# ---------------------------------------------------------------------------
# Export extraction helpers
# ---------------------------------------------------------------------------
# Matches: export const foo, export function bar, export class Baz, export default function Qux
_EXPORT_RE = re.compile(
    r"export\s+(?:default\s+)?(?:const|let|var|function\s*\*?|class|async\s+function\s*\*?)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    re.MULTILINE,
)
# Matches: export { foo, bar }  or  export { foo as default }
_NAMED_EXPORT_RE = re.compile(r"export\s*\{([^}]+)\}", re.MULTILINE)


def _extract_exports(text: str) -> list[str]:
    """Return a deduped list of top-level export names (max 5 for readability)."""
    names: list[str] = []
    for m in _EXPORT_RE.finditer(text):
        name = m.group(1)
        if name and name not in names:
            names.append(name)
    for m in _NAMED_EXPORT_RE.finditer(text):
        for part in m.group(1).split(","):
            name = part.strip().split(" as ")[0].strip()
            if name and name not in names:
                names.append(name)
    return names[:5]


# ---------------------------------------------------------------------------
# Classification rules (ordered — first match wins)
# ---------------------------------------------------------------------------
_RULES: list[tuple[re.Pattern, str, str]] = [
    # Test files
    (re.compile(r"\b(describe|it|test)\s*\(", re.MULTILINE),
     "Test File", "Test suite"),

    # Zustand stores (create() call with state shape)
    (re.compile(r"(?:from\s+['\"]zustand['\"]|create\s*\()", re.MULTILINE),
     "Zustand Store", "Zustand global state store"),

    # Redux Toolkit slices
    (re.compile(r"createSlice\s*\(", re.MULTILINE),
     "Redux Slice", "Redux Toolkit state slice"),

    # Redux (legacy / plain reducers)
    (re.compile(r"(?:from\s+['\"]redux['\"]|createStore\s*\(|combineReducers\s*\()", re.MULTILINE),
     "Redux Store", "Redux store/reducer"),

    # React Context providers
    (re.compile(r"(?:createContext|useContext)\s*\(", re.MULTILINE),
     "React Context", "React context provider/consumer"),

    # Custom React hooks (named useXxx, no JSX return)
    (re.compile(r"export\s+(?:default\s+)?(?:function|const)\s+use[A-Z][A-Za-z0-9]*", re.MULTILINE),
     "React Hook", "Custom React hook"),

    # React components (function/class that returns JSX)
    (re.compile(r"(?:return\s*\(?\s*<[A-Za-z]|React\.createElement|jsx\s*\()", re.MULTILINE),
     "React Component", "React UI component"),

    # Express / Fastify route handlers
    (re.compile(r"(?:router|app)\s*\.\s*(?:get|post|put|patch|delete|use)\s*\(", re.MULTILINE),
     "Route Handler", "HTTP route/middleware handler"),

    # Next.js API routes
    (re.compile(r"export\s+default\s+(?:async\s+)?function\s+handler\s*\(", re.MULTILINE),
     "Next.js API Route", "Next.js serverless API route"),

    # Next.js pages (default export + no explicit route handler)
    (re.compile(r"export\s+default\s+(?:function|const|class)\s+\w+Page", re.MULTILINE),
     "Next.js Page", "Next.js page component"),

    # Type definition files (heavy on interface/type, few function bodies)
    (re.compile(r"(?:^|\n)\s*(?:export\s+)?(?:interface|type)\s+[A-Z][A-Za-z0-9]*", re.MULTILINE),
     "Type Definitions", "TypeScript type/interface definitions"),

    # Config files
    (re.compile(r"(?:module\.exports\s*=|export\s+default)\s*\{", re.MULTILINE),
     "Config / Module", "Configuration or module export"),

    # Utility/helper (barrel exports or pure functions)
    (re.compile(r"export\s*\{[^}]+\}", re.MULTILINE),
     "Utility Module", "Utility functions / barrel exports"),
]


def classify_file(text: str, file_path: str) -> FileInfo:
    """
    Classify a JS/TS file based on its content.

    Returns a FileInfo with:
      - file_type: architectural role (e.g. "Zustand Store")
      - exports:   detected top-level export names
      - description: one-line summary for the repo map
    """
    exports = _extract_exports(text)

    for pattern, file_type, description in _RULES:
        if pattern.search(text):
            return FileInfo(
                file_type=file_type,
                exports=exports,
                description=description,
            )

    # Fallback
    return FileInfo(
        file_type="Module",
        exports=exports,
        description="JavaScript/TypeScript module",
    )


def build_chunk_header(file_info: FileInfo, file_path: str) -> str:
    """
    Build the meta-context header prepended to every chunk before embedding.

    Format:
      [File: src/stores/playerStore.js | Type: Zustand Store | Exports: usePlayerStore, actions]

    This gives Jina and Qwen structural orientation so they understand what
    architectural role the chunk plays, not just its raw text content.
    """
    parts = [f"File: {file_path}", f"Type: {file_info.file_type}"]
    if file_info.exports:
        parts.append(f"Exports: {', '.join(file_info.exports)}")
    return f"[{' | '.join(parts)}]\n"


if __name__ == "__main__":
    # Quick smoke test
    samples = [
        ("import { create } from 'zustand';\nexport const usePlayerStore = create((set) => ({ playing: false }));",
         "src/stores/playerStore.js"),
        ("import { createSlice } from '@reduxjs/toolkit';\nexport const counterSlice = createSlice({name:'counter'});",
         "src/store/counterSlice.ts"),
        ("export default function PlayerPage() { return <div><Player /></div>; }",
         "src/pages/PlayerPage.tsx"),
        ("describe('auth', () => { it('logs in', () => {}); });",
         "src/__tests__/auth.test.ts"),
    ]
    for text, path in samples:
        info = classify_file(text, path)
        header = build_chunk_header(info, path)
        print(f"{path} → {info.file_type}")
        print(f"  Header: {header.strip()}")
        print()
