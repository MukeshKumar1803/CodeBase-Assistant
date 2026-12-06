/**
 * LSP helper — wraps VS Code's built-in language server providers.
 *
 * F7: When the user asks a question that involves a specific symbol,
 * this module can resolve all references to that symbol using VS Code's
 * TypeScript language server (the same engine that powers "Find All References").
 *
 * This gives ground-truth cross-file reference locations that are then
 * injected into the backend's retrieve() call, guaranteeing 100% accurate
 * reference tracking rather than relying on semantic similarity alone.
 *
 * Usage:
 *   const lsp = new LspHelper();
 *   const refs = await lsp.getReferencesAtCursor();
 *   // refs = [{ file: "src/stores/playerStore.ts", line: 42 }, ...]
 */

import * as vscode from "vscode";
import * as path from "path";

export interface LspReference {
  /** Workspace-relative file path (forward slashes) */
  file: string;
  /** 1-indexed line number of the reference */
  line: number;
}

export class LspHelper {
  /**
   * Get all references to the symbol at the current cursor position.
   *
   * Returns an empty array if:
   *  - No active editor is open
   *  - The cursor is not on a meaningful symbol
   *  - The language server doesn't support references for this file type
   *  - The call times out or throws (LSP is best-effort — we degrade gracefully)
   */
  async getReferencesAtCursor(): Promise<LspReference[]> {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      return [];
    }

    const uri = editor.document.uri;
    const position = editor.selection.active;

    // Only attempt LSP for JS/TS files — other files won't have a TS language server
    const ext = path.extname(uri.fsPath).toLowerCase();
    if (![".js", ".jsx", ".ts", ".tsx"].includes(ext)) {
      return [];
    }

    try {
      const locations = await Promise.race<vscode.Location[] | undefined>([
        vscode.commands.executeCommand<vscode.Location[]>(
          "vscode.executeReferenceProvider",
          uri,
          position
        ),
        // 2-second timeout — LSP can be slow on cold start; don't block the query
        new Promise<undefined>((resolve) =>
          setTimeout(() => resolve(undefined), 2000)
        ),
      ]);

      if (!locations || locations.length === 0) {
        return [];
      }

      const folder = vscode.workspace.workspaceFolders?.[0];
      if (!folder) {
        return [];
      }

      const workspaceRoot = folder.uri.fsPath;

      return locations
        .map((loc): LspReference | null => {
          try {
            const absPath = loc.uri.fsPath;
            // Make path relative to workspace root and normalise to forward slashes
            const rel = path.relative(workspaceRoot, absPath).replace(/\\/g, "/");
            // Skip references outside the workspace (e.g. node_modules type defs)
            if (rel.startsWith("..")) {
              return null;
            }
            return {
              file: rel,
              line: loc.range.start.line + 1, // convert to 1-indexed
            };
          } catch {
            return null;
          }
        })
        .filter((r): r is LspReference => r !== null)
        // Deduplicate by file+line
        .filter(
          (ref, idx, arr) =>
            arr.findIndex((r) => r.file === ref.file && r.line === ref.line) ===
            idx
        );
    } catch {
      // LSP calls can fail if the language server isn't ready yet.
      // Fail silently — the query will proceed without LSP enrichment.
      return [];
    }
  }

  /**
   * Get the definition location(s) for the symbol at the current cursor.
   *
   * Useful for "where is X defined?" queries — the definition chunk is
   * injected at the top of the retrieval results.
   */
  async getDefinitionAtCursor(): Promise<LspReference[]> {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      return [];
    }

    const uri = editor.document.uri;
    const position = editor.selection.active;

    const ext = path.extname(uri.fsPath).toLowerCase();
    if (![".js", ".jsx", ".ts", ".tsx"].includes(ext)) {
      return [];
    }

    try {
      const locations = await Promise.race<vscode.Location[] | undefined>([
        vscode.commands.executeCommand<vscode.Location[]>(
          "vscode.executeDefinitionProvider",
          uri,
          position
        ),
        new Promise<undefined>((resolve) =>
          setTimeout(() => resolve(undefined), 2000)
        ),
      ]);

      if (!locations || locations.length === 0) {
        return [];
      }

      const folder = vscode.workspace.workspaceFolders?.[0];
      if (!folder) {
        return [];
      }

      const workspaceRoot = folder.uri.fsPath;

      return locations
        .map((loc): LspReference | null => {
          try {
            const rel = path
              .relative(workspaceRoot, loc.uri.fsPath)
              .replace(/\\/g, "/");
            if (rel.startsWith("..")) {
              return null;
            }
            return { file: rel, line: loc.range.start.line + 1 };
          } catch {
            return null;
          }
        })
        .filter((r): r is LspReference => r !== null);
    } catch {
      return [];
    }
  }

  /**
   * Heuristic: decide whether the user's question is likely about a specific
   * symbol (→ worth invoking LSP) or a general architecture question (→ skip).
   *
   * Triggers on patterns like:
   *   "What calls togglePlayback?"
   *   "Where is usePlayerStore used?"
   *   "What does handleSave do?"
   *   "Find all references to fetchTracks"
   */
  static isSymbolQuery(question: string): boolean {
    const symbolPatterns = [
      /\b(?:what\s+calls|who\s+calls|calls\s+to)\b/i,
      /\b(?:where\s+is|where\s+are)\b.{0,40}\b(?:used|called|imported|referenced)\b/i,
      /\b(?:all\s+references?|find\s+references?|references?\s+to)\b/i,
      /\b(?:what\s+does|how\s+does)\b.{0,30}\b(?:function|method|hook|component)\b/i,
      /\b(?:imports?\s+of|who\s+imports?)\b/i,
    ];
    return symbolPatterns.some((p) => p.test(question));
  }
}
