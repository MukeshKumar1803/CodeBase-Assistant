/**
 * Thin client for the FastAPI backend. Every shape here mirrors
 * docs/API_CONTRACT.md — if the contract changes, this is the one place
 * to update on the extension side.
 *
 * Assumes global `fetch` (available in VS Code's bundled Node 18+ runtime).
 */

import * as vscode from "vscode";

/** Reads the backend URL from VS Code settings, falling back to localhost:8000. */
function getBaseUrl(): string {
  const config = vscode.workspace.getConfiguration("codebaseAssistant");
  return (config.get<string>("backendUrl") || "http://localhost:8000").replace(/\/+$/, "");
}

/** Default timeout for SSE streams (matches backend's OLLAMA_TIMEOUT). */
const STREAM_TIMEOUT_MS = 120_000;

export interface HealthResponse {
  status: "ok" | "degraded";
  ollama_reachable: boolean;
  model_available: boolean;
  model_name: string;
  chroma_ready: boolean;
  indexed_workspace: string | null;
  chunk_count: number;
}

export interface ReindexResponse {
  status: "completed" | "already_running";
  workspace_path?: string;
  files_indexed?: number;
  chunks_created?: number;
  duration_ms?: number;
}

export interface Citation {
  file: string;
  start_line: number;
  end_line: number;  // F8: used for range highlighting when clicking citations
}

export type QueryEvent =
  | { type: "token"; content: string }
  | { type: "citations"; citations: Citation[] }
  | { type: "done" }
  | { type: "no_match"; message: string }
  | { type: "error"; code: string; message: string };

export async function checkHealth(): Promise<HealthResponse> {
  const base = getBaseUrl();
  let resp: Response;
  try {
    resp = await fetch(`${base}/health`);
  } catch (err) {
    throw new BackendConnectionError(base, err);
  }
  if (!resp.ok) {
    throw new BackendHttpError("/health", resp.status);
  }
  return resp.json() as Promise<HealthResponse>;
}

export async function reindex(workspacePath: string): Promise<ReindexResponse> {
  const base = getBaseUrl();
  let resp: Response;
  try {
    resp = await fetch(`${base}/reindex`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workspace_path: workspacePath }),
    });
  } catch (err) {
    throw new BackendConnectionError(base, err);
  }
  return resp.json() as Promise<ReindexResponse>;
}

export async function notifyFileChanged(
  workspacePath: string,
  filePath: string,
  event: "save" | "delete"
): Promise<void> {
  const base = getBaseUrl();
  try {
    await fetch(`${base}/file-changed`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workspace_path: workspacePath, file_path: filePath, event }),
    });
  } catch {
    // Non-fatal: incremental reindex is a background nicety.
  }
}

/**
 * Streams a /query response, invoking onEvent for each SSE message.
 * Parses `data: {...}\n\n` frames manually — no SSE client dependency needed
 * for a single local endpoint.
 *
 * Includes a timeout so a hung Ollama doesn't freeze the UI forever.
 */
export async function streamQuery(
  question: string,
  sessionId: string,
  workspacePath: string,
  onEvent: (event: QueryEvent) => void,
  activeFile?: string,          // F6: relative path of the user's active editor file
  lspReferences?: { file: string; line: number }[]  // F7: LSP reference locations
): Promise<void> {
  const base = getBaseUrl();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), STREAM_TIMEOUT_MS);

  let resp: Response;
  try {
    resp = await fetch(`${base}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        question,
        workspace_path: workspacePath,
        ...(activeFile ? { active_file: activeFile } : {}),
        ...(lspReferences && lspReferences.length > 0
          ? { lsp_references: lspReferences }
          : {}),
      }),
      signal: controller.signal,
    });
  } catch (err) {
    clearTimeout(timeout);
    if (isAbortError(err)) {
      onEvent({ type: "error", code: "timeout", message: "Request timed out. Is Ollama still running?" });
      return;
    }
    onEvent({
      type: "error",
      code: "connection_refused",
      message: `Backend not reachable at ${base}. Is \`uvicorn main:app --port 8000\` running?`,
    });
    return;
  }

  if (!resp.ok || !resp.body) {
    clearTimeout(timeout);
    onEvent({
      type: "error",
      code: "request_failed",
      message: `/query returned HTTP ${resp.status}. Check backend logs for details.`,
    });
    return;
  }

  try {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        const dataLine = frame.split(/\r?\n/).find((line) => line.startsWith("data:"));
        if (!dataLine) continue;
        const jsonStr = dataLine.slice("data:".length).trim();
        try {
          onEvent(JSON.parse(jsonStr) as QueryEvent);
        } catch {
          // malformed frame — skip rather than crash the stream
        }
      }
    }
  } catch (err) {
    if (isAbortError(err)) {
      onEvent({ type: "error", code: "timeout", message: "Response timed out — generation took too long." });
    } else {
      onEvent({
        type: "error",
        code: "stream_error",
        message: `Stream interrupted: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  } finally {
    clearTimeout(timeout);
  }
}

// ── Error classes ────────────────────────────────────────────────────────

/** Connection refused / network unreachable. */
export class BackendConnectionError extends Error {
  constructor(baseUrl: string, cause: unknown) {
    super(
      `Cannot reach backend at ${baseUrl}. ` +
      `Make sure the backend is running: uvicorn main:app --port 8000`
    );
    this.name = "BackendConnectionError";
    this.cause = cause;
  }
}

/** Backend returned a non-2xx HTTP status. */
export class BackendHttpError extends Error {
  constructor(endpoint: string, public readonly statusCode: number) {
    super(`${endpoint} returned HTTP ${statusCode}`);
    this.name = "BackendHttpError";
  }
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}
