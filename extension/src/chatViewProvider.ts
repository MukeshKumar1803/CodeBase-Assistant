import * as vscode from "vscode";
import * as path from "path";
import { randomUUID } from "crypto";
import { streamQuery, QueryEvent } from "./backendClient";
import { LspHelper } from "./lspHelper";

/**
 * Chat panel webview (ARCHITECTURE.md §2.4). v1: chat only, no inline
 * suggestions. Renders streamed tokens and file/line citations for every
 * answer (FR7).
 *
 * New in this version:
 *   F6: Reads the user's active editor file and sends it to the backend
 *       so chunks from that file get a relevance boost in RRF scoring.
 *   F7: If the query looks symbol-specific, calls vscode.executeReferenceProvider
 *       to get ground-truth cross-file references and injects them into the query.
 *   F8: Citation clicks now highlight the full start_line → end_line range,
 *       not just jump to start_line.
 */
export class ChatViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "codebaseAssistant.chatView";

  private view?: vscode.WebviewView;
  private sessionId = randomUUID(); // FR8: one session per extension activation

  // F8: decoration type for cited line-range highlights
  private citationDecoration = vscode.window.createTextEditorDecorationType({
    backgroundColor: new vscode.ThemeColor("editor.findMatchHighlightBackground"),
    isWholeLine: true,
    overviewRulerLane: vscode.OverviewRulerLane.Right,
    overviewRulerColor: new vscode.ThemeColor("editorOverviewRuler.findMatchForeground"),
  });

  private lsp = new LspHelper();

  constructor(private readonly extensionUri: vscode.Uri) {}

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "media")],
    };
    webviewView.webview.html = this.getHtml(webviewView.webview);

    webviewView.webview.onDidReceiveMessage(async (message: any) => {
      if (message.type === "ask") {
        await this.handleAsk(message.question as string);
      } else if (message.type === "openCitation") {
        await this.openCitation(
          message.file as string,
          message.start_line as number,
          message.end_line as number   // F8: range end
        );
      }
    });
  }

  /**
   * FR7 + F8: Open a cited file, scroll to the citation, and highlight
   * the full line range (start_line → end_line) rather than just jumping
   * to a single point.
   */
  private async openCitation(
    relativeFile: string,
    startLine: number,
    endLine: number
  ): Promise<void> {
    const folder = vscode.workspace.workspaceFolders?.[0];
    if (!folder) { return; }

    const uri = vscode.Uri.joinPath(folder.uri, relativeFile);
    const doc = await vscode.workspace.openTextDocument(uri);
    const editor = await vscode.window.showTextDocument(doc, {
      preserveFocus: false,
    });

    const startIdx = Math.max(0, startLine - 1);
    const endIdx   = Math.max(startIdx, (endLine ?? startLine) - 1);

    // Position cursor at the start of the cited range
    const startPos = new vscode.Position(startIdx, 0);
    const endPos   = new vscode.Position(endIdx, Number.MAX_SAFE_INTEGER);
    const range    = new vscode.Range(startPos, endPos);

    editor.selection = new vscode.Selection(startPos, startPos);
    editor.revealRange(range, vscode.TextEditorRevealType.InCenter);

    // F8: Apply highlight decoration to the full cited range
    editor.setDecorations(this.citationDecoration, [
      { range, hoverMessage: `📄 Cited: ${relativeFile}:${startLine}–${endLine}` },
    ]);

    // Auto-clear the highlight after 4 seconds so it doesn't linger
    setTimeout(() => {
      editor.setDecorations(this.citationDecoration, []);
    }, 4000);
  }

  private async handleAsk(question: string): Promise<void> {
    const workspaceFolders = vscode.workspace.workspaceFolders;
    if (!workspaceFolders || workspaceFolders.length === 0) {
      this.post({
        type: "error",
        code: "no_workspace",
        message: "Open a folder to ask questions about it.",
      });
      return;
    }
    const workspacePath = workspaceFolders[0].uri.fsPath;

    // ── F6: Capture the active editor's relative file path ──────────────
    let activeFile: string | undefined;
    const activeEditor = vscode.window.activeTextEditor;
    if (activeEditor) {
      const activeAbs = activeEditor.document.uri.fsPath;
      try {
        activeFile = path
          .relative(workspacePath, activeAbs)
          .replace(/\\/g, "/");
        // Don't boost if the active file is outside the workspace
        if (activeFile.startsWith("..")) {
          activeFile = undefined;
        }
      } catch {
        activeFile = undefined;
      }
    }

    // ── F7: LSP reference lookup (only for symbol-specific queries) ──────
    let lspReferences: { file: string; line: number }[] | undefined;
    if (LspHelper.isSymbolQuery(question)) {
      try {
        const refs = await this.lsp.getReferencesAtCursor();
        if (refs.length > 0) {
          lspReferences = refs;
        }
      } catch {
        // LSP is best-effort — don't block the query on failure
      }
    }

    this.post({ type: "start" });
    await streamQuery(
      question,
      this.sessionId,
      workspacePath,
      (event: QueryEvent) => { this.post(event); },
      activeFile,      // F6
      lspReferences,   // F7
    );
  }

  private post(message: unknown): void {
    this.view?.webview.postMessage(message);
  }

  private getHtml(webview: vscode.Webview): string {
    const scriptUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, "media", "main.js")
    );
    const styleUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, "media", "style.css")
    );

    return /* html */ `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource}; script-src ${webview.cspSource};" />
  <link href="${styleUri}" rel="stylesheet" />
  <title>Codebase Assistant</title>
</head>
<body>
  <div id="messages"></div>
  <form id="composer">
    <textarea id="question" rows="1" placeholder="Ask about this codebase…"></textarea>
    <button type="submit" id="send-btn">Send</button>
  </form>
  <script src="${scriptUri}"></script>
</body>
</html>`;
  }
}
