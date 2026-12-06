import * as vscode from "vscode";
import { exec, spawn } from "child_process";
import * as path from "path";
import { ChatViewProvider } from "./chatViewProvider";
import { checkHealth, reindex, notifyFileChanged, BackendConnectionError } from "./backendClient";
import config from "./config";

/** Status bar item showing backend connection state. */
let statusBarItem: vscode.StatusBarItem;

export function activate(context: vscode.ExtensionContext): void {
  // ── Chat panel ────────────────────────────────────────────────────
  const provider = new ChatViewProvider(context.extensionUri);
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(
      ChatViewProvider.viewType,
      provider,
      { webviewOptions: { retainContextWhenHidden: true } }
    )
  );

  // ── Commands ──────────────────────────────────────────────────────
  context.subscriptions.push(
    vscode.commands.registerCommand("codebaseAssistant.openChat", () => {
      vscode.commands.executeCommand("codebaseAssistant.chatView.focus");
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("codebaseAssistant.reindex", async () => {
      const folder = vscode.workspace.workspaceFolders?.[0];
      if (!folder) {
        vscode.window.showWarningMessage("Open a folder first.");
        return;
      }
      await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: "Reindexing workspace..." },
        async () => {
          try {
            const result = await reindex(folder.uri.fsPath);
            if (result.status === "already_running") {
              vscode.window.showInformationMessage("A reindex is already in progress.");
            } else {
              vscode.window.showInformationMessage(
                `Indexed ${result.files_indexed} files, ${result.chunks_created} chunks (${result.duration_ms}ms).`
              );
            }
          } catch (err) {
            vscode.window.showErrorMessage(`Reindex failed: ${err instanceof Error ? err.message : err}`);
          }
        }
      );
    })
  );

  // FR11: manual trigger to pull the model.
  context.subscriptions.push(
    vscode.commands.registerCommand("codebaseAssistant.pullModel", async () => {
      await pullModelWithProgress();
    })
  );

  // ── File-save relay (FR9) ─────────────────────────────────────────
  context.subscriptions.push(
    vscode.workspace.onDidSaveTextDocument(async (doc: vscode.TextDocument) => {
      if (!config.supportedExtensions.has(path.extname(doc.fileName))) return;
      const folder = vscode.workspace.getWorkspaceFolder(doc.uri);
      if (!folder) return;
      try {
        await notifyFileChanged(folder.uri.fsPath, doc.uri.fsPath, "save");
      } catch {
        // Non-fatal: incremental reindex is a background nicety. A full manual
        // reindex command exists as a fallback — don't interrupt the user's save.
      }
    })
  );

  // ── Status bar ────────────────────────────────────────────────────
  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 0);
  statusBarItem.command = "codebaseAssistant.openChat";
  statusBarItem.tooltip = "Codebase Assistant — click to open chat";
  context.subscriptions.push(statusBarItem);
  updateStatusBar("checking");

  // ── Startup checks ───────────────────────────────────────────────
  runSetupChecks();
}

// ── Status bar states ──────────────────────────────────────────────────

type StatusBarState = "checking" | "connected" | "degraded" | "disconnected";

function updateStatusBar(state: StatusBarState): void {
  switch (state) {
    case "checking":
      statusBarItem.text = "$(sync~spin) Codebase Assistant";
      statusBarItem.backgroundColor = undefined;
      break;
    case "connected":
      statusBarItem.text = "$(check) Codebase Assistant";
      statusBarItem.backgroundColor = undefined;
      break;
    case "degraded":
      statusBarItem.text = "$(warning) Codebase Assistant";
      statusBarItem.backgroundColor = new vscode.ThemeColor("statusBarItem.warningBackground");
      break;
    case "disconnected":
      statusBarItem.text = "$(error) Codebase Assistant";
      statusBarItem.backgroundColor = new vscode.ThemeColor("statusBarItem.errorBackground");
      break;
  }
  statusBarItem.show();
}

// ── Setup checks (ARCHITECTURE.md §2.4 / FR11) ────────────────────────

async function runSetupChecks(): Promise<void> {
  const ollamaInstalled = await checkOllamaBinary();
  if (!ollamaInstalled) {
    updateStatusBar("disconnected");
    const choice = await vscode.window.showWarningMessage(
      "Ollama isn't installed. Codebase Assistant needs it to run the local model.",
      "Install instructions",
      "Check again"
    );
    if (choice === "Install instructions") {
      vscode.env.openExternal(vscode.Uri.parse("https://ollama.com/download"));
    } else if (choice === "Check again") {
      runSetupChecks();
    }
    return; // don't bother hitting /health if Ollama itself is missing
  }

  try {
    const health = await checkHealth();
    if (health.status === "ok") {
      updateStatusBar("connected");
    } else {
      updateStatusBar("degraded");

      // FR11: if Ollama is there but model isn't pulled, offer to download it.
      if (!health.model_available && health.ollama_reachable) {
        const modelName = health.model_name || "qwen2.5-coder:3b";
        const choice = await vscode.window.showWarningMessage(
          `Model "${modelName}" is not downloaded yet. Download it now?`,
          "Download now",
          "Show command"
        );
        if (choice === "Download now") {
          await pullModelWithProgress(modelName);
        } else if (choice === "Show command") {
          vscode.window.showInformationMessage(
            `Run this in your terminal when you're ready:\n\n  ollama pull ${modelName}`,
            { modal: false }
          );
        }
        return;
      }

      // Other degraded states — surface specific problems.
      const problems: string[] = [];
      if (!health.ollama_reachable) problems.push("Ollama not reachable");
      if (!health.model_available) problems.push(`model "${health.model_name}" not pulled`);
      if (!health.chroma_ready) problems.push("vector store not ready");
      if (problems.length > 0) {
        vscode.window.showWarningMessage(`Codebase Assistant setup incomplete: ${problems.join(", ")}.`);
      }
    }
  } catch (err) {
    updateStatusBar("disconnected");
    if (err instanceof BackendConnectionError) {
      vscode.window.showWarningMessage(
        "Codebase Assistant backend isn't reachable. Is `uvicorn main:app --port 8000` running?"
      );
    } else {
      vscode.window.showWarningMessage(
        `Codebase Assistant health check failed: ${err instanceof Error ? err.message : err}`
      );
    }
  }
}

/**
 * FR11: Pull the Ollama model with a visible progress notification.
 * Runs `ollama pull <model>` as a child process and reports progress
 * line by line until it completes.
 */
async function pullModelWithProgress(modelName?: string): Promise<void> {
  const model = modelName || "qwen2.5-coder:3b";

  await vscode.window.withProgress(
    {
      location: vscode.ProgressLocation.Notification,
      title: `Downloading model: ${model}`,
      cancellable: true,
    },
    async (progress, token) => {
      return new Promise<void>((resolve) => {
        const proc = spawn("ollama", ["pull", model], {
          shell: true,
          stdio: ["ignore", "pipe", "pipe"],
        });

        token.onCancellationRequested(() => {
          proc.kill();
          vscode.window.showInformationMessage(
            `Model download cancelled. Run \`ollama pull ${model}\` later to try again.`
          );
        });

        let lastMessage = "";

        proc.stdout.on("data", (data: Buffer) => {
          const line = data.toString().trim();
          if (line && line !== lastMessage) {
            lastMessage = line;
            progress.report({ message: line });
          }
        });

        proc.stderr.on("data", (data: Buffer) => {
          const line = data.toString().trim();
          if (line && line !== lastMessage) {
            lastMessage = line;
            progress.report({ message: line });
          }
        });

        proc.on("close", (code: number | null) => {
          if (code === 0) {
            vscode.window.showInformationMessage(`Model "${model}" is ready.`);
            updateStatusBar("connected");
          } else if (!token.isCancellationRequested) {
            vscode.window.showErrorMessage(
              `Failed to download model "${model}" (exit code ${code}). ` +
              `Try running \`ollama pull ${model}\` manually.`
            );
          }
          resolve();
        });

        proc.on("error", (err: Error) => {
          vscode.window.showErrorMessage(
            `Could not start ollama: ${err.message}. Is it installed?`
          );
          resolve();
        });
      });
    }
  );
}

function checkOllamaBinary(): Promise<boolean> {
  return new Promise((resolve) => {
    exec("ollama --version", (err: Error | null) => resolve(!err));
  });
}

export function deactivate(): void {}
