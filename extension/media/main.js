// @ts-check
(function () {
  const vscode = acquireVsCodeApi();
  const messagesEl = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("question");
  const sendBtn = document.getElementById("send-btn");

  let currentAnswerEl = null;
  let currentRawText = "";
  let isStreaming = false;
  let userScrolledUp = false;

  // ── Chat history persistence ────────────────────────────────────────
  // Messages are saved/restored via vscode.getState()/setState() so they
  // survive webview hide/show cycles even if retainContextWhenHidden fails.
  let chatHistory = []; // Array of { role: "user"|"assistant", text: string, modifier?: string, citations?: [] }

  const previousState = vscode.getState();
  if (previousState && previousState.chatHistory && previousState.chatHistory.length > 0) {
    chatHistory = previousState.chatHistory;
    restoreChatHistory();
  } else {
    showEmptyState();
  }

  function showEmptyState() {
    if (messagesEl.children.length > 0) return;
    const empty = document.createElement("div");
    empty.id = "empty-state";
    empty.innerHTML = `
      <div class="empty-icon">
        <svg width="40" height="40" viewBox="0 0 16 16" fill="currentColor" opacity="0.4">
          <path d="M2 3h12a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H9l-3 3v-3H2a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/>
        </svg>
      </div>
      <p class="empty-title">Codebase Assistant</p>
      <p class="empty-hint">Ask a question about your codebase.<br>Answers are generated locally — nothing leaves your machine.</p>
    `;
    messagesEl.appendChild(empty);
  }

  function removeEmptyState() {
    const el = document.getElementById("empty-state");
    if (el) el.remove();
  }

  // ── State persistence helpers ─────────────────────────────────────
  function saveState() {
    vscode.setState({ chatHistory });
  }

  function restoreChatHistory() {
    messagesEl.innerHTML = "";
    for (const entry of chatHistory) {
      const bubble = appendMessage(entry.role, entry.text, entry.modifier);
      if (entry.citations && entry.citations.length > 0 && bubble) {
        renderCitations(bubble, entry.citations);
      }
    }
    scrollToBottom();
  }

  // ── Smart auto-scroll ────────────────────────────────────────────────
  messagesEl.addEventListener("scroll", () => {
    if (!isStreaming) return;
    const atBottom =
      messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 40;
    userScrolledUp = !atBottom;
  });

  function scrollToBottom() {
    if (!userScrolledUp) {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  }

  // ── Enter to send / Shift+Enter for newline ──────────────────────────
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.dispatchEvent(new Event("submit"));
    }
  });

  // ── Form submit ──────────────────────────────────────────────────────
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (isStreaming) return;
    const question = input.value.trim();
    if (!question) return;

    removeEmptyState();
    appendMessage("user", question);
    chatHistory.push({ role: "user", text: question });
    saveState();
    input.value = "";
    input.style.height = "auto";
    setStreaming(true);
    vscode.postMessage({ type: "ask", question });
  });

  // ── Streaming state management ───────────────────────────────────────
  function setStreaming(on) {
    isStreaming = on;
    input.disabled = on;
    sendBtn.disabled = on;
    form.classList.toggle("disabled", on);
    if (!on) {
      userScrolledUp = false;
      input.focus();
    }
  }

  // ── Message handling ─────────────────────────────────────────────────
  let pendingCitations = null;

  window.addEventListener("message", (event) => {
    const msg = event.data;
    switch (msg.type) {
      case "start":
        currentRawText = "";
        pendingCitations = null;
        currentAnswerEl = appendMessage("assistant", "");
        showTypingIndicator();
        break;

      case "token":
        removeTypingIndicator();
        currentRawText += msg.content;
        if (currentAnswerEl) {
          currentAnswerEl.innerHTML = renderMarkdown(currentRawText);
        }
        scrollToBottom();
        break;

      case "citations":
        pendingCitations = msg.citations;
        if (currentAnswerEl) renderCitations(currentAnswerEl, msg.citations);
        scrollToBottom();
        break;

      case "no_match":
        removeTypingIndicator();
        appendMessage("assistant", msg.message, "no-match");
        chatHistory.push({ role: "assistant", text: msg.message, modifier: "no-match" });
        saveState();
        currentAnswerEl = null;
        setStreaming(false);
        break;

      case "error":
        removeTypingIndicator();
        appendMessage("assistant", `Error: ${msg.message}`, "error");
        chatHistory.push({ role: "assistant", text: `Error: ${msg.message}`, modifier: "error" });
        saveState();
        currentAnswerEl = null;
        setStreaming(false);
        break;

      case "done":
        removeTypingIndicator();
        // Save the completed assistant response to history
        chatHistory.push({
          role: "assistant",
          text: currentRawText,
          citations: pendingCitations || [],
        });
        saveState();
        currentAnswerEl = null;
        pendingCitations = null;
        setStreaming(false);
        scrollToBottom();
        break;
    }
  });

  // ── Typing indicator ─────────────────────────────────────────────────
  function showTypingIndicator() {
    removeTypingIndicator();
    const indicator = document.createElement("div");
    indicator.id = "typing-indicator";
    indicator.className = "typing-indicator";
    indicator.innerHTML = '<span></span><span></span><span></span>';
    messagesEl.appendChild(indicator);
    scrollToBottom();
  }

  function removeTypingIndicator() {
    const el = document.getElementById("typing-indicator");
    if (el) el.remove();
  }

  // ── Message rendering ────────────────────────────────────────────────
  function appendMessage(role, text, modifier) {
    const wrapper = document.createElement("div");
    wrapper.className = `message ${role}${modifier ? " " + modifier : ""}`;
    wrapper.style.animationDelay = "0s";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (role === "assistant" && !modifier) {
      bubble.innerHTML = renderMarkdown(text);
    } else {
      bubble.textContent = text;
    }
    wrapper.appendChild(bubble);
    messagesEl.appendChild(wrapper);
    scrollToBottom();
    return bubble;
  }

  function renderCitations(answerEl, citations) {
    const list = document.createElement("div");
    list.className = "citations";
    for (const c of citations) {
      const chip = document.createElement("button");
      chip.className = "citation-chip";
      chip.type = "button";
      // Show just the filename for a cleaner look, full path on hover
      const fileName = c.file.split("/").pop() || c.file;
      chip.innerHTML = `<span class="citation-icon">📄</span> ${escapeHtml(fileName)}:${c.start_line}–${c.end_line}`;
      chip.title = `${c.file}:${c.start_line}-${c.end_line}`;
      chip.addEventListener("click", () => {
        // F8: send end_line so the extension can highlight the full range
        vscode.postMessage({
          type: "openCitation",
          file: c.file,
          start_line: c.start_line,
          end_line: c.end_line,
        });
      });
      list.appendChild(chip);
    }
    answerEl.parentElement.appendChild(list);
  }

  // ── Lightweight markdown renderer ────────────────────────────────────
  // Covers: fenced code blocks, inline code, **bold**, *italic*,
  // bullet/numbered lists, and paragraph breaks.
  // No external dependency — intentionally limited to what Qwen2.5-Coder
  // actually produces.

  function renderMarkdown(raw) {
    if (!raw) return "";

    const lines = raw.split("\n");
    const htmlParts = [];
    let inCodeBlock = false;
    let codeBlockLang = "";
    let codeBlockLines = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];

      // ── Fenced code blocks ───────────────────────────────────────
      if (line.trimStart().startsWith("```")) {
        if (!inCodeBlock) {
          inCodeBlock = true;
          codeBlockLang = line.trimStart().slice(3).trim();
          codeBlockLines = [];
        } else {
          const langAttr = codeBlockLang ? ` data-lang="${escapeHtml(codeBlockLang)}"` : "";
          const langLabel = codeBlockLang
            ? `<span class="code-lang">${escapeHtml(codeBlockLang)}</span>`
            : "";
          // Build a unique ID for this code block so the copy button can target it
          const blockId = `cb-${Math.random().toString(36).slice(2)}`;
          const codeContent = codeBlockLines.join("\n");
          // Copy button — lets users grab generated code snippets with one click
          const copyBtn = `<button class="copy-btn" title="Copy code" data-target="${blockId}" onclick="(function(btn){var pre=document.getElementById('${blockId}');if(pre){navigator.clipboard.writeText(pre.textContent||'').then(function(){btn.textContent='✓ Copied';setTimeout(function(){btn.textContent='Copy';},1500);});};})(this)">Copy</button>`;
          htmlParts.push(
            `<div class="code-block-wrapper">${langLabel}${copyBtn}<pre id="${blockId}" class="code-block"${langAttr}><code>${escapeHtml(codeContent)}</code></pre></div>`
          );
          inCodeBlock = false;
          codeBlockLang = "";
          codeBlockLines = [];
        }
        continue;
      }

      if (inCodeBlock) {
        codeBlockLines.push(line);
        continue;
      }

      // ── Headings ─────────────────────────────────────────────────
      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        htmlParts.push(`<h${level} class="md-heading">${renderInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      // ── Unordered list items ─────────────────────────────────────
      if (/^\s*[-*]\s+/.test(line)) {
        const content = line.replace(/^\s*[-*]\s+/, "");
        htmlParts.push(`<div class="md-list-item">• ${renderInline(content)}</div>`);
        continue;
      }

      // ── Ordered list items ───────────────────────────────────────
      if (/^\s*\d+\.\s+/.test(line)) {
        const match = line.match(/^\s*(\d+)\.\s+(.*)/);
        if (match) {
          htmlParts.push(`<div class="md-list-item">${match[1]}. ${renderInline(match[2])}</div>`);
        }
        continue;
      }

      // ── Blank lines → paragraph break ────────────────────────────
      if (line.trim() === "") {
        htmlParts.push('<div class="md-break"></div>');
        continue;
      }

      // ── Regular paragraph text ───────────────────────────────────
      htmlParts.push(`<span class="md-line">${renderInline(line)}</span>`);
    }

    // If we're still inside an unclosed code block (streaming), render
    // what we have so far as a partial code block.
    if (inCodeBlock && codeBlockLines.length > 0) {
      const langAttr = codeBlockLang ? ` data-lang="${escapeHtml(codeBlockLang)}"` : "";
      const langLabel = codeBlockLang
        ? `<span class="code-lang">${escapeHtml(codeBlockLang)}</span>`
        : "";
      htmlParts.push(
        `<div class="code-block-wrapper">${langLabel}<pre class="code-block streaming"${langAttr}><code>${escapeHtml(codeBlockLines.join("\n"))}</code></pre></div>`
      );
    }

    return htmlParts.join("\n");
  }

  /** Render inline markdown: **bold**, *italic*, `code`, [links]. */
  function renderInline(text) {
    let html = escapeHtml(text);
    // inline code (must be before bold/italic to avoid conflicts)
    html = html.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
    // bold
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    // italic
    html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");
    return html;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // ── Auto-resize textarea ─────────────────────────────────────────────
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 120) + "px";
  });
})();
