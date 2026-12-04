const promptInput = document.getElementById("promptInput");
const promptIcon = document.getElementById("promptIcon");
const spinner = document.getElementById("spinner");
const resetBtn = document.getElementById("resetBtn");
const micBtn = document.getElementById("micBtn");
const closeBtn = document.getElementById("closeBtn");
const responsePanel = document.getElementById("responsePanel");
const responseContent = document.getElementById("responseContent");
const footerMeta = document.getElementById("footerMeta");

const COMPACT_HEIGHT = 68;
const EXPANDED_HEIGHT = 440;
const HUD_SESSION_ID = "hud";
const MAX_PROMPT_HISTORY = 50;

let daemonBaseUrl = "http://127.0.0.1:8765";
let daemonToken = null;
let isRecording = false;
let isSubmitting = false;
let activeStreamController = null;
let pendingConfirmResolver = null;
let pendingConfirmToken = null;
let pendingConfirmTimer = null;

const hudTurns = [];
const promptHistory = [];
let promptHistoryIndex = -1;
let promptDraft = "";

async function ensureDaemonConfig() {
  try {
    const cfg = await invokeTauri("get_daemon_config");
    if (cfg && cfg.base_url) {
      daemonBaseUrl = cfg.base_url;
    }
    if (cfg && cfg.token) {
      daemonToken = cfg.token;
    }
  } catch (_) {
    // Running outside Tauri or older backend
  }
}

function buildDaemonHeaders(extra = {}) {
  const headers = { "Content-Type": "application/json", ...extra };
  if (daemonToken) {
    headers["Authorization"] = `Bearer ${daemonToken}`;
  }
  return headers;
}

function setLoading(loading) {
  if (loading) {
    promptIcon.classList.add("hidden");
    spinner.classList.remove("hidden");
  } else {
    spinner.classList.add("hidden");
    promptIcon.classList.remove("hidden");
  }
}

async function invokeTauri(command, args = {}) {
  if (window.__TAURI__?.core?.invoke) {
    return await window.__TAURI__.core.invoke(command, args);
  }
  if (window.__TAURI_INTERNALS__?.invoke) {
    return await window.__TAURI_INTERNALS__.invoke(command, args);
  }
  if (window.__TAURI__?.invoke) {
    return await window.__TAURI__.invoke(command, args);
  }

  if (command === "get_daemon_config") {
    return { base_url: daemonBaseUrl, token: daemonToken };
  }

  if (command === "send_query") {
    const res = await fetch(`${daemonBaseUrl}/api/chat`, {
      method: "POST",
      headers: buildDaemonHeaders(),
      body: JSON.stringify({ prompt: args.prompt, session_id: HUD_SESSION_ID }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return await res.json();
  }

  if (command === "record_voice") {
    const res = await fetch(`${daemonBaseUrl}/api/voice`, {
      method: "POST",
      headers: buildDaemonHeaders(),
      body: JSON.stringify({ record_seconds: args.seconds || 4.0, session_id: HUD_SESSION_ID }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return await res.json();
  }

  if (command === "hide_window") {
    try {
      const headers = {};
      if (daemonToken) {
        headers["Authorization"] = `Bearer ${daemonToken}`;
      }
      await fetch("http://127.0.0.1:8766/hide", { method: "POST", headers });
    } catch (_) {
      // Ignore if IPC listener is not active
    }
    return;
  }

  if (command === "set_window_height") {
    return;
  }

  throw new Error(`Unsupported command: ${command}`);
}

async function setWindowHeight(height) {
  try {
    await invokeTauri("set_window_height", { height });
  } catch (_) {
    // Ignore when running outside Tauri
  }
}

async function showResultsPanel() {
  responsePanel.classList.remove("hidden");
  await setWindowHeight(EXPANDED_HEIGHT);
}

async function hideResultsPanel() {
  responsePanel.classList.add("hidden");
  await setWindowHeight(COMPACT_HEIGHT);
}

async function closeWindow() {
  await cancelPendingConfirmation();
  if (activeStreamController) {
    activeStreamController.abort();
  }
  await hideResultsPanel();
  promptInput.value = "";
  await invokeTauri("hide_window").catch(() => {});
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatMessage(text) {
  if (!text) return "";

  let html = escapeHtml(text);

  const codeBlocks = [];
  html = html.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_match, _lang, code) => {
    const idx = codeBlocks.length;
    const trimmed = code.trim();
    codeBlocks.push(
      `<div class="code-block"><button type="button" class="copy-code-btn">Copiar</button><pre><code>${trimmed}</code></pre></div>`
    );
    return `@@CODEBLOCK_${idx}@@`;
  });

  const inlineCodes = [];
  html = html.replace(/`([^`]+)`/g, (_match, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `@@INLINECODE_${idx}@@`;
  });

  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/^\s*[-*]\s+(.+)$/gm, "<li>$1</li>");
  html = html.replace(/(?:<li>[^\n]*<\/li>\n?)+/g, (block) => {
    return `<ul>${block.replace(/\n/g, "")}</ul>`;
  });
  html = html.replace(/\n\n+/g, "<br><br>");
  html = html.replace(/\n/g, "<br>");

  html = html.replace(/@@INLINECODE_(\d+)@@/g, (_m, idx) => inlineCodes[Number(idx)] || "");
  html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_m, idx) => codeBlocks[Number(idx)] || "");

  return html;
}

function formatError(msg) {
  const text = String(msg || "");
  if (text.includes("(429)") || text.includes("OTPM") || text.includes("Request too large")) {
    return `
      <div class="error-notice">
        Límite de tokens alcanzado en el proveedor actual. Probá con una consulta más breve o cambiá el modelo/proveedor en <code>.env</code>.
      </div>
    `;
  }
  return `<div class="error-notice">${escapeHtml(text)}</div>`;
}

function renderTurns(activeNodeHtml = "") {
  const chunks = hudTurns.map(
    (turn) => `
      <article class="turn-item">
        <div class="turn-user">${escapeHtml(turn.prompt)}</div>
        <div class="turn-assistant">${turn.html}</div>
      </article>
    `
  );
  if (activeNodeHtml) {
    chunks.push(activeNodeHtml);
  }
  responseContent.innerHTML = chunks.join("");
  responseContent.scrollTop = responseContent.scrollHeight;
}

function updateFooter(intent, latencyMs = 0, usage = null) {
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const parts = [];
  if (intent && intent.label && intent.label !== "unknown") {
    const conf = Math.round((intent.confidence || 0) * 100);
    parts.push(`${intent.label} · ${conf}%`);
  }
  if (typeof latencyMs === "number" && latencyMs > 0) {
    parts.push(latencyMs >= 1000 ? `${(latencyMs / 1000).toFixed(1)}s` : `${Math.round(latencyMs)}ms`);
  }
  if (usage && typeof usage.total_tokens === "number" && usage.total_tokens > 0) {
    parts.push(`${usage.total_tokens} tok`);
  }
  parts.push(time);
  footerMeta.textContent = parts.join(" · ");
}

function pushPromptHistory(query) {
  if (!query) return;
  if (promptHistory[promptHistory.length - 1] !== query) {
    promptHistory.push(query);
    if (promptHistory.length > MAX_PROMPT_HISTORY) {
      promptHistory.shift();
    }
  }
  promptHistoryIndex = -1;
  promptDraft = "";
}

async function sendConfirmation(token, approved) {
  await ensureDaemonConfig();
  await fetch(`${daemonBaseUrl}/api/confirm`, {
    method: "POST",
    headers: buildDaemonHeaders(),
    body: JSON.stringify({ token, approved }),
  });
}

function clearPendingConfirmation() {
  pendingConfirmResolver = null;
  pendingConfirmToken = null;
  if (pendingConfirmTimer !== null) {
    clearInterval(pendingConfirmTimer);
    pendingConfirmTimer = null;
  }
}

async function cancelPendingConfirmation() {
  const token = pendingConfirmToken;
  clearPendingConfirmation();
  if (token) {
    await sendConfirmation(token, false).catch(() => {});
  }
}

function renderConfirmationPrompt(payload, currentQuery) {
  clearPendingConfirmation();
  const token = payload.token || "";
  const command = payload.command || "";
  pendingConfirmToken = token || null;
  let remaining = Math.max(1, Math.ceil(Number(payload.timeout) || 30));
  footerMeta.textContent = `confirmación requerida (${remaining}s)`;

  const confirmHtml = `
    <article class="turn-item">
      <div class="turn-user">${escapeHtml(currentQuery)}</div>
      <div class="confirm-notice">
        <div class="confirm-header">
          <div class="confirm-title">¿Autorizar ejecución de comando?</div>
          <span class="confirm-countdown" id="confirmCountdown">${remaining}s</span>
        </div>
        <pre><code>${escapeHtml(command)}</code></pre>
        <div class="confirm-actions">
          <button class="confirm-btn approve" id="confirmApproveBtn">Aprobar (Y)</button>
          <button class="confirm-btn cancel" id="confirmCancelBtn">Cancelar (N)</button>
        </div>
      </div>
    </article>
  `;
  renderTurns(confirmHtml);

  const approveBtn = document.getElementById("confirmApproveBtn");
  const cancelBtn = document.getElementById("confirmCancelBtn");
  const countdownEl = document.getElementById("confirmCountdown");

  const decide = async (approved) => {
    if (!pendingConfirmResolver) return;
    clearPendingConfirmation();
    if (approveBtn) approveBtn.disabled = true;
    if (cancelBtn) cancelBtn.disabled = true;
    footerMeta.textContent = approved ? "ejecutando..." : "cancelado";
    await sendConfirmation(token, approved).catch(() => {});
  };

  pendingConfirmResolver = decide;
  pendingConfirmTimer = setInterval(() => {
    remaining -= 1;
    if (remaining <= 0) {
      clearPendingConfirmation();
      if (approveBtn) approveBtn.disabled = true;
      if (cancelBtn) cancelBtn.disabled = true;
      if (countdownEl) countdownEl.textContent = "expirado";
      footerMeta.textContent = "confirmación expirada";
      return;
    }
    if (countdownEl) countdownEl.textContent = `${remaining}s`;
    footerMeta.textContent = `confirmación requerida (${remaining}s)`;
  }, 1000);

  if (approveBtn) approveBtn.addEventListener("click", () => decide(true));
  if (cancelBtn) cancelBtn.addEventListener("click", () => decide(false));
}

async function streamQuery(prompt, onToken, onToolCall, onConfirmRequired, signal, onConnected) {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}/api/chat/stream`, {
    method: "POST",
    headers: buildDaemonHeaders(),
    body: JSON.stringify({ prompt, session_id: HUD_SESSION_ID }),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status}`);
  }
  if (onConnected) onConnected();

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      let eventType = "message";
      let dataLine = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;
      const payload = JSON.parse(dataLine);
      if (eventType === "token" && payload.token) {
        onToken(payload.token);
      } else if (eventType === "tool_call" && onToolCall) {
        onToolCall(payload);
      } else if (eventType === "confirm_required" && onConfirmRequired) {
        onConfirmRequired(payload);
      } else if (eventType === "done") {
        finalResult = payload;
      } else if (eventType === "error") {
        return { error: payload.error };
      }
    }
  }

  return finalResult || { response: "" };
}

async function handleSubmit() {
  if (isSubmitting) return;
  const query = promptInput.value.trim();
  if (!query) return;

  pushPromptHistory(query);
  promptInput.value = "";
  isSubmitting = true;
  activeStreamController = new AbortController();
  setLoading(true);
  await showResultsPanel();

  renderTurns(`
    <article class="turn-item">
      <div class="turn-user">${escapeHtml(query)}</div>
      <div class="turn-assistant" id="activeTurnBody">Procesando...</div>
    </article>
  `);
  footerMeta.textContent = "vaquita";

  let accumulated = "";
  let streamConnected = false;

  try {
    let result;
    try {
      result = await streamQuery(
        query,
        (token) => {
          accumulated += token;
          let activeBody = document.getElementById("activeTurnBody");
          if (!activeBody) {
            renderTurns(`
              <article class="turn-item">
                <div class="turn-user">${escapeHtml(query)}</div>
                <div class="turn-assistant" id="activeTurnBody"></div>
              </article>
            `);
            activeBody = document.getElementById("activeTurnBody");
          }
          if (activeBody) {
            activeBody.textContent = accumulated;
          }
          responseContent.scrollTop = responseContent.scrollHeight;
        },
        (toolPayload) => {
          const toolName = toolPayload.name || "tool";
          footerMeta.textContent = `ejecutando ${toolName}...`;
          const activeBody = document.getElementById("activeTurnBody");
          if (activeBody && !accumulated) {
            activeBody.textContent = `Ejecutando ${toolName}...`;
          }
        },
        (confirmPayload) => {
          renderConfirmationPrompt(confirmPayload, query);
        },
        activeStreamController.signal,
        () => {
          streamConnected = true;
        }
      );
    } catch (streamErr) {
      if (streamConnected || streamErr?.name === "AbortError") {
        throw streamErr;
      }
      result = await invokeTauri("send_query", { prompt: query, sessionId: HUD_SESSION_ID });
    }

    clearPendingConfirmation();
    setLoading(false);
    updateFooter(result.intent, result.latency_ms, result.usage);

    const renderedHtml = result.error
      ? formatError(result.error)
      : formatMessage(result.response || accumulated);
    hudTurns.push({ prompt: query, html: renderedHtml });
    renderTurns();
  } catch (err) {
    clearPendingConfirmation();
    setLoading(false);
    if (err?.name === "AbortError") {
      footerMeta.textContent = "cancelado";
      renderTurns();
    } else {
      footerMeta.textContent = "sin conexión";
      hudTurns.push({ prompt: query, html: formatError(String(err.message || err)) });
      renderTurns();
    }
  } finally {
    isSubmitting = false;
    activeStreamController = null;
  }
}

async function handleReset() {
  await cancelPendingConfirmation();
  if (activeStreamController) {
    activeStreamController.abort();
  }
  try {
    await ensureDaemonConfig();
    await fetch(`${daemonBaseUrl}/api/reset`, {
      method: "POST",
      headers: buildDaemonHeaders(),
      body: JSON.stringify({ session_id: HUD_SESSION_ID }),
    });
  } catch (_) {
    // Ignore if daemon is unreachable
  }
  hudTurns.length = 0;
  promptInput.value = "";
  responseContent.textContent = "";
  footerMeta.textContent = "sesión limpiada";
  await hideResultsPanel();
}

async function handleVoiceRecord() {
  if (isRecording || isSubmitting) return;
  isRecording = true;
  micBtn.classList.add("recording");
  setLoading(true);
  promptInput.placeholder = "Escuchando...";
  await showResultsPanel();
  renderTurns(`
    <article class="turn-item">
      <div class="turn-assistant">Grabando comando de voz...</div>
    </article>
  `);
  footerMeta.textContent = "micrófono";

  try {
    const result = await invokeTauri("record_voice", { seconds: 4.0, sessionId: HUD_SESSION_ID });
    setLoading(false);
    micBtn.classList.remove("recording");
    promptInput.placeholder = "Ask Vaquita...";

    const spokenPrompt = result.transcribed_prompt || "[voz]";
    if (result.transcribed_prompt) {
      pushPromptHistory(result.transcribed_prompt);
    }

    updateFooter(result.intent, result.latency_ms, result.usage);

    const renderedHtml = result.error
      ? formatError(result.error)
      : formatMessage(result.response || "");
    hudTurns.push({ prompt: spokenPrompt, html: renderedHtml });
    renderTurns();
  } catch (err) {
    setLoading(false);
    micBtn.classList.remove("recording");
    promptInput.placeholder = "Ask Vaquita...";
    footerMeta.textContent = "error";
    hudTurns.push({ prompt: "[voz]", html: formatError(String(err.message || err)) });
    renderTurns();
  } finally {
    isRecording = false;
  }
}

async function hydrateHudHistory() {
  try {
    await ensureDaemonConfig();
    const res = await fetch(`${daemonBaseUrl}/api/sessions/${HUD_SESSION_ID}`, {
      headers: buildDaemonHeaders(),
    });
    if (!res.ok) return;
    const data = await res.json();
    const messages = Array.isArray(data.messages) ? data.messages : [];
    let pendingUser = null;
    for (const msg of messages) {
      if (msg.role === "user") {
        pendingUser = msg.content || "";
        pushPromptHistory(pendingUser);
      } else if (msg.role === "model" || msg.role === "assistant") {
        const html = formatMessage(msg.content || "");
        if (pendingUser !== null) {
          hudTurns.push({ prompt: pendingUser, html });
          pendingUser = null;
        } else if (hudTurns.length > 0 && html) {
          hudTurns[hudTurns.length - 1].html += `<br><br>${html}`;
        }
      }
    }
    if (hudTurns.length > 0) {
      renderTurns();
    }
  } catch (_) {
    // Ignore when daemon is not up yet
  }
}

responseContent.addEventListener("click", async (e) => {
  const btn = e.target.closest(".copy-code-btn");
  if (!btn) return;
  const block = btn.closest(".code-block");
  const codeEl = block?.querySelector("code");
  if (!codeEl) return;
  try {
    await navigator.clipboard.writeText(codeEl.textContent || "");
    btn.textContent = "Copiado";
    setTimeout(() => {
      btn.textContent = "Copiar";
    }, 1400);
  } catch (_) {
    btn.textContent = "Error";
  }
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    handleSubmit();
  } else if (e.key === "ArrowUp" && promptHistory.length > 0) {
    e.preventDefault();
    if (promptHistoryIndex === -1) {
      promptDraft = promptInput.value;
      promptHistoryIndex = promptHistory.length - 1;
    } else if (promptHistoryIndex > 0) {
      promptHistoryIndex -= 1;
    }
    promptInput.value = promptHistory[promptHistoryIndex];
  } else if (e.key === "ArrowDown" && promptHistoryIndex !== -1) {
    e.preventDefault();
    if (promptHistoryIndex < promptHistory.length - 1) {
      promptHistoryIndex += 1;
      promptInput.value = promptHistory[promptHistoryIndex];
    } else {
      promptHistoryIndex = -1;
      promptInput.value = promptDraft;
    }
  }
});

window.addEventListener("keydown", (e) => {
  if (pendingConfirmResolver) {
    const key = e.key.toLowerCase();
    if (key === "y" || (e.key === "Enter" && document.activeElement !== promptInput)) {
      e.preventDefault();
      pendingConfirmResolver(true);
      return;
    }
    if (key === "n" || e.key === "Escape") {
      e.preventDefault();
      pendingConfirmResolver(false);
      return;
    }
  }

  if (e.key === "Escape") {
    e.preventDefault();
    if (isSubmitting && activeStreamController) {
      activeStreamController.abort();
      return;
    }
    if (!responsePanel.classList.contains("hidden")) {
      hideResultsPanel();
    } else {
      closeWindow();
    }
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "m") {
    e.preventDefault();
    handleVoiceRecord();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "l") {
    e.preventDefault();
    handleReset();
  }
});

resetBtn.addEventListener("click", handleReset);
micBtn.addEventListener("click", handleVoiceRecord);
closeBtn.addEventListener("click", closeWindow);

hydrateHudHistory();
