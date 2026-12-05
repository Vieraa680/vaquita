import {
  fetchHealth,
  fetchReminders,
  fetchSessionMessages,
  fetchSessions,
  invokeTauri,
  resetSession,
  sendConfirmation,
  streamSSE,
} from "./api.js";
import { escapeHtml, formatError, formatMessage } from "./markdown.js";

const promptInput = document.getElementById("promptInput");
const promptIcon = document.getElementById("promptIcon");
const spinner = document.getElementById("spinner");
const remindersBtn = document.getElementById("remindersBtn");
const remindersBadge = document.getElementById("remindersBadge");
const remindersDrawer = document.getElementById("remindersDrawer");
const remindersCloseBtn = document.getElementById("remindersCloseBtn");
const remindersList = document.getElementById("remindersList");
const resetBtn = document.getElementById("resetBtn");
const micBtn = document.getElementById("micBtn");
const closeBtn = document.getElementById("closeBtn");
const responsePanel = document.getElementById("responsePanel");
const responseContent = document.getElementById("responseContent");
const footerMeta = document.getElementById("footerMeta");
const statusDot = document.getElementById("statusDot");
const sessionSelect = document.getElementById("sessionSelect");

const COMPACT_HEIGHT = 68;
const EXPANDED_HEIGHT = 440;
const MAX_PROMPT_HISTORY = 50;

let activeSessionId = "hud";
let activeProvider = "";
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

function setLoading(loading) {
  if (loading) {
    promptIcon.classList.add("hidden");
    spinner.classList.remove("hidden");
  } else {
    spinner.classList.add("hidden");
    promptIcon.classList.remove("hidden");
  }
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
  remindersDrawer.classList.add("hidden");
  await setWindowHeight(COMPACT_HEIGHT);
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

async function closeWindow() {
  await cancelPendingConfirmation();
  if (activeStreamController) {
    activeStreamController.abort();
  }
  await hideResultsPanel();
  promptInput.value = "";
  await invokeTauri("hide_window").catch(() => {});
}

function createTurnElement(promptText, assistantHtml, { isActive = false } = {}) {
  const article = document.createElement("article");
  article.className = "turn-item";
  if (isActive) {
    article.id = "activeTurnItem";
  }

  const userDiv = document.createElement("div");
  userDiv.className = "turn-user";
  if (isActive) {
    userDiv.id = "activeTurnPrompt";
  }
  userDiv.textContent = promptText;

  const assistantDiv = document.createElement("div");
  assistantDiv.className = "turn-assistant";
  if (isActive) {
    assistantDiv.id = "activeTurnBody";
  }
  assistantDiv.innerHTML = assistantHtml;

  article.appendChild(userDiv);
  article.appendChild(assistantDiv);
  return article;
}

function renderTurns() {
  responseContent.replaceChildren();
  for (const turn of hudTurns) {
    responseContent.appendChild(createTurnElement(turn.prompt, turn.html));
  }
  responseContent.scrollTop = responseContent.scrollHeight;
}

function mountActiveTurn(promptText, initialText = "Procesando...") {
  const existing = document.getElementById("activeTurnItem");
  if (existing) existing.remove();
  const node = createTurnElement(promptText, escapeHtml(initialText), { isActive: true });
  responseContent.appendChild(node);
  responseContent.scrollTop = responseContent.scrollHeight;
  return node;
}

function removeActiveTurn() {
  const existing = document.getElementById("activeTurnItem");
  if (existing) existing.remove();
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

function renderConfirmationPrompt(payload, currentQuery) {
  clearPendingConfirmation();
  const token = payload.token || "";
  const command = payload.command || "";
  pendingConfirmToken = token || null;
  let remaining = Math.max(1, Math.ceil(Number(payload.timeout) || 30));
  footerMeta.textContent = `confirmación requerida (${remaining}s)`;

  const confirmMarkup = `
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
  `;

  let activeBody = document.getElementById("activeTurnBody");
  if (!activeBody) {
    mountActiveTurn(currentQuery, "");
    activeBody = document.getElementById("activeTurnBody");
  }
  if (activeBody) {
    activeBody.innerHTML = confirmMarkup;
  }
  responseContent.scrollTop = responseContent.scrollHeight;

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

async function refreshHealthAndMeta() {
  try {
    const health = await fetchHealth();
    statusDot.classList.remove("offline");
    statusDot.classList.add("online");
    activeProvider = health.provider || "";
    statusDot.title = activeProvider ? `Conectado (${activeProvider})` : "Conectado";
    if (!isSubmitting && !isRecording && footerMeta.textContent === "vaquita" && activeProvider) {
      footerMeta.textContent = activeProvider;
    }
  } catch (_) {
    statusDot.classList.remove("online");
    statusDot.classList.add("offline");
    statusDot.title = "Daemon sin conexión";
  }
}

async function refreshSessionsDropdown() {
  try {
    const data = await fetchSessions();
    const list = Array.isArray(data.sessions) ? data.sessions : [];
    const ids = new Set(["hud", activeSessionId]);
    for (const item of list) {
      if (item && item.session_id && item.session_id !== "ephemeral") {
        ids.add(item.session_id);
      }
    }
    sessionSelect.replaceChildren();
    for (const sid of ids) {
      const opt = document.createElement("option");
      opt.value = sid;
      opt.textContent = sid;
      if (sid === activeSessionId) opt.selected = true;
      sessionSelect.appendChild(opt);
    }
    const newOpt = document.createElement("option");
    newOpt.value = "__new__";
    newOpt.textContent = "+ nueva sesión";
    sessionSelect.appendChild(newOpt);
  } catch (_) {
    // Ignore when daemon is unreachable
  }
}

async function refreshReminders(renderDrawer = false) {
  try {
    const data = await fetchReminders("pending");
    const items = Array.isArray(data.reminders) ? data.reminders : [];
    if (items.length > 0) {
      remindersBadge.textContent = String(items.length);
      remindersBadge.classList.remove("hidden");
    } else {
      remindersBadge.classList.add("hidden");
    }
    if (renderDrawer) {
      remindersList.replaceChildren();
      if (items.length === 0) {
        const empty = document.createElement("div");
        empty.className = "reminder-due";
        empty.textContent = "Sin recordatorios pendientes.";
        remindersList.appendChild(empty);
      } else {
        for (const rem of items) {
          const row = document.createElement("div");
          row.className = "reminder-row";
          const msg = document.createElement("span");
          msg.textContent = rem.message || "";
          const due = document.createElement("span");
          due.className = "reminder-due";
          due.textContent = (rem.due_at || "").replace("T", " ").slice(0, 16);
          row.appendChild(msg);
          row.appendChild(due);
          remindersList.appendChild(row);
        }
      }
    }
  } catch (_) {
    remindersBadge.classList.add("hidden");
  }
}

async function toggleRemindersDrawer() {
  const willOpen = remindersDrawer.classList.contains("hidden");
  if (willOpen) {
    await showResultsPanel();
    await refreshReminders(true);
    remindersDrawer.classList.remove("hidden");
  } else {
    remindersDrawer.classList.add("hidden");
    if (hudTurns.length === 0 && !isSubmitting && !isRecording) {
      await hideResultsPanel();
    }
  }
}

async function hydrateHudHistory(sessionId = activeSessionId) {
  hudTurns.length = 0;
  renderTurns();
  try {
    const data = await fetchSessionMessages(sessionId);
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

async function handleSubmit() {
  if (isSubmitting || isRecording) return;
  const query = promptInput.value.trim();
  if (!query) return;

  pushPromptHistory(query);
  promptInput.value = "";
  isSubmitting = true;
  activeStreamController = new AbortController();
  setLoading(true);
  await showResultsPanel();

  mountActiveTurn(query, "Procesando...");
  footerMeta.textContent = activeProvider || "vaquita";

  let accumulated = "";
  let streamConnected = false;

  try {
    let result;
    try {
      result = await streamSSE(
        "/api/chat/stream",
        { prompt: query, session_id: activeSessionId },
        {
          onConnected: () => {
            streamConnected = true;
          },
          onToken: (token) => {
            accumulated += token;
            const activeBody = document.getElementById("activeTurnBody");
            if (activeBody) {
              activeBody.textContent = accumulated;
            }
            responseContent.scrollTop = responseContent.scrollHeight;
          },
          onToolCall: (toolPayload) => {
            const toolName = toolPayload.name || "tool";
            footerMeta.textContent = `ejecutando ${toolName}...`;
            const activeBody = document.getElementById("activeTurnBody");
            if (activeBody && !accumulated) {
              activeBody.textContent = `Ejecutando ${toolName}...`;
            }
          },
          onConfirmRequired: (confirmPayload) => {
            renderConfirmationPrompt(confirmPayload, query);
          },
        },
        activeStreamController.signal
      );
    } catch (streamErr) {
      if (streamConnected || streamErr?.name === "AbortError") {
        throw streamErr;
      }
      result = await invokeTauri("send_query", { prompt: query, sessionId: activeSessionId });
    }

    clearPendingConfirmation();
    removeActiveTurn();
    setLoading(false);
    updateFooter(result.intent, result.latency_ms, result.usage);

    const renderedHtml = result.error
      ? formatError(result.error)
      : formatMessage(result.response || accumulated);
    hudTurns.push({ prompt: query, html: renderedHtml });
    responseContent.appendChild(createTurnElement(query, renderedHtml));
    responseContent.scrollTop = responseContent.scrollHeight;
    refreshReminders(false);
    refreshSessionsDropdown();
  } catch (err) {
    clearPendingConfirmation();
    removeActiveTurn();
    setLoading(false);
    if (err?.name === "AbortError") {
      footerMeta.textContent = "cancelado";
    } else {
      footerMeta.textContent = "sin conexión";
      const errHtml = formatError(String(err.message || err));
      hudTurns.push({ prompt: query, html: errHtml });
      responseContent.appendChild(createTurnElement(query, errHtml));
      responseContent.scrollTop = responseContent.scrollHeight;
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
    await resetSession(activeSessionId);
  } catch (_) {
    // Ignore if daemon is unreachable
  }
  hudTurns.length = 0;
  promptInput.value = "";
  responseContent.replaceChildren();
  footerMeta.textContent = "sesión limpiada";
  await hideResultsPanel();
  refreshSessionsDropdown();
}

async function handleVoiceRecord() {
  if (isRecording || isSubmitting) return;
  isRecording = true;
  activeStreamController = new AbortController();
  micBtn.classList.add("recording");
  setLoading(true);
  promptInput.placeholder = "Escuchando...";
  await showResultsPanel();
  mountActiveTurn("[voz]", "Grabando comando de voz...");
  footerMeta.textContent = "micrófono";

  let spokenPrompt = "[voz]";
  let accumulated = "";
  let streamConnected = false;

  try {
    let result;
    try {
      result = await streamSSE(
        "/api/voice/stream",
        { record_seconds: 4.0, session_id: activeSessionId },
        {
          onConnected: () => {
            streamConnected = true;
          },
          onTranscribed: (payload) => {
            micBtn.classList.remove("recording");
            promptInput.placeholder = "Ask Vaquita...";
            if (payload.transcribed_prompt) {
              spokenPrompt = payload.transcribed_prompt;
              pushPromptHistory(spokenPrompt);
              const promptEl = document.getElementById("activeTurnPrompt");
              if (promptEl) promptEl.textContent = spokenPrompt;
              const activeBody = document.getElementById("activeTurnBody");
              if (activeBody) activeBody.textContent = "Procesando...";
              footerMeta.textContent = "procesando voz...";
            }
          },
          onToken: (token) => {
            accumulated += token;
            const activeBody = document.getElementById("activeTurnBody");
            if (activeBody) activeBody.textContent = accumulated;
            responseContent.scrollTop = responseContent.scrollHeight;
          },
          onToolCall: (toolPayload) => {
            const toolName = toolPayload.name || "tool";
            footerMeta.textContent = `ejecutando ${toolName}...`;
            const activeBody = document.getElementById("activeTurnBody");
            if (activeBody && !accumulated) {
              activeBody.textContent = `Ejecutando ${toolName}...`;
            }
          },
          onConfirmRequired: (confirmPayload) => {
            renderConfirmationPrompt(confirmPayload, spokenPrompt);
          },
        },
        activeStreamController.signal
      );
    } catch (streamErr) {
      if (streamConnected || streamErr?.name === "AbortError") {
        throw streamErr;
      }
      result = await invokeTauri("record_voice", { seconds: 4.0, sessionId: activeSessionId });
      if (result.transcribed_prompt) {
        spokenPrompt = result.transcribed_prompt;
        pushPromptHistory(spokenPrompt);
      }
    }

    clearPendingConfirmation();
    removeActiveTurn();
    setLoading(false);
    micBtn.classList.remove("recording");
    promptInput.placeholder = "Ask Vaquita...";
    updateFooter(result.intent, result.latency_ms, result.usage);

    const renderedHtml = result.error
      ? formatError(result.error)
      : formatMessage(result.response || accumulated);
    hudTurns.push({ prompt: spokenPrompt, html: renderedHtml });
    responseContent.appendChild(createTurnElement(spokenPrompt, renderedHtml));
    responseContent.scrollTop = responseContent.scrollHeight;
    refreshReminders(false);
  } catch (err) {
    clearPendingConfirmation();
    removeActiveTurn();
    setLoading(false);
    micBtn.classList.remove("recording");
    promptInput.placeholder = "Ask Vaquita...";
    if (err?.name === "AbortError") {
      footerMeta.textContent = "cancelado";
    } else {
      footerMeta.textContent = "error";
      const errHtml = formatError(String(err.message || err));
      hudTurns.push({ prompt: spokenPrompt, html: errHtml });
      responseContent.appendChild(createTurnElement(spokenPrompt, errHtml));
      responseContent.scrollTop = responseContent.scrollHeight;
    }
  } finally {
    isRecording = false;
    activeStreamController = null;
  }
}

sessionSelect.addEventListener("change", async () => {
  const chosen = sessionSelect.value;
  if (chosen === "__new__") {
    const custom = `hud-${Date.now().toString(36).slice(-4)}`;
    activeSessionId = custom;
    await refreshSessionsDropdown();
    await hydrateHudHistory(activeSessionId);
    footerMeta.textContent = `sesión ${activeSessionId}`;
    return;
  }
  activeSessionId = chosen || "hud";
  await hydrateHudHistory(activeSessionId);
  if (hudTurns.length > 0) {
    await showResultsPanel();
  }
  footerMeta.textContent = `sesión ${activeSessionId}`;
});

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
    if ((isSubmitting || isRecording) && activeStreamController) {
      activeStreamController.abort();
      return;
    }
    if (!remindersDrawer.classList.contains("hidden")) {
      remindersDrawer.classList.add("hidden");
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
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "r") {
    e.preventDefault();
    toggleRemindersDrawer();
  }
});

remindersBtn.addEventListener("click", toggleRemindersDrawer);
remindersCloseBtn.addEventListener("click", () => remindersDrawer.classList.add("hidden"));
resetBtn.addEventListener("click", handleReset);
micBtn.addEventListener("click", handleVoiceRecord);
closeBtn.addEventListener("click", closeWindow);

refreshHealthAndMeta();
refreshSessionsDropdown();
refreshReminders(false);
hydrateHudHistory();
