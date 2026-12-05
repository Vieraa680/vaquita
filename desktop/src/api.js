let daemonBaseUrl = "http://127.0.0.1:8765";
let daemonToken = null;

export function buildDaemonHeaders(extra = {}) {
  const headers = { "Content-Type": "application/json", ...extra };
  if (daemonToken) {
    headers["Authorization"] = `Bearer ${daemonToken}`;
  }
  return headers;
}

export async function invokeTauri(command, args = {}) {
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
      body: JSON.stringify({ prompt: args.prompt, session_id: args.sessionId || "hud" }),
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
      body: JSON.stringify({ record_seconds: args.seconds || 4.0, session_id: args.sessionId || "hud" }),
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

export async function ensureDaemonConfig() {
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

export async function sendConfirmation(token, approved) {
  await ensureDaemonConfig();
  await fetch(`${daemonBaseUrl}/api/confirm`, {
    method: "POST",
    headers: buildDaemonHeaders(),
    body: JSON.stringify({ token, approved }),
  });
}

export async function resetSession(sessionId) {
  await ensureDaemonConfig();
  await fetch(`${daemonBaseUrl}/api/reset`, {
    method: "POST",
    headers: buildDaemonHeaders(),
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export async function fetchHealth() {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}/api/health`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

export async function fetchSessions() {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}/api/sessions`, {
    headers: buildDaemonHeaders(),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

export async function fetchSessionMessages(sessionId) {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}/api/sessions/${encodeURIComponent(sessionId)}`, {
    headers: buildDaemonHeaders(),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

export async function fetchReminders(status = "pending") {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}/api/reminders?status=${encodeURIComponent(status)}`, {
    headers: buildDaemonHeaders(),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

export async function streamSSE(endpoint, body, handlers, signal) {
  await ensureDaemonConfig();
  const res = await fetch(`${daemonBaseUrl}${endpoint}`, {
    method: "POST",
    headers: buildDaemonHeaders(),
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status}`);
  }
  if (handlers.onConnected) handlers.onConnected();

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
      if (eventType === "transcribed" && handlers.onTranscribed) {
        handlers.onTranscribed(payload);
      } else if (eventType === "token" && payload.token && handlers.onToken) {
        handlers.onToken(payload.token);
      } else if (eventType === "tool_call" && handlers.onToolCall) {
        handlers.onToolCall(payload);
      } else if (eventType === "confirm_required" && handlers.onConfirmRequired) {
        handlers.onConfirmRequired(payload);
      } else if (eventType === "done") {
        finalResult = payload;
      } else if (eventType === "error") {
        return { error: payload.error };
      }
    }
  }

  return finalResult || { response: "" };
}
