#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{LogicalSize, Manager, Size, State};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct AppState {
    client: reqwest::Client,
    daemon_url: String,
}

#[derive(Serialize)]
struct DaemonConfig {
    base_url: String,
    token: Option<String>,
}

fn read_daemon_token() -> Option<String> {
    if let Ok(env_token) = std::env::var("VAQUITA_DAEMON_TOKEN") {
        let trimmed = env_token.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let home = std::env::var_os("HOME")?;
    let token_path = PathBuf::from(home).join(".config/vaquita/daemon.token");
    let content = std::fs::read_to_string(token_path).ok()?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[tauri::command]
fn get_daemon_config(state: State<'_, AppState>) -> DaemonConfig {
    DaemonConfig {
        base_url: state.daemon_url.clone(),
        token: read_daemon_token(),
    }
}

#[derive(Serialize)]
struct ChatRequest {
    prompt: String,
    session_id: String,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
struct IntentInfo {
    label: String,
    confidence: f64,
    is_confident: bool,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
struct TokenUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
struct ChatResponse {
    response: Option<String>,
    intent: Option<IntentInfo>,
    usage: Option<TokenUsage>,
    latency_ms: Option<f64>,
    error: Option<String>,
}

#[derive(Serialize)]
struct VoiceRequest {
    record_seconds: f64,
    session_id: String,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
struct VoiceResponse {
    transcribed_prompt: Option<String>,
    response: Option<String>,
    intent: Option<IntentInfo>,
    usage: Option<TokenUsage>,
    latency_ms: Option<f64>,
    error: Option<String>,
}

#[tauri::command]
async fn send_query(
    state: State<'_, AppState>,
    prompt: String,
    session_id: Option<String>,
) -> Result<ChatResponse, String> {
    let body = ChatRequest {
        prompt,
        session_id: session_id.unwrap_or_else(|| "hud".to_string()),
    };

    let mut req = state
        .client
        .post(format!("{}/api/chat", state.daemon_url))
        .json(&body);
    if let Some(token) = read_daemon_token() {
        req = req.bearer_auth(token);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Cannot reach Vaquita daemon at {}: {e}", state.daemon_url))?;

    let status = resp.status();
    let raw_body = resp
        .text()
        .await
        .map_err(|e| format!("Failed to read daemon response: {e}"))?;

    match serde_json::from_str::<ChatResponse>(&raw_body) {
        Ok(result) => Ok(result),
        Err(_) if !status.is_success() => Err(format!(
            "Daemon error HTTP {}: {}",
            status.as_u16(),
            raw_body.trim()
        )),
        Err(e) => Err(format!("Failed to parse daemon response: {e}")),
    }
}

#[tauri::command]
async fn record_voice(
    state: State<'_, AppState>,
    seconds: Option<f64>,
    session_id: Option<String>,
) -> Result<VoiceResponse, String> {
    let body = VoiceRequest {
        record_seconds: seconds.unwrap_or(4.0),
        session_id: session_id.unwrap_or_else(|| "hud".to_string()),
    };

    let mut req = state
        .client
        .post(format!("{}/api/voice", state.daemon_url))
        .json(&body);
    if let Some(token) = read_daemon_token() {
        req = req.bearer_auth(token);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Cannot reach Vaquita daemon at {}: {e}", state.daemon_url))?;

    let status = resp.status();
    let raw_body = resp
        .text()
        .await
        .map_err(|e| format!("Failed to read voice response: {e}"))?;

    match serde_json::from_str::<VoiceResponse>(&raw_body) {
        Ok(result) => Ok(result),
        Err(_) if !status.is_success() => Err(format!(
            "Daemon error HTTP {}: {}",
            status.as_u16(),
            raw_body.trim()
        )),
        Err(e) => Err(format!("Failed to parse voice response: {e}")),
    }
}

#[tauri::command]
fn hide_window(app: tauri::AppHandle) {
    hide_hud(&app);
}

#[tauri::command]
fn set_window_height(app: tauri::AppHandle, height: f64) {
    if let Some(window) = app.get_webview_window("main") {
        let clamped = height.clamp(68.0, 560.0);
        let _ = window.set_size(Size::Logical(LogicalSize {
            width: 640.0,
            height: clamped,
        }));
    }
}

fn show_hud(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn hide_hud(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.hide();
    }
}

fn toggle_hud(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let is_visible = window.is_visible().unwrap_or(false);
        if is_visible {
            hide_hud(app);
        } else {
            show_hud(app);
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn parse_ipc_request(
    raw: &str,
    expected_token: Option<&str>,
) -> Result<&'static str, (&'static str, &'static str)> {
    let mut lines = raw.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("");

    if method != "POST" {
        return Err(("405 Method Not Allowed", "Method Not Allowed"));
    }

    if let Some(expected) = expected_token {
        let mut authorized = false;
        for line in lines {
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("authorization") {
                    let trimmed = value.trim();
                    if let Some(provided) = trimmed.strip_prefix("Bearer ") {
                        if constant_time_eq(provided.trim().as_bytes(), expected.as_bytes()) {
                            authorized = true;
                            break;
                        }
                    }
                }
            }
        }
        if !authorized {
            return Err(("401 Unauthorized", "Unauthorized"));
        }
    }

    let path = raw_path.split('?').next().unwrap_or("");
    match path {
        "/show" => Ok("show"),
        "/hide" => Ok("hide"),
        "/toggle" | "/" => Ok("toggle"),
        _ => Err(("404 Not Found", "Not Found")),
    }
}

fn main() {
    let daemon_url = std::env::var("VAQUITA_DAEMON_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8765".to_string())
        .trim_end_matches('/')
        .to_string();
    let ipc_addr = std::env::var("VAQUITA_HUD_IPC_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8766".to_string());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .expect("failed to build HTTP client");

    tauri::Builder::default()
        .manage(AppState {
            client,
            daemon_url,
        })
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(move |app| {
            let handle = app.handle().clone();

            let handle_ipc = handle.clone();
            let bind_addr = ipc_addr.clone();
            tauri::async_runtime::spawn(async move {
                if let Ok(listener) = TcpListener::bind(&bind_addr).await {
                    while let Ok((mut stream, _)) = listener.accept().await {
                        let mut buf = [0u8; 2048];
                        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
                            .await
                            .ok()
                            .and_then(|res| res.ok())
                            .unwrap_or(0);
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let expected_token = read_daemon_token();
                        let (status, body) = match parse_ipc_request(&req_str, expected_token.as_deref()) {
                            Ok("show") => {
                                show_hud(&handle_ipc);
                                ("200 OK", "OK")
                            }
                            Ok("hide") => {
                                hide_hud(&handle_ipc);
                                ("200 OK", "OK")
                            }
                            Ok(_) => {
                                toggle_hud(&handle_ipc);
                                ("200 OK", "OK")
                            }
                            Err((err_status, err_body)) => (err_status, err_body),
                        };
                        let resp = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    }
                }
            });

            for shortcut in ["Super+Space", "Ctrl+Space", "Alt+Space", "Ctrl+Alt+Space"] {
                let handle_clone = handle.clone();
                let _ = app.global_shortcut().on_shortcut(shortcut, move |_app, _shortcut, event| {
                    if event.state == ShortcutState::Pressed {
                        toggle_hud(&handle_clone);
                    }
                });
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_daemon_config,
            send_query,
            record_voice,
            hide_window,
            set_window_height
        ])
        .run(tauri::generate_context!())
        .expect("error while running Vaquita application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipc_rejects_non_post_methods() {
        let req = "GET /toggle HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n";
        assert_eq!(
            parse_ipc_request(req, None),
            Err(("405 Method Not Allowed", "Method Not Allowed"))
        );
    }

    #[test]
    fn ipc_requires_matching_bearer_token_when_configured() {
        let missing = "POST /show HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n";
        assert_eq!(
            parse_ipc_request(missing, Some("secret-token")),
            Err(("401 Unauthorized", "Unauthorized"))
        );

        let wrong = "POST /show HTTP/1.1\r\nAuthorization: Bearer wrong\r\n\r\n";
        assert_eq!(
            parse_ipc_request(wrong, Some("secret-token")),
            Err(("401 Unauthorized", "Unauthorized"))
        );

        let valid = "POST /show HTTP/1.1\r\nAuthorization: Bearer secret-token\r\n\r\n";
        assert_eq!(parse_ipc_request(valid, Some("secret-token")), Ok("show"));
    }

    #[test]
    fn ipc_routes_actions_and_rejects_unknown_paths() {
        let hide = "POST /hide HTTP/1.1\r\n\r\n";
        assert_eq!(parse_ipc_request(hide, None), Ok("hide"));

        let toggle = "POST /toggle HTTP/1.1\r\n\r\n";
        assert_eq!(parse_ipc_request(toggle, None), Ok("toggle"));

        let unknown = "POST /evil HTTP/1.1\r\n\r\n";
        assert_eq!(
            parse_ipc_request(unknown, None),
            Err(("404 Not Found", "Not Found"))
        );
    }

    #[test]
    fn response_structs_deserialize_telemetry_fields() {
        let raw = r#"{"response":"ok","usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},"latency_ms":42.5}"#;
        let parsed: ChatResponse = serde_json::from_str(raw).expect("valid json");
        assert_eq!(parsed.latency_ms, Some(42.5));
        let usage = parsed.usage.expect("usage present");
        assert_eq!(usage.total_tokens, 15);
    }
}
