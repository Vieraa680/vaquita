import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
from http import HTTPStatus
import http.server
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any
import urllib.parse
import webbrowser

import requests

from vaquita.core.domotica import (
    BaseSpotifyController,
    SpotifyAuthError,
    SpotifyDevice,
    SpotifyError,
    SpotifyPlaybackState,
)
from vaquita.infrastructure.fs import atomic_write_text

DEFAULT_SPOTIFY_TOKEN_PATH = Path.home() / ".config" / "vaquita" / "spotify_tokens.json"
DEFAULT_SPOTIFY_REDIRECT_URI = "http://127.0.0.1:8767/callback"
SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"
SPOTIFY_SCOPES: tuple[str, ...] = (
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
)

_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
_DEVICE_TYPE_ALIASES: dict[str, str] = {
    "tv": "tv",
    "tele": "tv",
    "televisor": "tv",
    "smart tv": "tv",
    "smarttv": "tv",
    "android tv": "tv",
    "google tv": "tv",
    "pc": "computer",
    "compu": "computer",
    "computadora": "computer",
    "computer": "computer",
    "notebook": "computer",
    "laptop": "computer",
    "portatil": "computer",
    "desktop": "computer",
    "macbook": "computer",
    "celular": "smartphone",
    "celu": "smartphone",
    "telefono": "smartphone",
    "movil": "smartphone",
    "phone": "smartphone",
    "iphone": "smartphone",
    "smartphone": "smartphone",
    "tablet": "tablet",
    "tableta": "tablet",
    "ipad": "tablet",
    "parlante": "speaker",
    "altavoz": "speaker",
    "bocina": "speaker",
    "speaker": "speaker",
}


@dataclass(frozen=True)
class SpotifyTokenSet:
    access_token: str
    refresh_token: str
    expires_at: float
    scope: str = ""
    token_type: str = "Bearer"

    def is_expired(self, *, leeway_seconds: float = 60.0, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        return current >= (self.expires_at - leeway_seconds)


class SpotifyTokenStore:
    """Thread-safe atomic store for Spotify OAuth tokens (0600 permissions)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SPOTIFY_TOKEN_PATH
        self._lock = threading.RLock()

    def load(self) -> SpotifyTokenSet | None:
        with self._lock:
            if not self.path.is_file():
                return None
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if not isinstance(raw, dict):
                return None
            access = str(raw.get("access_token", "")).strip()
            refresh = str(raw.get("refresh_token", "")).strip()
            if not access or not refresh:
                return None
            try:
                expires_at = float(raw.get("expires_at", 0.0))
            except (TypeError, ValueError):
                expires_at = 0.0
            return SpotifyTokenSet(
                access_token=access,
                refresh_token=refresh,
                expires_at=expires_at,
                scope=str(raw.get("scope", "")),
                token_type=str(raw.get("token_type", "Bearer")),
            )

    def save(self, tokens: SpotifyTokenSet) -> None:
        payload = {
            "access_token": tokens.access_token,
            "refresh_token": tokens.refresh_token,
            "expires_at": tokens.expires_at,
            "scope": tokens.scope,
            "token_type": tokens.token_type,
        }
        with self._lock:
            atomic_write_text(self.path, json.dumps(payload, indent=2), mode=0o600)

    def clear(self) -> bool:
        with self._lock:
            if not self.path.exists():
                return False
            self.path.unlink(missing_ok=True)
            return True


def generate_pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorize_url(
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    scopes: Sequence[str] = SPOTIFY_SCOPES,
) -> str:
    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "code_challenge_method": "S256",
            "code_challenge": code_challenge,
            "state": state,
            "scope": " ".join(scopes),
        }
    )
    return f"{SPOTIFY_AUTH_URL}?{params}"


def exchange_code_for_tokens(
    *,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> SpotifyTokenSet:
    http_client = session or requests.Session()
    owns_session = session is None
    try:
        resp = http_client.post(
            SPOTIFY_TOKEN_URL,
            data={
                "client_id": client_id,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise SpotifyAuthError(f"Spotify token exchange failed: {exc}") from exc
    finally:
        if owns_session:
            http_client.close()

    try:
        if resp.status_code >= 400:
            raise SpotifyAuthError(f"Spotify OAuth error ({resp.status_code}): {resp.text}")
        data = resp.json()
    except ValueError as exc:
        raise SpotifyAuthError("Invalid JSON response from Spotify OAuth endpoint.") from exc
    finally:
        resp.close()

    access_token = str(data.get("access_token", "")).strip()
    refresh_token = str(data.get("refresh_token", "")).strip()
    expires_in = float(data.get("expires_in", 3600))
    if not access_token or not refresh_token:
        raise SpotifyAuthError("Spotify OAuth response missing access_token or refresh_token.")

    return SpotifyTokenSet(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=time.time() + expires_in,
        scope=str(data.get("scope", "")),
        token_type=str(data.get("token_type", "Bearer")),
    )


def refresh_access_token(
    *,
    client_id: str,
    refresh_token: str,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> SpotifyTokenSet:
    http_client = session or requests.Session()
    owns_session = session is None
    try:
        resp = http_client.post(
            SPOTIFY_TOKEN_URL,
            data={
                "client_id": client_id,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise SpotifyAuthError(f"Spotify token refresh failed: {exc}") from exc
    finally:
        if owns_session:
            http_client.close()

    try:
        if resp.status_code >= 400:
            raise SpotifyAuthError(
                f"Spotify token refresh failed ({resp.status_code}). Run 'vaquita --spotify-login' again."
            )
        data = resp.json()
    except ValueError as exc:
        raise SpotifyAuthError("Invalid JSON from Spotify token refresh.") from exc
    finally:
        resp.close()

    access_token = str(data.get("access_token", "")).strip()
    if not access_token:
        raise SpotifyAuthError("Spotify refresh response missing access_token.")
    new_refresh = str(data.get("refresh_token", "")).strip() or refresh_token
    expires_in = float(data.get("expires_in", 3600))
    return SpotifyTokenSet(
        access_token=access_token,
        refresh_token=new_refresh,
        expires_at=time.time() + expires_in,
        scope=str(data.get("scope", "")),
        token_type=str(data.get("token_type", "Bearer")),
    )


def run_pkce_login(
    client_id: str | None = None,
    *,
    redirect_uri: str | None = None,
    token_path: Path | str | None = None,
    timeout_seconds: float = 120.0,
    open_browser: bool = True,
) -> SpotifyTokenSet:
    resolved_client = (client_id or os.getenv("SPOTIFY_CLIENT_ID") or "").strip()
    if not resolved_client:
        raise SpotifyAuthError(
            "SPOTIFY_CLIENT_ID is not configured. Add it to .env or ~/.config/vaquita/.env."
        )

    resolved_redirect = (
        redirect_uri
        or os.getenv("SPOTIFY_REDIRECT_URI")
        or DEFAULT_SPOTIFY_REDIRECT_URI
    ).strip()
    parsed = urllib.parse.urlsplit(resolved_redirect)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8767
    callback_path = parsed.path or "/callback"

    verifier, challenge = generate_pkce_pair()
    state = secrets.token_urlsafe(24)
    auth_url = build_authorize_url(resolved_client, resolved_redirect, challenge, state)

    result: dict[str, str] = {}
    done_event = threading.Event()

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            req_parsed = urllib.parse.urlsplit(self.path)
            if req_parsed.path != callback_path:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            query = urllib.parse.parse_qs(req_parsed.query)
            if "error" in query:
                result["error"] = query["error"][0]
            elif query.get("state", [""])[0] != state:
                result["error"] = "Invalid OAuth state parameter."
            elif "code" in query:
                result["code"] = query["code"][0]
            else:
                result["error"] = "Missing authorization code."

            ok = "code" in result
            body = (
                "<html><body><h3>Vaquita connected to Spotify. You can close this tab.</h3></body></html>"
                if ok
                else f"<html><body><h3>Spotify authorization failed: {result.get('error', 'unknown')}</h3></body></html>"
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            done_event.set()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer((host, port), _CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()

    print(f"[spotify] Open this URL to authorize Vaquita:\n{auth_url}")
    if open_browser:
        webbrowser.open(auth_url)

    try:
        completed = done_event.wait(timeout=timeout_seconds)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    if not completed:
        raise SpotifyAuthError("Spotify authorization timed out waiting for browser callback.")
    if "error" in result:
        raise SpotifyAuthError(f"Spotify authorization failed: {result['error']}")

    tokens = exchange_code_for_tokens(
        client_id=resolved_client,
        code=result["code"],
        redirect_uri=resolved_redirect,
        code_verifier=verifier,
    )
    SpotifyTokenStore(path=token_path).save(tokens)
    return tokens


def _match_device(devices: list[SpotifyDevice], hint: str | None) -> SpotifyDevice | None:
    if not devices:
        return None
    if hint:
        needle = hint.strip().lower()
        target_type = _DEVICE_TYPE_ALIASES.get(needle)
        for dev in devices:
            if needle in dev.name.lower():
                return dev
        if target_type:
            for dev in devices:
                if dev.device_type.lower() == target_type:
                    return dev
        for dev in devices:
            if needle in dev.device_type.lower():
                return dev
        return None

    for dev in devices:
        if dev.is_active:
            return dev
    if len(devices) == 1:
        return devices[0]
    return None


def _extract_spotify_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            err = payload["error"]
            msg = str(err.get("message", response.text))
            reason = err.get("reason")
            if reason:
                return f"{msg} ({reason})"
            return msg
    except ValueError:
        pass
    return response.text.strip() or f"HTTP {response.status_code}"


class SpotifyConnectClient(BaseSpotifyController):
    """Spotify Web API / Spotify Connect client backed by OAuth PKCE tokens."""

    def __init__(
        self,
        client_id: str | None = None,
        *,
        token_store: SpotifyTokenStore | None = None,
        default_device: str | None = None,
        timeout: float = 15.0,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: requests.Session | None = None,
    ) -> None:
        self.client_id = (client_id or os.getenv("SPOTIFY_CLIENT_ID") or "").strip()
        self.token_store = token_store or SpotifyTokenStore()
        raw_default = default_device if default_device is not None else os.getenv("VAQUITA_SPOTIFY_DEFAULT_DEVICE")
        self.default_device = raw_default.strip() if raw_default and raw_default.strip() else None
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._sleep_fn = sleep_fn
        self._session = session or requests.Session()
        self._lock = threading.RLock()
        self._tokens: SpotifyTokenSet | None = self.token_store.load()

    def close(self) -> None:
        self._session.close()

    def _ensure_valid_access_token(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            if self._tokens is None:
                self._tokens = self.token_store.load()
            if self._tokens is None:
                raise SpotifyAuthError(
                    "Spotify is not authorized yet. Run 'vaquita --spotify-login' first."
                )
            if not force_refresh and not self._tokens.is_expired():
                return self._tokens.access_token
            if not self.client_id:
                raise SpotifyAuthError("SPOTIFY_CLIENT_ID is required to refresh Spotify tokens.")
            refreshed = refresh_access_token(
                client_id=self.client_id,
                refresh_token=self._tokens.refresh_token,
                session=self._session,
                timeout=self.timeout,
            )
            self._tokens = refreshed
            self.token_store.save(refreshed)
            return refreshed.access_token

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any] | None:
        url = f"{SPOTIFY_API_BASE}{path}"
        refreshed_once = False

        for attempt in range(self.max_retries + 1):
            token = self._ensure_valid_access_token(force_refresh=False)
            try:
                resp = self._session.request(
                    method,
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    params=params,
                    json=json_body,
                    timeout=self.timeout,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt < self.max_retries:
                    self._sleep_fn(0.25 * (2**attempt))
                    continue
                raise SpotifyError(f"Spotify request failed: {exc}") from exc
            except requests.RequestException as exc:
                raise SpotifyError(f"Spotify request failed: {exc}") from exc

            try:
                if resp.status_code == 401 and not refreshed_once:
                    refreshed_once = True
                    self._ensure_valid_access_token(force_refresh=True)
                    continue

                if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    raw_retry = resp.headers.get("Retry-After")
                    delay = 0.3 * (2**attempt)
                    if isinstance(raw_retry, str):
                        try:
                            delay = min(10.0, max(0.1, float(raw_retry.strip())))
                        except ValueError:
                            pass
                    self._sleep_fn(delay)
                    continue

                if resp.status_code == 204:
                    return None

                if resp.status_code == 403:
                    detail = _extract_spotify_error(resp)
                    raise SpotifyError(
                        f"Spotify denied playback action ({detail}). Spotify Premium is required for Connect control."
                    )

                if resp.status_code == 404:
                    detail = _extract_spotify_error(resp)
                    raise SpotifyError(f"No active Spotify device found ({detail}).")

                if resp.status_code >= 400:
                    raise SpotifyError(f"Spotify API error ({resp.status_code}): {_extract_spotify_error(resp)}")

                if allow_empty and not resp.text.strip():
                    return None

                try:
                    data = resp.json()
                except ValueError:
                    return None
                return data if isinstance(data, dict) else None
            finally:
                resp.close()

        raise SpotifyError("Spotify request failed after exhausting retries.")

    def list_devices(self) -> list[SpotifyDevice]:
        data = self._request("GET", "/me/player/devices")
        raw_devices = data.get("devices", []) if isinstance(data, dict) else []
        devices: list[SpotifyDevice] = []
        for item in raw_devices:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            vol = item.get("volume_percent")
            devices.append(
                SpotifyDevice(
                    id=str(item["id"]),
                    name=str(item.get("name", "Unknown")),
                    device_type=str(item.get("type", "Unknown")),
                    is_active=bool(item.get("is_active", False)),
                    volume_percent=int(vol) if isinstance(vol, int) else None,
                )
            )
        return devices

    def _resolve_device_id(self, device: str | None) -> tuple[str | None, str]:
        hint = device.strip() if device and device.strip() else None
        effective_hint = hint or self.default_device
        devices = self.list_devices()
        matched = _match_device(devices, effective_hint)
        if matched is None:
            available = ", ".join(f"{d.name} ({d.device_type})" for d in devices) or "none"
            if hint is not None:
                raise SpotifyError(f"Spotify device '{hint}' not found. Available: {available}.")
            if not devices:
                raise SpotifyError("No active Spotify Connect devices found.")
            raise SpotifyError(
                f"No active Spotify device selected. Available devices: {available}. Specify which device to use."
            )
        return matched.id, matched.name

    def now_playing(self) -> SpotifyPlaybackState | None:
        data = self._request("GET", "/me/player", allow_empty=True)
        if not data or not isinstance(data.get("item"), dict):
            return None
        item = data["item"]
        raw_artists = item.get("artists") or []
        artists = tuple(str(a.get("name", "")) for a in raw_artists if isinstance(a, dict) and a.get("name"))
        raw_album = item.get("album")
        album_obj: dict[str, Any] = raw_album if isinstance(raw_album, dict) else {}
        raw_dev = data.get("device")
        dev_obj: dict[str, Any] = raw_dev if isinstance(raw_dev, dict) else {}
        vol = dev_obj.get("volume_percent")
        return SpotifyPlaybackState(
            is_playing=bool(data.get("is_playing", False)),
            track_name=str(item.get("name", "Unknown")),
            artists=artists,
            album=str(album_obj.get("name", "")),
            device_name=str(dev_obj.get("name", "")),
            device_type=str(dev_obj.get("type", "")),
            volume_percent=int(vol) if isinstance(vol, int) else None,
            progress_ms=int(data.get("progress_ms") or 0),
            duration_ms=int(item.get("duration_ms") or 0),
        )

    def play(self, device: str | None = None) -> str:
        device_id, device_name = self._resolve_device_id(device)
        params = {"device_id": device_id} if device_id else None
        self._request("PUT", "/me/player/play", params=params, allow_empty=True)
        return f"Playback resumed on {device_name}."

    def pause(self, device: str | None = None) -> str:
        params: dict[str, Any] | None = None
        device_name = "active device"
        if device and device.strip():
            device_id, device_name = self._resolve_device_id(device)
            if device_id:
                params = {"device_id": device_id}
        self._request("PUT", "/me/player/pause", params=params, allow_empty=True)
        return f"Playback paused on {device_name}."

    def next_track(self, device: str | None = None) -> str:
        params: dict[str, Any] | None = None
        if device and device.strip():
            device_id, _ = self._resolve_device_id(device)
            if device_id:
                params = {"device_id": device_id}
        self._request("POST", "/me/player/next", params=params, allow_empty=True)
        return "Skipped to next track on Spotify."

    def previous_track(self, device: str | None = None) -> str:
        params: dict[str, Any] | None = None
        if device and device.strip():
            device_id, _ = self._resolve_device_id(device)
            if device_id:
                params = {"device_id": device_id}
        self._request("POST", "/me/player/previous", params=params, allow_empty=True)
        return "Returned to previous track on Spotify."

    def set_volume(self, volume_percent: int, device: str | None = None) -> str:
        clamped = max(0, min(100, int(volume_percent)))
        params: dict[str, Any] = {"volume_percent": clamped}
        device_name = "active device"
        if device and device.strip():
            device_id, device_name = self._resolve_device_id(device)
            if device_id:
                params["device_id"] = device_id
        self._request("PUT", "/me/player/volume", params=params, allow_empty=True)
        return f"Spotify volume set to {clamped}% on {device_name}."

    def adjust_volume(self, delta: int, device: str | None = None) -> str:
        devices = self.list_devices()
        hint = device.strip() if device and device.strip() else self.default_device
        target = _match_device(devices, hint)
        current = target.volume_percent if target and target.volume_percent is not None else 50
        new_vol = max(0, min(100, current + int(delta)))
        target_name = target.name if target else device
        return self.set_volume(new_vol, device=target_name)

    def transfer_playback(self, device: str, force_play: bool = True) -> str:
        device_id, device_name = self._resolve_device_id(device)
        if not device_id:
            raise SpotifyError(f"Spotify device '{device}' not found.")
        self._request(
            "PUT",
            "/me/player",
            json_body={"device_ids": [device_id], "play": force_play},
            allow_empty=True,
        )
        return f"Transferred Spotify playback to {device_name}."

    def _search_uri(self, query: str, search_type: str) -> tuple[str, str]:
        clean_query = query.strip()
        if not clean_query:
            raise SpotifyError("Search query must not be empty.")
        valid_type = search_type.strip().lower()
        if valid_type not in ("track", "album", "artist", "playlist"):
            valid_type = "track"

        data = self._request(
            "GET",
            "/search",
            params={"q": clean_query, "type": valid_type, "limit": 1},
        )
        plural = f"{valid_type}s"
        container = data.get(plural) if isinstance(data, dict) else None
        items = container.get("items", []) if isinstance(container, dict) else []
        valid_items = [item for item in items if isinstance(item, dict) and item.get("uri")]
        if not valid_items:
            raise SpotifyError(f"No Spotify {valid_type} found for '{clean_query}'.")
        top = valid_items[0]
        uri = str(top["uri"])
        label = str(top.get("name", clean_query))
        if valid_type == "track":
            artists = ", ".join(
                str(a.get("name", ""))
                for a in (top.get("artists") or [])
                if isinstance(a, dict) and a.get("name")
            )
            if artists:
                label = f"{label} — {artists}"
        return uri, label

    def play_search(
        self,
        query: str,
        search_type: str = "track",
        device: str | None = None,
    ) -> str:
        uri, label = self._search_uri(query, search_type)
        device_id, device_name = self._resolve_device_id(device)
        params = {"device_id": device_id} if device_id else None
        body: dict[str, Any] = {"uris": [uri]} if uri.startswith("spotify:track:") else {"context_uri": uri}
        self._request("PUT", "/me/player/play", params=params, json_body=body, allow_empty=True)
        return f"Playing '{label}' on {device_name}."

    def add_to_queue(self, query: str, device: str | None = None) -> str:
        uri, label = self._search_uri(query, "track")
        params: dict[str, Any] = {"uri": uri}
        if device and device.strip():
            device_id, _ = self._resolve_device_id(device)
            if device_id:
                params["device_id"] = device_id
        self._request("POST", "/me/player/queue", params=params, allow_empty=True)
        return f"Added '{label}' to Spotify queue."
