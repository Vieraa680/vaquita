from collections.abc import Callable
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import wave

import requests

from vaquita.core.voice import (
    BaseAudioRecorder,
    BaseAudioTranscriber,
    BaseSpeechSynthesizer,
    RecordingError,
    SpeechSynthesisError,
    TranscriptionError,
)

_RETRYABLE_TRANSCRIPTION_STATUS = frozenset({429, 502, 503, 504})


class LocalAudioRecorder(BaseAudioRecorder):
    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def record(self, duration_seconds: float = 4.0) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            if shutil.which("ffmpeg"):
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "pulse",
                    "-i",
                    "default",
                    "-t",
                    str(duration_seconds),
                    "-ar",
                    str(self.sample_rate),
                    "-ac",
                    "1",
                    "-loglevel",
                    "error",
                    str(tmp_path),
                ]
            elif shutil.which("arecord"):
                cmd = [
                    "arecord",
                    "-q",
                    "-f",
                    "S16_LE",
                    "-c",
                    "1",
                    "-t",
                    "wav",
                    "-d",
                    str(max(1, int(round(duration_seconds)))),
                    "-r",
                    str(self.sample_rate),
                    str(tmp_path),
                ]
            else:
                raise RecordingError("No audio capture utility available on system (ffmpeg or arecord required).")

            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=duration_seconds + 5.0,
                check=False,
            )
            if res.returncode != 0:
                err_msg = res.stderr.decode("utf-8", errors="replace").strip()
                raise RecordingError(f"Audio recording failed with exit code {res.returncode}: {err_msg}")

            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RecordingError("Captured audio file is empty.")

            return tmp_path.read_bytes()
        except subprocess.TimeoutExpired as exc:
            raise RecordingError("Audio recording timed out.") from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


class GroqAudioTranscriber(BaseAudioTranscriber):
    """Fast speech-to-text transcriber backed by Groq Whisper API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        language: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: requests.Session | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise TranscriptionError("GROQ_API_KEY is not configured for voice transcription.")

        self.api_key: str = resolved_key
        self.model: str = model or os.getenv("GROQ_WHISPER_MODEL") or "whisper-large-v3-turbo"
        resolved_base = (base_url or os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")
        self.endpoint: str = f"{resolved_base}/audio/transcriptions"
        self.language: str | None = language or os.getenv("VAQUITA_VOICE_LANG")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._sleep_fn = sleep_fn
        self._session = session or requests.Session()

    def close(self) -> None:
        self._session.close()

    def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        if not audio_bytes:
            return ""

        ext = "wav" if "wav" in mime_type else "ogg"
        data: dict[str, str] = {
            "model": self.model,
            "response_format": "json",
            "temperature": "0",
        }
        if self.language:
            data["language"] = self.language

        response: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files={"file": (f"audio.{ext}", audio_bytes, mime_type)},
                    data=data,
                    timeout=self.timeout_seconds,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt < self.max_retries:
                    self._sleep_fn(self.retry_backoff_seconds * (2**attempt))
                    continue
                raise TranscriptionError(f"Groq transcription request failed: {exc}") from exc
            except requests.RequestException as exc:
                raise TranscriptionError(f"Groq transcription request failed: {exc}") from exc

            if response.status_code in _RETRYABLE_TRANSCRIPTION_STATUS and attempt < self.max_retries:
                response.close()
                self._sleep_fn(self.retry_backoff_seconds * (2**attempt))
                continue
            break

        assert response is not None
        try:
            if response.status_code >= 400:
                raise TranscriptionError(
                    f"Groq transcription API error ({response.status_code}): {response.text}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise TranscriptionError(f"Invalid JSON from Groq transcription API: {exc}") from exc

            return str(payload.get("text", "")).strip()
        finally:
            response.close()


class VoskAudioTranscriber(BaseAudioTranscriber):
    """Offline speech-to-text transcriber powered by local Vosk model."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        from vaquita.core.voice import WakeWordModelError
        from vaquita.infrastructure.vosk_wake import ensure_vosk_model, load_vosk_module

        try:
            vosk = load_vosk_module()
            resolved = ensure_vosk_model(model_path=model_path)
        except WakeWordModelError as exc:
            raise TranscriptionError(str(exc)) from exc

        self._vosk = vosk
        self._model = vosk.Model(str(resolved))

    def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        if not audio_bytes:
            return ""

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                framerate = float(wf.getframerate())
                pcm_data = wf.readframes(wf.getnframes())
        except Exception as exc:
            raise TranscriptionError(f"Invalid WAV audio for Vosk transcription: {exc}") from exc

        if not pcm_data:
            return ""

        rec = self._vosk.KaldiRecognizer(self._model, framerate)
        rec.AcceptWaveform(pcm_data)
        try:
            payload = json.loads(rec.FinalResult())
        except json.JSONDecodeError as exc:
            raise TranscriptionError(f"Invalid Vosk transcription output: {exc}") from exc
        return str(payload.get("text", "")).strip()


_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_SYMBOLS_RE = re.compile(r"[`*_#]+")


def clean_text_for_speech(text: str, max_chars: int = 800) -> str:
    without_code = _FENCED_CODE_RE.sub(" ", text)
    plain = _MARKDOWN_SYMBOLS_RE.sub("", without_code)
    collapsed = " ".join(plain.split())
    if len(collapsed) > max_chars:
        return collapsed[:max_chars].rsplit(" ", 1)[0]
    return collapsed


def _find_audio_player() -> str | None:
    for binary in ("pw-play", "paplay", "aplay"):
        path = shutil.which(binary)
        if path:
            return path
    return None


class LocalSpeechSynthesizer(BaseSpeechSynthesizer):
    """Offline text-to-speech synthesizer backed by piper or espeak-ng/espeak."""

    def __init__(
        self,
        backend: str = "auto",
        model_path: Path | str | None = None,
        language: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        normalized_backend = backend.strip().lower()
        if normalized_backend not in ("auto", "piper", "espeak"):
            raise ValueError(
                f"Unknown TTS backend '{backend}'. Supported: auto, piper, espeak."
            )
        self.backend = normalized_backend
        env_model = os.getenv("VAQUITA_PIPER_MODEL")
        raw_model = model_path if model_path is not None else env_model
        self.model_path: Path | None = Path(raw_model).expanduser() if raw_model else None
        self.language: str = (language or os.getenv("VAQUITA_VOICE_LANG") or "es").strip()
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def is_available(model_path: Path | str | None = None) -> bool:
        raw_model = model_path if model_path is not None else os.getenv("VAQUITA_PIPER_MODEL")
        piper_ready = (
            shutil.which("piper") is not None
            and raw_model is not None
            and Path(raw_model).expanduser().is_file()
            and _find_audio_player() is not None
        )
        espeak_ready = (shutil.which("espeak-ng") or shutil.which("espeak")) is not None
        return piper_ready or espeak_ready

    def _speak_piper(self, clean_text: str) -> None:
        piper_bin = shutil.which("piper")
        if piper_bin is None:
            raise SpeechSynthesisError("'piper' binary is not installed.")
        if self.model_path is None or not self.model_path.is_file():
            raise SpeechSynthesisError(
                "Piper model file is not configured or does not exist (set VAQUITA_PIPER_MODEL)."
            )
        player_bin = _find_audio_player()
        if player_bin is None:
            raise SpeechSynthesisError(
                "No audio player found for Piper output (install pw-play, paplay, or aplay)."
            )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            synth = subprocess.run(
                [piper_bin, "--model", str(self.model_path), "--output_file", str(tmp_path)],
                input=clean_text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
            if synth.returncode != 0:
                err = synth.stderr.decode("utf-8", errors="replace").strip()
                raise SpeechSynthesisError(f"Piper synthesis failed ({synth.returncode}): {err}")

            play = subprocess.run(
                [player_bin, str(tmp_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
            if play.returncode != 0:
                err = play.stderr.decode("utf-8", errors="replace").strip()
                raise SpeechSynthesisError(f"Audio playback failed ({play.returncode}): {err}")
        except subprocess.TimeoutExpired as exc:
            raise SpeechSynthesisError("Speech synthesis timed out.") from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    def _speak_espeak(self, clean_text: str) -> None:
        binary = shutil.which("espeak-ng") or shutil.which("espeak")
        if binary is None:
            raise SpeechSynthesisError("Neither 'espeak-ng' nor 'espeak' is installed.")

        try:
            proc = subprocess.run(
                [binary, "-v", self.language, clean_text],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SpeechSynthesisError("espeak synthesis timed out.") from exc

        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SpeechSynthesisError(f"espeak synthesis failed ({proc.returncode}): {err}")

    def speak(self, text: str) -> None:
        clean_text = clean_text_for_speech(text)
        if not clean_text:
            return

        if self.backend == "piper":
            self._speak_piper(clean_text)
            return

        if self.backend == "espeak":
            self._speak_espeak(clean_text)
            return

        piper_ready = (
            shutil.which("piper") is not None
            and self.model_path is not None
            and self.model_path.is_file()
            and _find_audio_player() is not None
        )
        if piper_ready:
            self._speak_piper(clean_text)
            return

        if shutil.which("espeak-ng") or shutil.which("espeak"):
            self._speak_espeak(clean_text)
            return

        raise SpeechSynthesisError(
            "No local TTS backend available (install espeak-ng or configure piper with VAQUITA_PIPER_MODEL)."
        )
