import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from dotenv import load_dotenv

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import (
    ProviderAuthError,
    ProviderError,
    StreamingLLMProvider,
    ToolCall,
)
from vaquita.core.router import IntentRoute
from vaquita.core.voice import (
    BaseSpeechSynthesizer,
    BaseWakeWordListener,
    SpeechSynthesisError,
    WakeWordEvent,
    WakeWordModelError,
)


def _trigger_hud(action: str = "toggle") -> bool:
    import subprocess
    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:8766/{action}",
            data=action.encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.8):
            return True
    except (urllib.error.URLError, OSError):
        root = Path(__file__).resolve().parents[3]
        for rel in (
            "desktop/src-tauri/target/debug/vaquita-desktop",
            "desktop/src-tauri/target/release/vaquita-desktop",
        ):
            binary = root / rel
            if binary.exists():
                subprocess.Popen([str(binary)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
        return False


def _log_intent(route: IntentRoute) -> None:
    if route.is_confident and route.intent != "unknown":
        print(f"[router] {route.intent} ({route.confidence:.0%})")


def _log_tool_call(call: ToolCall) -> None:
    cmd = call.arguments.get("command", "")
    if cmd:
        print(f"[{call.name}] {cmd}")
    else:
        print(f"[{call.name}] {call.arguments}")


def _confirm_command(command: str) -> bool:
    try:
        ans = input(f"Confirm execution of '{command}'? [y/N]: ").strip().lower()
        return ans in ("y", "yes", "s", "si", "sí")
    except (KeyboardInterrupt, EOFError):
        print()
        return False


def _reject_mutating_in_daemon(command: str) -> bool:
    print(
        f"[daemon] Blocked mutating command '{command}' (start with --yes to auto-approve).",
        file=sys.stderr,
    )
    return False


def build_agent(
    provider_name: str | None = None,
    auto_approve: bool = False,
    enable_router: bool = True,
    enable_memory: bool = True,
    enable_fast_path: bool = True,
    enable_reminders: bool = True,
    enable_file_tools: bool = True,
    enable_media_tools: bool = True,
    enable_desktop_tools: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
    reminder_store: object | None = None,
    router: object | None = None,
    profile_store: object | None = None,
    episodic_memory: object | None = None,
) -> VaquitaAgent:
    from vaquita.core.router import BaseIntentRouter
    from vaquita.factory import create_agent
    from vaquita.memory.base import BaseMemory, BaseProfileStore
    from vaquita.tools.reminders import BaseReminderStore

    resolved_confirm = None if auto_approve else (confirm_fn or _confirm_command)
    resolved_reminders = reminder_store if isinstance(reminder_store, BaseReminderStore) else None
    resolved_router = router if isinstance(router, BaseIntentRouter) else None
    resolved_profile = profile_store if isinstance(profile_store, BaseProfileStore) else None
    resolved_episodic = episodic_memory if isinstance(episodic_memory, BaseMemory) else None
    return create_agent(
        provider_name=provider_name,
        confirm_fn=resolved_confirm,
        on_tool_execute=_log_tool_call,
        router=resolved_router,
        enable_router=enable_router,
        on_intent=_log_intent,
        profile_store=resolved_profile,
        episodic_memory=resolved_episodic,
        enable_memory=enable_memory,
        enable_fast_path=enable_fast_path,
        reminder_store=resolved_reminders,
        enable_reminders=enable_reminders,
        enable_file_tools=enable_file_tools,
        enable_media_tools=enable_media_tools,
        enable_desktop_tools=enable_desktop_tools,
    )


def _resolve_synthesizer(enabled: bool) -> BaseSpeechSynthesizer | None:
    if not enabled:
        return None
    from vaquita.factory import create_synthesizer

    synthesizer = create_synthesizer()
    if synthesizer is None:
        print(
            "[tts] No local TTS backend available (install espeak-ng or configure piper).",
            file=sys.stderr,
        )
    return synthesizer


def _maybe_speak(text: str, synthesizer: BaseSpeechSynthesizer | None) -> None:
    if synthesizer is None or not text.strip():
        return
    try:
        synthesizer.speak(text)
    except SpeechSynthesisError as exc:
        print(f"[tts] Error: {exc}", file=sys.stderr)


def _post_daemon_confirm(base_url: str, token: str, approved: bool) -> None:
    confirm_req = urllib.request.Request(
        f"{base_url}/api/confirm",
        data=json.dumps({"token": token, "approved": approved}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(confirm_req, timeout=5.0):
            return
    except (urllib.error.URLError, OSError):
        return


def _try_daemon_stream(
    host: str,
    port: int,
    prompt: str,
    requested_provider: str | None = None,
    synthesizer: BaseSpeechSynthesizer | None = None,
    auto_approve: bool = False,
    session_id: str | None = None,
) -> int | None:
    base_url = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=0.15) as health_resp:
            if health_resp.status != 200:
                return None
            health = json.loads(health_resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None

    if not isinstance(health, dict) or health.get("status") != "ok":
        return None

    daemon_provider = health.get("provider")
    if (
        requested_provider is not None
        and isinstance(daemon_provider, str)
        and daemon_provider.lower() != requested_provider.lower()
    ):
        return None

    stream_body: dict[str, object] = {"prompt": prompt}
    if session_id:
        stream_body["session_id"] = session_id
    else:
        stream_body["ephemeral"] = True

    req = urllib.request.Request(
        f"{base_url}/api/chat/stream",
        data=json.dumps(stream_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    streamed = False
    current_event = "message"
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:].strip())
                if current_event == "token":
                    token = str(payload.get("token", ""))
                    if token:
                        streamed = True
                        print(token, end="", flush=True)
                elif current_event == "tool_call":
                    tool_name = str(payload.get("name", "tool"))
                    args_obj = payload.get("arguments")
                    cmd = args_obj.get("command", "") if isinstance(args_obj, dict) else ""
                    detail = cmd if cmd else args_obj
                    print(f"[{tool_name}] {detail}")
                elif current_event == "confirm_required":
                    confirm_token = str(payload.get("token", ""))
                    command = str(payload.get("command", ""))
                    approved = True if auto_approve else _confirm_command(command)
                    if confirm_token:
                        _post_daemon_confirm(base_url, confirm_token, approved)
                elif current_event == "done":
                    final_text = str(payload.get("response", ""))
                    if streamed:
                        print()
                    elif final_text:
                        print(final_text)
                    _maybe_speak(final_text, synthesizer)
                    return 0
                elif current_event == "error":
                    if streamed:
                        print()
                    print(f"Error: {payload.get('error', 'Unknown daemon error')}", file=sys.stderr)
                    return 1
    except (urllib.error.URLError, OSError, ValueError):
        return None

    return 0 if streamed else None


def _teach_intent(
    intent: str,
    text: str,
    router: object | None = None,
) -> int:
    from vaquita.factory import create_router
    from vaquita.neural.router import NeuralIntentRouter

    clean_intent = intent.strip()
    clean_text = text.strip()
    if not clean_intent or not clean_text:
        print("Error: intent and text must not be empty.", file=sys.stderr)
        return 1

    target_router = router if isinstance(router, NeuralIntentRouter) else create_router()
    if not isinstance(target_router, NeuralIntentRouter):
        print("Error: active router does not support continuous learning.", file=sys.stderr)
        return 1

    target_router.add_samples([(clean_text, clean_intent)], retrain=True)
    print(f"[router] Aprendido: '{clean_text}' -> {clean_intent}")
    return 0


def _execute_and_print(
    agent: VaquitaAgent,
    prompt: str,
    synthesizer: BaseSpeechSynthesizer | None = None,
) -> None:
    if isinstance(agent, VaquitaAgent) and isinstance(agent.provider, StreamingLLMProvider):
        streamed = False

        def on_token(token: str) -> None:
            nonlocal streamed
            streamed = True
            print(token, end="", flush=True)

        response = agent.run_stream(prompt, on_token=on_token)
        if streamed:
            print()
        elif response:
            print(response)
        _maybe_speak(response, synthesizer)
        return

    response = agent.run(prompt)
    print(response)
    _maybe_speak(response, synthesizer)


def run_interactive(
    agent: VaquitaAgent,
    synthesizer: BaseSpeechSynthesizer | None = None,
) -> None:
    print("Vaquita - Terminal Assistant (type 'exit' to quit, 'clear' to reset history)")
    while True:
        try:
            user_input = input("vaquita> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() in ("clear", "reset"):
            agent.reset()
            print("Session history cleared.")
            continue
        if user_input.lower().startswith("/teach "):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3 or not parts[2].strip():
                print("Uso: /teach <intent> <frase>", file=sys.stderr)
                continue
            _teach_intent(parts[1].strip(), parts[2].strip(), router=agent.router)
            continue

        try:
            _execute_and_print(agent, user_input, synthesizer=synthesizer)
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)


def load_configuration() -> None:
    load_dotenv()

    user_config = Path.home() / ".config" / "vaquita" / ".env"
    if user_config.is_file():
        load_dotenv(user_config)

    repo_env = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    if repo_env.is_file():
        load_dotenv(repo_env)


def _init_wake_listener(args: argparse.Namespace) -> BaseWakeWordListener | None:
    from vaquita.factory import create_wake_word_listener

    listener = create_wake_word_listener(
        energy_threshold=args.energy_threshold,
        backend=args.wake_backend,
        model_path=args.wake_model,
    )
    if listener is None:
        raise WakeWordModelError(
            "No hay backend de Wake Word disponible (instalá vosk o configurá GROQ_API_KEY)."
        )
    return listener


def _run_serve(args: argparse.Namespace) -> int:
    from vaquita.factory import (
        create_episodic_memory,
        create_profile_store,
        create_reminder_store,
        create_router,
    )
    from vaquita.interface.server import ConfirmationBroker, ServerError, VaquitaServer

    profile_store = create_profile_store() if args.memory else None
    episodic_memory = create_episodic_memory() if args.memory else None
    shared_router = create_router() if args.router else None
    reminder_store = create_reminder_store()
    confirmation_broker = ConfirmationBroker()
    active_provider = args.provider or os.getenv("VAQUITA_PROVIDER") or "groq"
    server = VaquitaServer(
        agent_factory=lambda: build_agent(
            provider_name=args.provider,
            auto_approve=args.yes,
            enable_router=args.router,
            enable_memory=args.memory,
            confirm_fn=confirmation_broker.request_confirmation,
            reminder_store=reminder_store,
            router=shared_router,
            profile_store=profile_store,
            episodic_memory=episodic_memory,
        ),
        profile_store=profile_store,
        host=args.host,
        port=args.port,
        provider_name=active_provider,
        reminder_store=reminder_store,
        confirmation_broker=confirmation_broker,
    )

    try:
        server.prepare()
    except ServerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    wake_listener: BaseWakeWordListener | None = None
    if args.listen:
        try:
            wake_listener = _init_wake_listener(args)
        except WakeWordModelError as exc:
            print(f"Error de Wake Word: {exc}", file=sys.stderr)
            server.stop()
            return 1

        if wake_listener is not None:
            def on_wake_serve(evt: WakeWordEvent) -> None:
                print(f"\n[wake] Detectado: '{evt.wake_word}' (comando: '{evt.command}')")
                if not _trigger_hud("show"):
                    print(
                        "HUD desktop binary not found. Compile it with 'cargo build --manifest-path desktop/src-tauri/Cargo.toml'.",
                        file=sys.stderr,
                    )

            wake_listener.start(on_wake_serve)
            print("[wake] Daemon activo (escuchando 'Vaquita' en micrófono)...")

    try:
        server.serve_forever()
    finally:
        if wake_listener is not None:
            wake_listener.stop()
    return 0


def _run_listen(args: argparse.Namespace) -> int:
    import threading

    try:
        wake_listener = _init_wake_listener(args)
    except WakeWordModelError as exc:
        print(f"Error de Wake Word: {exc}", file=sys.stderr)
        return 1

    if wake_listener is None:
        return 1

    active_agent: VaquitaAgent | None = None
    synthesizer = _resolve_synthesizer(args.speak)

    def on_wake_cli(evt: WakeWordEvent) -> None:
        nonlocal active_agent
        print(f"\n[wake] Detectado: '{evt.wake_word}' (comando: '{evt.command or 'abriendo ventana...'}')")
        _trigger_hud("show")

        if evt.command:
            if active_agent is None:
                active_agent = build_agent(
                    provider_name=args.provider,
                    auto_approve=args.yes,
                    enable_router=args.router,
                    enable_memory=args.memory,
                    confirm_fn=_reject_mutating_in_daemon,
                )
            try:
                resp = active_agent.run(evt.command)
                print(f"\n[vaquita] {resp}\n")
                _maybe_speak(resp, synthesizer)
            except Exception as exc:
                print(f"Error procesando comando: {exc}", file=sys.stderr)

    wake_listener.start(on_wake_cli)
    print("[wake] Escuchando Wake Word 'Vaquita' en micrófono... (Ctrl+C para detener)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nDeteniendo Wake Word listener...")
        wake_listener.stop()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from vaquita.interface.server import get_package_version

    load_configuration()

    parser = argparse.ArgumentParser(
        prog="vaquita",
        description="Virtual Assistant Query & Utility Interface for Terminal Automation",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_package_version()}",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve modifying commands without interactive confirmation.",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "nvidia", "llamacpp", "openai_compat"],
        help="LLM provider to use (overrides VAQUITA_PROVIDER env var).",
    )
    parser.add_argument(
        "--router",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable local neural intent routing (default: enabled).",
    )
    parser.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable persistent user memory (default: enabled).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run Vaquita as a local background HTTP daemon for desktop/mobile clients.",
    )
    parser.add_argument(
        "--install-service",
        action="store_true",
        help="Install and enable the systemd --user daemon service.",
    )
    parser.add_argument(
        "--hud",
        "--toggle",
        dest="hud",
        action="store_true",
        help="Toggle or launch the desktop assistant window (ideal for Hyprland/Wayland shortcuts).",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Record a voice command from microphone and process it directly.",
    )
    parser.add_argument(
        "--speak",
        action="store_true",
        help="Speak responses aloud using local offline TTS (piper or espeak-ng).",
    )
    parser.add_argument(
        "--voice-duration",
        type=float,
        default=4.0,
        help="Duration in seconds for voice command capture (default: 4.0).",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Continuously listen for the local wake word 'Vaquita' in background.",
    )
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=300.0,
        help="Audio energy (RMS) threshold for speech activity detection (default: 300.0).",
    )
    parser.add_argument(
        "--wake-backend",
        choices=["auto", "vosk", "transcriber"],
        default="auto",
        help="Wake word detection backend (default: auto, prefers offline vosk).",
    )
    parser.add_argument(
        "--wake-model",
        type=str,
        default=None,
        help="Optional path to a local Vosk model directory.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for the local HTTP daemon (default: 8765).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address for the local HTTP daemon (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--no-daemon",
        action="store_true",
        help="Bypass any running local Vaquita daemon and run standalone.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Named daemon session ID to keep conversation history across CLI calls.",
    )
    parser.add_argument(
        "--teach",
        nargs=2,
        metavar=("INTENT", "TEXT"),
        default=None,
        help="Teach the local intent router a new phrase and retrain.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Prompt to execute directly. If omitted, starts interactive mode.",
    )

    args, remaining = parser.parse_known_args(argv)

    if args.teach is not None:
        return _teach_intent(args.teach[0], args.teach[1])

    if args.install_service:
        from vaquita.infrastructure.systemd import SystemdServiceError, install_user_service

        try:
            unit_path = install_user_service(host=args.host, port=args.port)
        except SystemdServiceError as exc:
            print(f"Error installing service: {exc}", file=sys.stderr)
            return 1
        print(f"Installed and enabled systemd user service: {unit_path}")
        return 0

    if args.hud:
        if _trigger_hud("toggle"):
            return 0
        print("Desktop binary not found. Compile it with 'cargo build --manifest-path desktop/src-tauri/Cargo.toml'.", file=sys.stderr)
        return 1

    if args.serve:
        return _run_serve(args)

    if args.listen:
        return _run_listen(args)

    prompt_tokens = list(args.prompt) + remaining
    prompt_text = " ".join(prompt_tokens).strip()
    synthesizer = _resolve_synthesizer(args.speak)

    if prompt_text and not args.voice and not args.no_daemon and args.router and args.memory:
        daemon_exit = _try_daemon_stream(
            host=args.host,
            port=args.port,
            prompt=prompt_text,
            requested_provider=args.provider,
            synthesizer=synthesizer,
            auto_approve=args.yes,
            session_id=args.session,
        )
        if daemon_exit is not None:
            return daemon_exit

    try:
        agent = build_agent(
            provider_name=args.provider,
            auto_approve=args.yes,
            enable_router=args.router,
            enable_memory=args.memory,
        )
    except ProviderAuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        return 1

    if args.voice:
        from vaquita.core.voice import VoiceError
        from vaquita.factory import create_audio_recorder, create_transcriber

        transcriber = create_transcriber()
        if transcriber is None:
            print(
                "Error: Voice commands require GROQ_API_KEY or a local Vosk model.",
                file=sys.stderr,
            )
            return 1

        recorder = create_audio_recorder()
        print(f"[voice] Escuchando micrófono ({args.voice_duration:.1f}s)... Habla ahora.")
        try:
            audio_bytes = recorder.record(duration_seconds=args.voice_duration)
            transcribed = transcriber.transcribe(audio_bytes).strip()
        except VoiceError as exc:
            print(f"Error de captura de voz: {exc}", file=sys.stderr)
            return 1

        if not transcribed:
            print("[voice] No se detectó ningún comando de voz inteligible.")
            return 0

        print(f"[voice] Voz reconocida: \"{transcribed}\"")
        prompt_text = transcribed

    if prompt_text:
        try:
            _execute_and_print(agent, prompt_text, synthesizer=synthesizer)
            return 0
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    run_interactive(agent, synthesizer=synthesizer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
