import argparse
from collections.abc import Callable, Sequence
import os
from pathlib import Path
import sys
import threading

from dotenv import load_dotenv

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import (
    ProviderAuthError,
    ProviderError,
    ToolCall,
)
from vaquita.core.router import IntentRoute
from vaquita.core.voice import (
    BaseSpeechSynthesizer,
    BaseWakeWordListener,
    WakeWordEvent,
    WakeWordModelError,
)
from vaquita.interface.daemon_client import (
    maybe_speak as _maybe_speak,
    trigger_hud as _trigger_hud,
    try_daemon_stream,
)
from vaquita.interface.repl import (
    execute_and_print as _execute_and_print,
    run_interactive,
    teach_intent as _teach_intent,
)
from vaquita.logging_utils import configure_logging
from vaquita.version import get_package_version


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


def _try_daemon_stream(
    host: str,
    port: int,
    prompt: str,
    requested_provider: str | None = None,
    synthesizer: BaseSpeechSynthesizer | None = None,
    auto_approve: bool = False,
    session_id: str | None = None,
) -> int | None:
    return try_daemon_stream(
        host=host,
        port=port,
        prompt=prompt,
        confirm_fn=_confirm_command,
        requested_provider=requested_provider,
        synthesizer=synthesizer,
        auto_approve=auto_approve,
        session_id=session_id,
    )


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
    enable_domotica_tools: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
    reminder_store: object | None = None,
    router: object | None = None,
    profile_store: object | None = None,
    episodic_memory: object | None = None,
) -> VaquitaAgent:
    from vaquita.core.router import BaseIntentRouter
    from vaquita.factory import create_agent
    from vaquita.infrastructure.reminders import BaseReminderStore
    from vaquita.memory.base import BaseMemory, BaseProfileStore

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
        enable_domotica_tools=enable_domotica_tools,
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
        create_session_store,
    )
    from vaquita.interface.server import (
        ConfirmationBroker,
        ServerError,
        VaquitaServer,
        ensure_daemon_token,
    )

    profile_store = create_profile_store() if args.memory else None
    episodic_memory = create_episodic_memory() if args.memory else None
    session_store = create_session_store() if args.memory else None
    shared_router = create_router() if args.router else None
    reminder_store = create_reminder_store()
    confirmation_broker = ConfirmationBroker()
    active_provider = args.provider or os.getenv("VAQUITA_PROVIDER") or "groq"
    daemon_token = ensure_daemon_token()
    synthesizer = _resolve_synthesizer(args.speak)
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
        auth_token=daemon_token,
        session_store=session_store,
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
                if evt.command:
                    try:
                        reply = server.execute_prompt(evt.command, session_id="hud")
                        print(f"\n[vaquita] {reply}\n")
                        _maybe_speak(reply, synthesizer)
                    except ProviderError as exc:
                        print(f"[wake] Error procesando comando: {exc}", file=sys.stderr)

            wake_listener.start(on_wake_serve)
            print("[wake] Daemon activo (escuchando 'Vaquita' en micrófono)...")

    try:
        server.serve_forever()
    finally:
        if wake_listener is not None:
            wake_listener.stop()
    return 0


def _run_listen(args: argparse.Namespace) -> int:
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
            except ProviderError as exc:
                print(f"Error procesando comando: {exc}", file=sys.stderr)

    wake_listener.start(on_wake_cli)
    print("[wake] Escuchando Wake Word 'Vaquita' en micrófono... (Ctrl+C para detener)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nDeteniendo Wake Word listener...")
        wake_listener.stop()
    return 0


def _build_parser() -> argparse.ArgumentParser:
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
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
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
        "--uninstall-service",
        action="store_true",
        help="Disable and remove the systemd --user daemon service.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Check Vaquita configuration, daemon status, and Linux tool dependencies.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show running daemon status, active provider, uptime, and token telemetry.",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="List persisted daemon conversation sessions.",
    )
    parser.add_argument(
        "--delete-session",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Delete a persisted daemon conversation session by ID.",
    )
    parser.add_argument(
        "--spotify-login",
        action="store_true",
        help="Authorize Vaquita with Spotify Connect via OAuth 2.0 PKCE.",
    )
    parser.add_argument(
        "--spotify-logout",
        action="store_true",
        help="Remove saved local Spotify OAuth tokens.",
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_configuration()
    parser = _build_parser()
    args, remaining = parser.parse_known_args(argv)
    configure_logging(verbose=args.verbose)

    if args.teach is not None:
        return _teach_intent(args.teach[0], args.teach[1])

    if args.doctor:
        from vaquita.interface.ops import run_doctor

        return run_doctor(host=args.host, port=args.port)

    if args.status:
        from vaquita.interface.ops import run_status

        return run_status(host=args.host, port=args.port)

    if args.sessions:
        from vaquita.interface.ops import run_sessions_list

        return run_sessions_list(host=args.host, port=args.port)

    if args.delete_session is not None:
        from vaquita.interface.ops import run_session_delete

        return run_session_delete(host=args.host, port=args.port, session_id=args.delete_session)

    if args.spotify_login:
        from vaquita.core.domotica import SpotifyAuthError
        from vaquita.infrastructure.spotify import run_pkce_login

        try:
            run_pkce_login()
        except SpotifyAuthError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print("[spotify] Autorización completada y guardada en ~/.config/vaquita/spotify_tokens.json.")
        return 0

    if args.spotify_logout:
        from vaquita.infrastructure.spotify import SpotifyTokenStore

        if SpotifyTokenStore().clear():
            print("[spotify] Tokens locales eliminados.")
        else:
            print("[spotify] No había tokens guardados.")
        return 0

    if args.install_service:
        from vaquita.infrastructure.systemd import SystemdServiceError, install_user_service

        try:
            unit_path = install_user_service(
                host=args.host,
                port=args.port,
                listen=args.listen,
                speak=args.speak,
            )
        except SystemdServiceError as exc:
            print(f"Error installing service: {exc}", file=sys.stderr)
            return 1
        print(f"Installed and enabled systemd user service: {unit_path}")
        return 0

    if args.uninstall_service:
        from vaquita.infrastructure.systemd import SystemdServiceError, uninstall_user_service

        try:
            removed = uninstall_user_service()
        except SystemdServiceError as exc:
            print(f"Error uninstalling service: {exc}", file=sys.stderr)
            return 1
        if removed:
            print("Disabled and removed systemd user service.")
        else:
            print("No systemd user service found to remove.")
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
    except (ValueError, OSError) as exc:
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
