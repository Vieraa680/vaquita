from collections.abc import Callable
from datetime import date
import os
from pathlib import Path
import sys

from vaquita.core.agent import VaquitaAgent, build_system_prompt
from vaquita.core.domotica import BaseSpotifyController, BaseTVController, TVControlError
from vaquita.core.fast_path import BaseFastPath
from vaquita.core.notifications import BaseNotifier
from vaquita.core.providers import (
    BaseLLMProvider,
    FallbackProvider,
    ProviderAuthError,
    ToolCall,
)
from vaquita.core.router import BaseIntentRouter, IntentRoute
from vaquita.core.voice import (
    BaseAudioRecorder,
    BaseAudioTranscriber,
    BaseSpeechSynthesizer,
    BaseWakeWordDetector,
    BaseWakeWordListener,
    TranscriptionError,
    WakeWordModelError,
)
from vaquita.infrastructure.android_tv import AndroidTVController
from vaquita.infrastructure.fast_path import LocalFastPath
from vaquita.infrastructure.host import detect_host
from vaquita.infrastructure.notifications import LinuxDesktopNotifier
from vaquita.infrastructure.openai_compat import OpenAICompatibleProvider
from vaquita.infrastructure.spotify import (
    DEFAULT_SPOTIFY_TOKEN_PATH,
    SpotifyConnectClient,
    SpotifyTokenStore,
)
from vaquita.infrastructure.voice import (
    GroqAudioTranscriber,
    LocalAudioRecorder,
    LocalSpeechSynthesizer,
    VoskAudioTranscriber,
)
from vaquita.infrastructure.vosk_wake import VoskWakeWordDetector
from vaquita.infrastructure.wake_word import LocalWakeWordListener
from vaquita.memory import (
    BaseMemory,
    BaseProfileStore,
    BaseSessionStore,
    EpisodicMemoryStore,
    SQLiteSessionStore,
    UserProfileStore,
)
from vaquita.neural.router import NeuralIntentRouter
from vaquita.tools.android_tv import AndroidTVControlTool
from vaquita.tools.base import BaseTool
from vaquita.tools.bash import BashTool
from vaquita.tools.desktop import (
    BrightnessControlTool,
    ClipboardTool,
    OpenTargetTool,
)
from vaquita.tools.files import (
    EditFileTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from vaquita.tools.media import MediaControlTool
from vaquita.tools.memory import (
    RecallMemoryTool,
    RememberFactTool,
    SaveEpisodeTool,
)
from vaquita.tools.reminders import (
    BaseReminderStore,
    CancelReminderTool,
    ListRemindersTool,
    SQLiteReminderStore,
    SetReminderTool,
)
from vaquita.tools.spotify import SpotifyControlTool


def create_router(
    model_path: str | None = None,
    dataset_path: str | None = None,
    auto_train: bool = True,
) -> BaseIntentRouter:
    return NeuralIntentRouter.from_path_or_seed(
        model_path=model_path,
        dataset_path=dataset_path,
        auto_train=auto_train,
    )


def create_profile_store(path: Path | str | None = None) -> BaseProfileStore:
    return UserProfileStore(path=path)


def create_episodic_memory(db_path: Path | str | None = None) -> BaseMemory:
    return EpisodicMemoryStore(db_path=db_path)


def create_session_store(db_path: Path | str | None = None) -> BaseSessionStore:
    return SQLiteSessionStore(db_path=db_path)


def create_reminder_store(db_path: Path | str | None = None) -> BaseReminderStore:
    return SQLiteReminderStore(db_path=db_path)


def create_notifier() -> BaseNotifier:
    return LinuxDesktopNotifier()


def create_audio_recorder(sample_rate: int = 16000) -> BaseAudioRecorder:
    return LocalAudioRecorder(sample_rate=sample_rate)


def create_synthesizer(
    backend: str | None = None,
    model_path: str | None = None,
    language: str | None = None,
) -> BaseSpeechSynthesizer | None:
    selected = (backend or os.getenv("VAQUITA_TTS_BACKEND") or "auto").lower()

    if selected in ("piper", "espeak"):
        return LocalSpeechSynthesizer(
            backend=selected,
            model_path=model_path,
            language=language,
        )

    if selected == "auto":
        if not LocalSpeechSynthesizer.is_available(model_path=model_path):
            return None
        return LocalSpeechSynthesizer(
            backend="auto",
            model_path=model_path,
            language=language,
        )

    raise ValueError(f"Unknown TTS backend '{selected}'. Supported: auto, piper, espeak.")


def create_transcriber(
    api_key: str | None = None,
    backend: str | None = None,
    model_path: str | None = None,
) -> BaseAudioTranscriber | None:
    selected = (backend or os.getenv("VAQUITA_TRANSCRIBER") or "auto").lower()

    if selected == "vosk":
        return VoskAudioTranscriber(model_path=model_path)

    if selected == "groq":
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            return None
        return GroqAudioTranscriber(api_key=key)

    if selected == "auto":
        key = api_key or os.getenv("GROQ_API_KEY")
        if key:
            return GroqAudioTranscriber(api_key=key)
        try:
            return VoskAudioTranscriber(model_path=model_path)
        except (TranscriptionError, WakeWordModelError, OSError):
            return None

    raise ValueError(f"Unknown transcriber backend '{selected}'. Supported: auto, groq, vosk.")


def create_wake_word_listener(
    transcriber: BaseAudioTranscriber | None = None,
    detector: BaseWakeWordDetector | None = None,
    energy_threshold: float = 300.0,
    backend: str = "auto",
    model_path: str | None = None,
) -> BaseWakeWordListener | None:
    if detector is not None:
        return LocalWakeWordListener(
            detector=detector,
            energy_threshold=energy_threshold,
        )

    selected = (backend or os.getenv("VAQUITA_WAKE_BACKEND") or "auto").lower()

    if selected == "vosk":
        vosk_detector = VoskWakeWordDetector(model_path=model_path)
        return LocalWakeWordListener(
            detector=vosk_detector,
            energy_threshold=energy_threshold,
        )

    if selected == "transcriber":
        resolved_transcriber = transcriber or create_transcriber()
        if resolved_transcriber is None:
            return None
        return LocalWakeWordListener(
            transcriber=resolved_transcriber,
            energy_threshold=energy_threshold,
        )

    if selected == "auto":
        try:
            vosk_detector = VoskWakeWordDetector(model_path=model_path)
            return LocalWakeWordListener(
                detector=vosk_detector,
                energy_threshold=energy_threshold,
            )
        except WakeWordModelError:
            resolved_transcriber = transcriber or create_transcriber()
            if resolved_transcriber is None:
                return None
            return LocalWakeWordListener(
                transcriber=resolved_transcriber,
                energy_threshold=energy_threshold,
            )

    raise ValueError(f"Unknown wake word backend '{selected}'. Supported: auto, vosk, transcriber.")


def _build_single_provider(selected: str) -> BaseLLMProvider:
    if selected == "groq":
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ProviderAuthError(
                "GROQ_API_KEY is not configured.\n"
                "Please add GROQ_API_KEY to your .env file or environment variables."
            )
        model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        return OpenAICompatibleProvider(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )

    if selected == "nvidia":
        api_key = os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ProviderAuthError(
                "NVIDIA_API_KEY is not configured.\n"
                "Please add NVIDIA_API_KEY to your .env file or environment variables."
            )
        model = os.getenv("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")
        base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
        return OpenAICompatibleProvider(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )

    if selected == "llamacpp":
        return OpenAICompatibleProvider(
            api_key=os.getenv("LLAMACPP_API_KEY", ""),
            base_url=os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1"),
            model=os.getenv("LLAMACPP_MODEL", "local-model"),
            temperature=0.15,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            require_api_key=False,
        )

    if selected == "openai_compat":
        return OpenAICompatibleProvider(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )

    raise ValueError(f"Unknown provider '{selected}'. Supported: groq, nvidia, llamacpp, openai_compat.")


def create_provider(
    provider_name: str | None = None,
    fallback_provider_name: str | None = None,
) -> BaseLLMProvider:
    selected = (provider_name or os.getenv("VAQUITA_PROVIDER") or "groq").lower()
    raw_fallback = fallback_provider_name if fallback_provider_name is not None else os.getenv("VAQUITA_FALLBACK_PROVIDER")
    fallback_selected = raw_fallback.strip().lower() if raw_fallback and raw_fallback.strip() else None

    primary = _build_single_provider(selected)
    if fallback_selected and fallback_selected != selected:
        fallback = _build_single_provider(fallback_selected)
        return FallbackProvider(
            primary=primary,
            fallback=fallback,
            on_fallback=lambda exc: print(
                f"[provider] Primary '{selected}' failed ({exc}); falling back to '{fallback_selected}'.",
                file=sys.stderr,
            ),
        )
    return primary


def create_spotify_controller(
    client_id: str | None = None,
    token_path: Path | str | None = None,
    default_device: str | None = None,
) -> BaseSpotifyController | None:
    resolved_client = (client_id or os.getenv("SPOTIFY_CLIENT_ID") or "").strip()
    resolved_token_path = Path(token_path) if token_path is not None else DEFAULT_SPOTIFY_TOKEN_PATH
    if not resolved_client and not resolved_token_path.is_file():
        return None
    return SpotifyConnectClient(
        client_id=resolved_client or None,
        token_store=SpotifyTokenStore(path=resolved_token_path),
        default_device=default_device,
    )


def create_android_tv_controller(host: str | None = None) -> BaseTVController | None:
    raw_host = host if host is not None else os.getenv("VAQUITA_ANDROID_TV_HOST", "")
    if not raw_host or not raw_host.strip():
        return None
    try:
        return AndroidTVController(host=raw_host)
    except TVControlError:
        return None


def create_fast_path(
    enable_media_tools: bool = False,
    enable_desktop_tools: bool = False,
    spotify_controller: BaseSpotifyController | None = None,
    tv_controller: BaseTVController | None = None,
) -> BaseFastPath:
    media_handler: Callable[[str, int | None], str] | None = None
    brightness_handler: Callable[[str, int | None], str] | None = None
    clipboard_handler: Callable[[str, str | None], str] | None = None
    spotify_handler: Callable[[str, str | None], str] | None = None
    if enable_media_tools:
        media_tool = MediaControlTool()

        def _handle_media(action: str, value: int | None) -> str:
            return media_tool.execute(action=action, value=value)

        media_handler = _handle_media
    if spotify_controller is not None:
        spotify_tool = SpotifyControlTool(spotify_controller, tv_controller=tv_controller)

        def _handle_spotify(action: str, device: str | None) -> str:
            return spotify_tool.execute(action=action, device=device)

        spotify_handler = _handle_spotify
    if enable_desktop_tools:
        brightness_tool = BrightnessControlTool()
        clipboard_tool = ClipboardTool()

        def _handle_brightness(action: str, value: int | None) -> str:
            return brightness_tool.execute(action=action, value=value)

        def _handle_clipboard(action: str, text: str | None) -> str:
            return clipboard_tool.execute(action=action, text=text)

        brightness_handler = _handle_brightness
        clipboard_handler = _handle_clipboard
    return LocalFastPath(
        media_handler=media_handler,
        brightness_handler=brightness_handler,
        clipboard_handler=clipboard_handler,
        spotify_handler=spotify_handler,
    )


def _today_iso() -> str:
    return date.today().isoformat()


def create_agent(
    provider_name: str | None = None,
    provider: BaseLLMProvider | None = None,
    tools: list[BaseTool] | None = None,
    auto_approve: bool = False,
    confirm_fn: Callable[[str], bool] | None = None,
    on_tool_execute: Callable[[ToolCall], None] | None = None,
    system_prompt: str | None = None,
    router: BaseIntentRouter | None = None,
    enable_router: bool = False,
    on_intent: Callable[[IntentRoute], None] | None = None,
    profile_store: BaseProfileStore | None = None,
    episodic_memory: BaseMemory | None = None,
    enable_memory: bool = False,
    fast_path: BaseFastPath | None = None,
    enable_fast_path: bool = False,
    reminder_store: BaseReminderStore | None = None,
    enable_reminders: bool = False,
    enable_file_tools: bool = False,
    enable_media_tools: bool = False,
    enable_desktop_tools: bool = False,
    enable_domotica_tools: bool = False,
    spotify_controller: BaseSpotifyController | None = None,
    tv_controller: BaseTVController | None = None,
) -> VaquitaAgent:
    resolved_provider = provider or create_provider(provider_name=provider_name)
    resolved_confirm = None if auto_approve else confirm_fn

    resolved_profile = profile_store
    resolved_episodic = episodic_memory
    if enable_memory:
        if resolved_profile is None:
            resolved_profile = create_profile_store()
        if resolved_episodic is None:
            resolved_episodic = create_episodic_memory()

    resolved_spotify = spotify_controller
    resolved_tv = tv_controller
    if enable_domotica_tools:
        if resolved_spotify is None:
            resolved_spotify = create_spotify_controller()
        if resolved_tv is None:
            resolved_tv = create_android_tv_controller()

    if tools is not None:
        resolved_tools = list(tools)
    else:
        resolved_tools = [BashTool(confirm_fn=resolved_confirm)]
        if resolved_profile is not None:
            resolved_tools.append(RememberFactTool(resolved_profile))
        if resolved_episodic is not None:
            resolved_tools.extend(
                [
                    SaveEpisodeTool(resolved_episodic),
                    RecallMemoryTool(resolved_episodic),
                ]
            )
        if enable_reminders:
            resolved_reminders = reminder_store or create_reminder_store()
            resolved_tools.extend(
                [
                    SetReminderTool(resolved_reminders),
                    ListRemindersTool(resolved_reminders),
                    CancelReminderTool(resolved_reminders),
                ]
            )
        if enable_file_tools:
            resolved_tools.extend(
                [
                    ReadFileTool(),
                    SearchFilesTool(),
                    WriteFileTool(confirm_fn=resolved_confirm),
                    EditFileTool(confirm_fn=resolved_confirm),
                ]
            )
        if enable_media_tools:
            resolved_tools.append(MediaControlTool())
        if enable_desktop_tools:
            resolved_tools.extend(
                [
                    ClipboardTool(),
                    OpenTargetTool(),
                    BrightnessControlTool(),
                ]
            )
        if resolved_spotify is not None:
            resolved_tools.append(SpotifyControlTool(resolved_spotify, tv_controller=resolved_tv))
        if resolved_tv is not None:
            resolved_tools.append(AndroidTVControlTool(resolved_tv, confirm_fn=resolved_confirm))

    if system_prompt is not None:
        resolved_system_prompt = system_prompt
        resolved_date_provider: Callable[[], str] | None = None
    else:
        resolved_system_prompt = build_system_prompt(detect_host().format_context())
        resolved_date_provider = _today_iso

    resolved_router = router
    if resolved_router is None and enable_router:
        resolved_router = create_router()

    resolved_fast_path = fast_path
    if resolved_fast_path is None and enable_fast_path:
        resolved_fast_path = create_fast_path(
            enable_media_tools=enable_media_tools,
            enable_desktop_tools=enable_desktop_tools,
            spotify_controller=resolved_spotify,
            tv_controller=resolved_tv,
        )

    return VaquitaAgent(
        provider=resolved_provider,
        tools=resolved_tools,
        system_prompt=resolved_system_prompt,
        on_tool_execute=on_tool_execute,
        router=resolved_router,
        on_intent=on_intent,
        fast_path=resolved_fast_path,
        episodic_memory=resolved_episodic,
        profile_store=resolved_profile,
        date_provider=resolved_date_provider,
    )
