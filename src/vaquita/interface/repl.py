import sys

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import ProviderError, StreamingLLMProvider
from vaquita.core.router import TeachableIntentRouter
from vaquita.core.voice import BaseSpeechSynthesizer
from vaquita.interface.daemon_client import maybe_speak


def teach_intent(
    intent: str,
    text: str,
    router: object | None = None,
) -> int:
    from vaquita.factory import create_router

    clean_intent = intent.strip()
    clean_text = text.strip()
    if not clean_intent or not clean_text:
        print("Error: intent and text must not be empty.", file=sys.stderr)
        return 1

    target_router = router if isinstance(router, TeachableIntentRouter) else create_router()
    if not isinstance(target_router, TeachableIntentRouter):
        print("Error: active router does not support continuous learning.", file=sys.stderr)
        return 1

    target_router.add_samples([(clean_text, clean_intent)], retrain=True)
    print(f"[router] Aprendido: '{clean_text}' -> {clean_intent}")
    return 0


def execute_and_print(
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
        maybe_speak(response, synthesizer)
        return

    response = agent.run(prompt)
    print(response)
    maybe_speak(response, synthesizer)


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
            teach_intent(parts[1].strip(), parts[2].strip(), router=agent.router)
            continue

        try:
            execute_and_print(agent, user_input, synthesizer=synthesizer)
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
