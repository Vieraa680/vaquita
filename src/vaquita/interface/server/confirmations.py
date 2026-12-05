from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import threading
import uuid


@dataclass
class _PendingConfirmation:
    command: str
    event: threading.Event
    approved: bool = False


class ConfirmationBroker:
    """Thread-safe broker bridging tool confirmation requests with SSE/HTTP clients."""

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = max(0.1, timeout_seconds)
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingConfirmation] = {}
        self._local = threading.local()

    @contextmanager
    def bind_emitter(
        self,
        emitter: Callable[[str, str, float], None],
    ) -> Iterator[None]:
        previous = getattr(self._local, "emitter", None)
        self._local.emitter = emitter
        try:
            yield
        finally:
            self._local.emitter = previous

    def request_confirmation(self, command: str) -> bool:
        emitter: Callable[[str, str, float], None] | None = getattr(self._local, "emitter", None)
        if emitter is None:
            return False

        token = uuid.uuid4().hex[:12]
        pending = _PendingConfirmation(command=command, event=threading.Event())
        with self._lock:
            self._pending[token] = pending

        try:
            emitter(token, command, self.timeout_seconds)
            pending.event.wait(timeout=self.timeout_seconds)
            return pending.approved
        finally:
            with self._lock:
                self._pending.pop(token, None)

    def resolve(self, token: str, approved: bool) -> bool:
        with self._lock:
            pending = self._pending.get(token)
            if pending is None:
                return False
            pending.approved = approved
            pending.event.set()
            return True
