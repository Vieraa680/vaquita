from typing import Protocol, runtime_checkable


@runtime_checkable
class BaseNotifier(Protocol):
    def notify(self, title: str, message: str) -> bool: ...
