"""Cooperative cancellation for pipeline runs and in-flight LLM streams."""

from __future__ import annotations

import signal
import threading

_cancel_requested = threading.Event()
_handlers_installed = False


class PipelineCancelled(Exception):
    """Raised when SIGTERM/SIGINT requests cooperative shutdown."""


def is_cancelled() -> bool:
    return _cancel_requested.is_set()


def request_cancel() -> None:
    _cancel_requested.set()


def install_signal_handlers() -> None:
    """Register SIGTERM/SIGINT handlers that set the process-local cancel flag."""
    global _handlers_installed
    if _handlers_installed:
        return

    def _handler(signum: int, frame: object) -> None:
        _cancel_requested.set()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    _handlers_installed = True
