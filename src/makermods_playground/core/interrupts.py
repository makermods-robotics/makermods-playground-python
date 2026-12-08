"""SIGINT and SIGTERM as a threading.Event, so they can end a motion without interrupting its cleanup."""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager

RELAY_POLL_S = 0.02
DEFAULTS = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}


@contextmanager
def stop_on_signals(event: threading.Event, defaults_only: bool = False):
    """Until the block ends, SIGINT and SIGTERM set ``event`` instead of raising KeyboardInterrupt or ending the
    process. Only in the main thread, where Python runs signal handlers. With ``defaults_only``, a signal that some
    other code already handles is left to that handler.

    The handler only appends to a list; a relay thread sets ``event``. Event.set() takes a lock, and a second signal
    arriving inside the first handler's set() would deadlock the main thread on that lock."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught: list = []
    previous = {sig: signal.signal(sig, lambda *_: caught.append(True)) for sig, default in DEFAULTS.items()
                if not defaults_only or signal.getsignal(sig) is default}
    if not previous:
        yield
        return
    over = threading.Event()

    def relay():
        while not over.wait(RELAY_POLL_S):
            if caught:
                event.set()
                return

    try:
        threading.Thread(target=relay, daemon=True, name="signal-relay").start()
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        over.set()
        if caught:
            event.set()
