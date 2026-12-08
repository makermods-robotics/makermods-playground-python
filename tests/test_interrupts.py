import signal
import subprocess
import sys
import threading

import pytest

from makermods_playground.core.interrupts import stop_on_signals

SECOND_SIGNAL_WHILE_SETTING = """
import signal, sys, threading
from makermods_playground.core import cli, interrupts

signal.signal(signal.SIGINT, signal.default_int_handler)   # a CI runner may start this with SIGINT ignored

class SignalledAgainWhileSetting(threading.Event):
    armed = True

    def set(self):
        with self._cond:
            if SignalledAgainWhileSetting.armed:
                SignalledAgainWhileSetting.armed = False
                signal.raise_signal(signal.SIGINT)   # a handler that set this event here would wait on this lock
        super().set()

if sys.argv[1] == "cli":
    threading.Event = SignalledAgainWhileSetting
    with cli.signals() as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop.wait(5)
else:
    stop = SignalledAgainWhileSetting()
    with interrupts.stop_on_signals(stop, defaults_only=True):
        signal.raise_signal(signal.SIGINT)
        assert stop.wait(5)
print("ok")
"""


@pytest.mark.parametrize("path", ["cli", "defaults-only"])
def test_a_second_signal_while_the_stop_is_being_set_does_not_hang(path):
    done = subprocess.run([sys.executable, "-c", SECOND_SIGNAL_WHILE_SETTING, path], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_signals_set_the_event_and_the_handlers_come_back():
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    stop = threading.Event()
    with stop_on_signals(stop):
        signal.raise_signal(signal.SIGTERM)
        assert stop.wait(5)
    assert {sig: signal.getsignal(sig) for sig in before} == before


def test_defaults_only_leaves_a_programs_own_handler_alone():
    heard = []
    previous = signal.signal(signal.SIGINT, lambda *_: heard.append(1))
    try:
        stop = threading.Event()
        with stop_on_signals(stop, defaults_only=True):
            signal.raise_signal(signal.SIGINT)
        assert heard == [1] and not stop.is_set()
    finally:
        signal.signal(signal.SIGINT, previous)
