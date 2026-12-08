import signal
import subprocess
import sys
import threading
import types

import pytest
import sim

from makermods_playground.core import interrupts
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


class NoStart(threading.Thread):
    def start(self):
        raise RuntimeError("can't start new thread")


def no_relay(monkeypatch):
    monkeypatch.setattr(interrupts, "threading", types.SimpleNamespace(
        Thread=NoStart, Event=threading.Event, current_thread=threading.current_thread,
        main_thread=threading.main_thread))


@pytest.fixture
def default_sigterm():
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    yield
    signal.signal(signal.SIGTERM, previous)


def test_a_relay_that_cannot_start_stops_at_once_and_keeps_the_signals_caught(monkeypatch, default_sigterm):
    no_relay(monkeypatch)
    stop = threading.Event()
    with stop_on_signals(stop):
        assert stop.is_set()
        signal.raise_signal(signal.SIGTERM)          # would end this process with Python's default
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_a_run_whose_signal_relay_cannot_start_ends_at_rest_through_a_sigterm(monkeypatch, default_sigterm):
    from makermods_playground.core.config import Settings
    from makermods_playground.dream.runner import DreamRunner

    no_relay(monkeypatch)
    robot, _ = sim.sim_robot("metal", sides=("left", "right"), settings=Settings(record=False))
    robot.connect()
    robot.enable()                                    # already enabled when run() is called
    home = robot.stop
    robot.stop = lambda: (signal.raise_signal(signal.SIGTERM), home())[1]
    result = DreamRunner(robot, "x", settings=robot.settings,
                         policy=sim.FakePolicy(robot, ("left", "right"))).run(timeout_s=10.0)
    assert result.rest == {"left": True, "right": True}
    assert robot.states() == {"left": "connected", "right": "connected"}
    robot.disconnect()


def test_the_relay_is_done_before_the_handlers_come_back(monkeypatch):
    order = []
    stop = threading.Event()
    real = signal.signal
    monkeypatch.setattr(interrupts.signal, "signal", lambda sig, handler: (order.append(sig), real(sig, handler))[1])
    with stop_on_signals(stop):
        signal.raise_signal(signal.SIGTERM)
        assert stop.wait(5)
    assert order[-2:] == [signal.SIGTERM, signal.SIGINT]
    assert sim.wait_until(lambda: not any(t.name == "signal-relay" for t in threading.enumerate()), 2.0)
