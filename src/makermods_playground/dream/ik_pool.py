"""Chunk IK in worker processes, one per arm.

The numpy trajectory IK holds the GIL for most of a solve, and the SDK's control loops and USB readers share this
interpreter. On a small ARM computer (a Jetson running two Metal arms) a 0.3 s solve took 2-3 s there and slowed the
SDK's 100 Hz control loops to about 20 Hz. A worker process solves with a GIL of its own.

Each worker is a fresh interpreter running this module (``python -m``), never a copy of the program that started it:
multiprocessing's spawn would import that program's main module again in every worker, and a script that connects the
robot at module level would connect it again there. Requests and replies are pickled frames over the worker's stdin
and stdout; a worker leaves once its stdin closes, so it never outlives the program that started it.
"""

from __future__ import annotations

import importlib
import os
import pickle
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import Optional

from . import decode

START_TIMEOUT_S = 60.0    # a worker's interpreter, numpy and the SDK import slowly on a small board
SOLVE_TIMEOUT_S = 30.0
STOP_TIMEOUT_S = 1.0
POLL_S = 0.05
_HEADER = struct.Struct("<Q")


class WorkerError(RuntimeError):
    """A worker did not start, stopped, or failed a request."""


def _write(stream, message) -> None:
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data)) + data)
    stream.flush()


def _read_frame(stream) -> bytes:
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        raise EOFError
    (size,) = _HEADER.unpack(header)
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return data


class _Worker:
    def __init__(self, side: str):
        self.side = side
        detach = ({"start_new_session": True} if os.name == "posix"
                  else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP})   # the terminal's Ctrl-C is the parent's
        self.process = subprocess.Popen([sys.executable, "-m", __name__], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, **detach)
        self.replies: queue.Queue = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._receive, daemon=True, name=f"ik-worker-{side}").start()

    def _receive(self) -> None:
        try:
            while True:
                self.replies.put(pickle.loads(_read_frame(self.process.stdout)))
        except Exception:
            self.replies.put(None)

    def send(self, kind: str, payload) -> int:
        self.next_id += 1
        try:
            _write(self.process.stdin, (self.next_id, kind, payload))
        except (OSError, ValueError) as e:
            raise WorkerError(f"the {self.side} IK worker stopped") from e
        return self.next_id

    def reply(self, request: int, deadline: float, cancel: Optional[threading.Event] = None):
        """The answer to ``request``; replies to earlier requests (one that timed out) are dropped."""
        while True:
            if cancel is not None and cancel.is_set():
                raise WorkerError("cancelled")
            left = deadline - time.monotonic()
            if left <= 0:
                raise WorkerError(f"the {self.side} IK worker did not answer in time")
            try:
                message = self.replies.get(timeout=min(POLL_S, left))
            except queue.Empty:
                continue
            if message is None:
                self.replies.put(None)
                raise WorkerError(f"the {self.side} IK worker stopped (exit status {self.process.poll()})")
            answered, ok, value = message
            if answered != request:
                continue
            if not ok:
                raise WorkerError(f"the {self.side} IK worker failed: {value}")
            return value

    def stop(self) -> None:
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:      # still solving, or stuck
            self.process.kill()
            try:
                self.process.wait(STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                pass


class IKPool:
    """``iks``: the numpy trajectory IK per arm (pickled into its worker); ``trajectory_ik_module``: the SDK module it
    comes from (``metal_arm.trajectory_ik``). Returns once every worker has loaded its IK; raises WorkerError when one
    does not within ``timeout_s`` or ``cancel`` is set first, with every worker stopped."""

    def __init__(self, iks: dict, trajectory_ik_module: str, cancel: Optional[threading.Event] = None,
                 timeout_s: float = START_TIMEOUT_S):
        self.workers: dict[str, _Worker] = {}
        try:
            requests = {}
            for side, ik in iks.items():
                self.workers[side] = _Worker(side)
                requests[side] = self.workers[side].send("start", (ik, trajectory_ik_module))
            deadline = time.monotonic() + timeout_s
            for side, request in requests.items():
                self.workers[side].reply(request, deadline, cancel)
        except BaseException:
            self.close()
            raise

    def solve(self, jobs: dict, timeout_s: float = SOLVE_TIMEOUT_S) -> dict:
        """``jobs``: per arm, decode.solve()'s arguments after the IK and the module. The arms solve in parallel."""
        requests = {side: self.workers[side].send("solve", args) for side, args in jobs.items()}
        deadline = time.monotonic() + timeout_s
        return {side: self.workers[side].reply(request, deadline) for side, request in requests.items()}

    def processes(self) -> list:
        return [w.process for w in self.workers.values()]

    def close(self) -> None:
        """Stop every worker: each leaves on its closed stdin, or is killed after STOP_TIMEOUT_S."""
        for worker in self.workers.values():
            worker.stop()


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    requests, replies = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr      # a stray print must not land in a reply frame
    ik = module = None
    while True:
        try:
            frame = _read_frame(requests)
        except EOFError:
            return
        request = 0
        try:
            request, kind, payload = pickle.loads(frame)
            if kind == "start":
                ik, name = payload
                module = importlib.import_module(name)
                answer = (request, True, None)
            elif kind == "solve":
                answer = (request, True, decode.solve(ik, module, *payload))
            else:
                answer = (request, False, f"unknown request {kind!r}")
        except Exception as e:
            answer = (request, False, f"{type(e).__name__}: {e}")
        _write(replies, answer)


if __name__ == "__main__":
    main()
