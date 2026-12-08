"""Chunk IK in worker processes, one per arm.

The numpy trajectory IK holds the GIL for most of a solve, and the SDK's control loops and USB readers share this
interpreter. On a small ARM computer (a Jetson running two Metal arms) a 0.3 s solve took 2-3 s there and slowed the
SDK's 100 Hz control loops to about 20 Hz. A worker process solves with a GIL of its own.

Each worker is a fresh interpreter running this module (``python -m``), never a copy of the program that started it:
multiprocessing's spawn would import that program's main module again in every worker, and a script that connects the
robot at module level would connect it again there. Requests and replies are pickled frames over the worker's stdin
and stdout. A worker leaves once its stdin closes (after the solve it is on), so it outlives the program that started
it by one solve at most; close() kills one that does not leave within STOP_TIMEOUT_S.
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
    """One worker process. Requests go out on a writer thread, so a worker that stops reading (a full pipe) never
    blocks the caller: its deadline and cancel still apply, and stop() still kills it."""

    def __init__(self, side: str):
        self.side = side
        detach = ({"start_new_session": True} if os.name == "posix"
                  else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP})   # the terminal's Ctrl-C is the parent's
        self.process = subprocess.Popen([sys.executable, "-m", __name__], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, **detach)
        self.replies: queue.Queue = queue.Queue()
        self.outbox: queue.Queue = queue.Queue()
        self.next_id = 0
        self.write_error: Optional[str] = None
        try:
            threading.Thread(target=self._receive, daemon=True, name=f"ik-worker-{side}-reader").start()
        except BaseException:
            self._kill()
            self.process.stdin.close()
            self.process.stdout.close()
            raise
        try:
            threading.Thread(target=self._send_all, daemon=True, name=f"ik-worker-{side}-writer").start()
        except BaseException:
            self._kill()                       # the reader sees the end of stdout and closes it
            self.process.stdin.close()
            raise

    def _receive(self) -> None:
        try:
            while True:
                self.replies.put(pickle.loads(_read_frame(self.process.stdout)))
        except Exception:
            self.replies.put(None)
        finally:
            self.process.stdout.close()

    def _send_all(self) -> None:
        """Write each queued request; on None (stop()) close stdin, which the worker takes as its signal to leave."""
        stream = self.process.stdin
        try:
            while (message := self.outbox.get()) is not None:
                _write(stream, message)
        except Exception as e:
            self.write_error = f"{type(e).__name__}: {e}"
            self.replies.put(None)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def send(self, kind: str, payload) -> int:
        self.next_id += 1
        self.outbox.put((self.next_id, kind, payload))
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
                raise WorkerError(f"the {self.side} IK worker stopped ("
                                  + (f"writing to it: {self.write_error}" if self.write_error else
                                     f"exit status {self.process.poll()}") + ")")
            answered, ok, value = message
            if answered == 0 and not ok:       # a request the worker could not even unpickle
                raise WorkerError(f"the {self.side} IK worker failed: {value}")
            if answered != request:
                continue
            if not ok:
                raise WorkerError(f"the {self.side} IK worker failed: {value}")
            return value

    def stop(self, deadline: Optional[float] = None) -> None:
        """Ask the worker to leave; kill it if it has not by ``deadline`` (default: STOP_TIMEOUT_S from now)."""
        self.outbox.put(None)
        deadline = time.monotonic() + STOP_TIMEOUT_S if deadline is None else deadline
        try:
            self.process.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:      # still solving, stuck, or its writer blocked on a full pipe
            self._kill()

    def _kill(self) -> None:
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
        deadline = time.monotonic() + timeout_s
        try:
            requests = {}
            for side, ik in iks.items():
                self.workers[side] = _Worker(side)
                requests[side] = self.workers[side].send("start", (ik, trajectory_ik_module))
            for side, request in requests.items():
                self.workers[side].reply(request, deadline, cancel)
        except BaseException:
            self.close()
            raise

    def solve(self, jobs: dict, timeout_s: float = SOLVE_TIMEOUT_S, cancel: Optional[threading.Event] = None) -> dict:
        """``jobs``: per arm, decode.solve()'s arguments after the IK and the module. The arms solve in parallel.
        Raises WorkerError after ``timeout_s`` or once ``cancel`` is set."""
        deadline = time.monotonic() + timeout_s
        requests = {side: self.workers[side].send("solve", args) for side, args in jobs.items()}
        return {side: self.workers[side].reply(request, deadline, cancel) for side, request in requests.items()}

    def processes(self) -> list:
        return [w.process for w in self.workers.values()]

    def close(self) -> None:
        """Stop every worker: each leaves on its closed stdin, or is killed after STOP_TIMEOUT_S."""
        for worker in self.workers.values():
            worker.outbox.put(None)
        deadline = time.monotonic() + STOP_TIMEOUT_S
        try:
            for worker in self.workers.values():
                worker.stop(deadline)
        finally:                               # interrupted while waiting: none is left running, or unreaped
            running = [w for w in self.workers.values() if w.process.poll() is None]
            for worker in running:
                worker.process.kill()
            for worker in running:
                try:
                    worker.process.wait(STOP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    pass


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    requests = sys.stdin.buffer
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())   # stray output, a native library's too, never lands in a frame
    sys.stdout = sys.stderr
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
        try:
            _write(replies, answer)
        except OSError:              # the program that started this worker is gone
            return


if __name__ == "__main__":
    main()
