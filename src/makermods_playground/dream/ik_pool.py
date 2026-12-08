"""Chunk IK in worker processes, one per arm.

The numpy trajectory IK holds the GIL for most of a solve, and the SDK's control loops and USB readers share this
interpreter. On a small ARM computer (a Jetson running two Metal arms) a 0.3 s solve took 2-3 s there and slowed the
SDK's 100 Hz control loops to about 20 Hz. A worker process solves with a GIL of its own.
"""

from __future__ import annotations

import importlib
import multiprocessing
import signal
from concurrent.futures import ProcessPoolExecutor

from . import decode

START_TIMEOUT_S = 60.0     # a worker's interpreter, numpy and the SDK import slowly on a small board

_iks: dict = {}
_trajectory_ik = None


def _start(iks: dict, trajectory_ik_module: str) -> None:
    global _iks, _trajectory_ik
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C ends the run in the parent, which closes the pool
    _iks, _trajectory_ik = iks, importlib.import_module(trajectory_ik_module)


def _started() -> bool:
    return True


def _solve(side: str, head: dict, q_from, q_before, skip: int, speed_cap) -> decode.Solved:
    return decode.solve(_iks[side], _trajectory_ik, head, q_from, q_before, skip, speed_cap)


class IKPool:
    """``iks``: the numpy trajectory IK per arm (pickled into each worker); ``trajectory_ik_module``: the SDK module
    it comes from (``metal_arm.trajectory_ik``). Starting waits until every worker answers."""

    def __init__(self, iks: dict, trajectory_ik_module: str):
        self.sides = list(iks)
        self.executor = ProcessPoolExecutor(max_workers=len(self.sides),
                                            mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_start, initargs=(dict(iks), trajectory_ik_module))
        try:
            for future in [self.executor.submit(_started) for _ in self.sides]:
                future.result(timeout=START_TIMEOUT_S)
        except BaseException:
            self.close()
            raise

    def solve(self, jobs: dict) -> dict:
        """``jobs``: per arm, decode.solve()'s arguments after the IK and the module. The arms solve in parallel."""
        futures = {side: self.executor.submit(_solve, side, *args) for side, args in jobs.items()}
        return {side: future.result() for side, future in futures.items()}

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
