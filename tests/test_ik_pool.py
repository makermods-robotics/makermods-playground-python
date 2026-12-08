import operator
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import sim

from makermods_playground.dream import decode, ik_pool
from makermods_playground.dream.ik_pool import IKPool, WorkerError


@pytest.fixture
def arms():
    """(iks per arm, the SDK module, a solve job per arm) from simulated Metal arms."""
    robot, _ = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    iks = {side: robot.ik(side, "numpy") for side in robot.sides}
    jobs = {}
    for side, dx in (("left", 0.02), ("right", -0.03)):
        q = robot.joint_positions()[side][:6]
        jobs[side] = (sim.head_near(robot, side, dx=dx), q, [q, q], 0, 0.5)
    robot.disconnect()
    return iks, robot.sdk.trajectory_ik, jobs


def exited(pool, timeout=5.0):
    return sim.wait_until(lambda: all(p.poll() is not None for p in pool.processes()), timeout)


def test_the_pool_solves_each_arm_as_this_process_does(arms):
    iks, module, jobs = arms
    pool = IKPool(iks, module.__name__)
    try:
        solved = pool.solve(jobs)
    finally:
        pool.close()
    assert exited(pool)
    assert sim.wait_until(lambda: all(w.process.stdin.closed and w.process.stdout.closed
                                      for w in pool.workers.values()), 5.0)
    for side, job in jobs.items():
        here = decode.solve(iks[side], module, *job)
        np.testing.assert_allclose(solved[side].q, here.q, atol=1e-9)
        np.testing.assert_allclose(solved[side].grip, here.grip)


@pytest.fixture
def workers(monkeypatch):
    """Every worker started, kept to check that it has exited."""
    started = []

    class Kept(ik_pool._Worker):
        def __init__(self, side):
            super().__init__(side)
            started.append(self)

    monkeypatch.setattr(ik_pool, "_Worker", Kept)
    return started


def test_every_worker_must_load_its_ik(arms, workers):
    iks, _, _ = arms
    with pytest.raises(WorkerError, match="failed: ModuleNotFoundError"):
        IKPool(iks, "no_such_sdk.trajectory_ik")
    assert len(workers) == 2
    assert sim.wait_until(lambda: all(w.process.poll() is not None for w in workers), 5.0)


def test_starting_is_cancelled_by_the_stop_event(arms, workers):
    iks, module, _ = arms
    cancel = threading.Event()
    cancel.set()
    began = time.monotonic()
    with pytest.raises(WorkerError, match="cancelled"):
        IKPool(iks, module.__name__, cancel=cancel)
    assert time.monotonic() - began < 5.0
    assert sim.wait_until(lambda: all(w.process.poll() is not None for w in workers), 5.0)


def test_a_late_reply_is_dropped_and_the_next_request_answered(arms):
    iks, module, jobs = arms
    pool = IKPool(iks, module.__name__)
    try:
        with pytest.raises(WorkerError, match="did not answer in time"):
            pool.solve(jobs, timeout_s=0.0)
        solved = pool.solve({"left": jobs["right"]})          # the left worker's late answer comes first
        here = decode.solve(iks["left"], module, *jobs["right"])
        np.testing.assert_allclose(solved["left"].q, here.q, atol=1e-9)
    finally:
        pool.close()


def test_closing_kills_a_worker_that_does_not_leave(arms, monkeypatch):
    iks, module, jobs = arms
    pool = IKPool(iks, module.__name__)
    monkeypatch.setattr(ik_pool, "STOP_TIMEOUT_S", 0.0)
    for side, args in jobs.items():
        pool.workers[side].send("solve", args)               # busy when asked to leave
    pool.close()
    assert exited(pool)


def test_a_worker_never_runs_the_program_that_started_it(tmp_path):
    marker = tmp_path / "ran"
    script = tmp_path / "unguarded.py"
    script.write_text(
        "import pathlib\n"
        f"with open({str(marker)!r}, 'a') as f:\n"
        "    f.write('ran\\n')\n"
        "from makermods_playground.core import config\n"
        "from makermods_playground.dream.ik_pool import IKPool\n"
        "sdk = config.sdk('metal')\n"
        "cfg = sdk.rig.ArmSpec(backend='gs_usb').config()\n"
        "pool = IKPool({'left': sdk.trajectory_ik.TrajectoryIK.from_config(cfg)}, sdk.trajectory_ik.__name__)\n"
        "pool.close()\n")
    subprocess.run([sys.executable, str(script)], check=True, timeout=120)
    assert marker.read_text() == "ran\n"


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_a_worker_that_stops_reading_blocks_neither_solve_nor_close(arms):
    iks, module, jobs = arms
    pool = IKPool(iks, module.__name__)
    for worker in pool.workers.values():
        os.kill(worker.process.pid, signal.SIGSTOP)
        worker.send("solve", (np.zeros(1_000_000),))              # more than the pipe holds
    began = time.monotonic()
    with pytest.raises(WorkerError, match="did not answer in time"):
        pool.solve(jobs, timeout_s=0.3)
    assert time.monotonic() - began < 1.0
    began = time.monotonic()
    pool.close()
    assert time.monotonic() - began < ik_pool.STOP_TIMEOUT_S + 1.0
    assert exited(pool)


def test_a_solve_ends_once_cancelled(arms):
    iks, module, jobs = arms
    pool = IKPool(iks, module.__name__)
    cancel = threading.Event()
    cancel.set()
    try:
        with pytest.raises(WorkerError, match="cancelled"):
            pool.solve(jobs, cancel=cancel)
    finally:
        pool.close()


def test_a_worker_whose_threads_cannot_start_is_killed(monkeypatch):
    started = []
    popen = subprocess.Popen
    monkeypatch.setattr(ik_pool.subprocess, "Popen", lambda *a, **k: started.append(popen(*a, **k)) or started[-1])

    class NoThreads(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(ik_pool.threading, "Thread", NoThreads)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        ik_pool._Worker("left")
    assert len(started) == 1 and started[0].wait(5.0) is not None


class UnpicklesBadly:
    def __reduce__(self):
        return operator.truediv, (1, 0)


def test_a_request_the_worker_cannot_unpickle_fails_at_once(arms):
    iks, module, _ = arms
    pool = IKPool(iks, module.__name__)
    try:
        began = time.monotonic()
        with pytest.raises(WorkerError, match="ZeroDivisionError"):
            pool.solve({"left": (UnpicklesBadly(),)}, timeout_s=20.0)
        assert time.monotonic() - began < 5.0
    finally:
        pool.close()


def test_closing_interrupted_leaves_no_worker_running(arms, monkeypatch):
    iks, module, _ = arms
    pool = IKPool(iks, module.__name__)

    def interrupted(self, deadline=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(ik_pool._Worker, "stop", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pool.close()
    assert all(p.returncode is not None for p in pool.processes())     # killed and reaped, not left a zombie
