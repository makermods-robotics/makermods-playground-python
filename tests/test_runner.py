import json
import math
import signal
import threading
import time

import dream
import numpy as np
import pytest
import sim

from makermods_playground.core.config import Settings
from makermods_playground.dream import runner as runner_module
from makermods_playground.dream.ik_pool import IKPool, WorkerError
from makermods_playground.dream.runner import WARMING, DreamRunner


def make(arm_type="metal", sides=("left", "right"), record=False, tmp_path=None, settings=None, **policy_kwargs):
    settings = Settings(record=record, recordings_dir=str(tmp_path or "."), **(settings or {}))
    robot, motors = sim.sim_robot(arm_type, sides=sides, settings=settings)
    robot.connect()
    policy = sim.FakePolicy(robot, sides, **policy_kwargs)
    return robot, motors, policy


@pytest.mark.parametrize("arm_type, sides", [("metal", ("left", "right")), ("maker", ("right",))])
def test_timeout_run_returns_to_rest(arm_type, sides):
    robot, motors, policy = make(arm_type, sides)
    runner = DreamRunner(robot, "pick up the marker", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=8.0)   # long enough for a slow test machine to solve its replies
    robot.disconnect()
    assert result.stop_reason == "timeout" and not result.error
    assert result.chunks >= 2 and result.ticks > 10      # the servo ran throughout (fewer ticks on a loaded machine)
    assert result.rest == {s: True for s in sides}
    assert result.timing["rtt_ms"]["p50"] > 0 and result.timing["ik_ms"]["p50"] > 0
    assert result.ik["pos_err_mm"]["max"] < 50      # the first chunk ramps in at 0.5 rad/s
    assert policy.resets == 1 and policy.closed and policy.pushes > 0
    # async when replies come back within a chunk; a slow test machine's round trip (its IK included) makes it sync
    assert result.pacing in ("async", "sync") and result.session_ids == ["sess-1"]
    for s in sides:
        assert policy.observations[0][s]["tool"].shape == (4, 4)
        # enabled away from rest (sim.START): home is the profile's rest pose, never where it was enabled
        np.testing.assert_allclose(motors[s].positions[:6], sim.rest_pose(arm_type)[:6],
                                   atol=robot.arms[s].config.rest_settle)
    state = runner.state()
    assert state["phase"] == "done" and any(e["text"].startswith("run ended") for e in state["events"])


def test_motion_follows_the_head():
    robot, _, policy = make("metal", ("left",))
    before = robot.tool_pose("left", robot.joint_positions()["left"])[:3, 3]
    moved = []
    runner = DreamRunner(robot, "move", settings=robot.settings, policy=policy)
    orig = runner._on_tick

    def spy(now, phase, commanded, measured):
        moved.append(robot.tool_pose("left", measured["left"])[:3, 3] - before)
        orig(now, phase, commanded, measured)

    runner._on_tick = spy
    runner.run(timeout_s=2.5, then="stay")
    assert max(np.linalg.norm(m) for m in moved) > 0.002
    assert robot.states() == {"left": "enabled"}
    assert robot.stop() == {"left": True}
    robot.disconnect()


def test_stop_event_and_recording(tmp_path):
    robot, _, policy = make(record=True, tmp_path=tmp_path)
    stop = threading.Event()
    runner = DreamRunner(robot, "wave", settings=robot.settings, policy=policy)
    threading.Thread(target=lambda: (sim.wait_until(lambda: runner.chunks >= 1, 25.0), time.sleep(0.5), stop.set()),
                     daemon=True).start()                           # stopped once a chunk has played a little
    result = runner.run(timeout_s=30, stop_event=stop)
    robot.disconnect()
    assert result.stop_reason == "stopped" and not result.error
    folder = tmp_path / result.recording.split("/")[-1]
    files = {p.name for p in folder.iterdir()}
    assert {"motion.csv", "chunks.csv", "timing.csv", "raw_chunks.npz", "ik_trace.json", "run.json",
            "top.mp4", "left.mp4", "right.mp4"} <= files
    run = json.loads((folder / "run.json").read_text())
    assert run["units"] == "rad" and run["stopped_because"] == "stopped" and run["task"] == "wave"
    trace = json.loads((folder / "ik_trace.json").read_text())
    arm = trace["chunks"][0]["arms"]["left"]
    assert {"xyz", "rot6", "grip", "q_from", "q_before", "q", "skip", "speed_cap"} <= set(arm)
    assert arm["speed_cap"] == 0.5
    raw = np.load(folder / "raw_chunks.npz")
    assert raw["left_eef_xyz"].shape[1:] == (policy.rows, 3)
    header = (folder / "motion.csv").read_text().splitlines()[0].split(",")
    assert header[:3] == ["t", "phase", "cmd_left_shoulder_pan"] and len(header) == 2 + 2 * 14


def test_policy_error_ends_the_run():
    robot, _, policy = make(errors=[dream.DreamAuthError("key refused", "DA-1000", "unknown_key")])
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert result.error and "key refused" in result.stop_reason and result.chunks == 0
    assert result.rest == {"left": True, "right": True}


def test_pool_warming_ends_at_once():
    robot, _, policy = make(errors=[dream.DreamServerError("warming", "DA-2000", "pool_warming", True, 30.0)])
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert result.stop_reason == WARMING and result.error


def test_retryable_refusal_is_asked_again():
    robot, _, policy = make(errors=[dream.DreamServerError("busy", "DA-2000", "rate_limited", True, 0.5)])
    # long enough for a slow test machine to solve its replies
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=8.0)
    robot.disconnect()
    assert result.stop_reason == "timeout" and result.chunks >= 1 and policy.resets == 1


def test_policy_finished():
    robot, _, policy = make(limit=1)
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=20)
    robot.disconnect()
    assert result.stop_reason == "no more chunks" and not result.error and result.chunks == 1


def test_camera_dropout_ends_the_run():
    robot, _, policy = make()
    threading.Timer(1.0, lambda: setattr(robot.cameras["right"], "dead", True)).start()
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=20)
    robot.disconnect()
    assert result.stop_reason == "camera right: no fresh frame" and result.error
    assert result.rest == {"left": True, "right": True}


def test_motor_fault_ends_the_run_and_the_arm_keeps_holding():
    robot, motors, policy = make()
    threading.Timer(1.0, lambda: motors["left"].offline("shoulder_lift")).start()
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=20)
    assert result.error and result.stop_reason.startswith("left arm")      # stale feedback, or the SDK's fault
    assert result.rest == {"left": False, "right": True}
    assert sim.wait_until(lambda: robot.states()["left"] == "fault")     # the SDK's feedback watchdog, still holding
    robot.estop()
    robot.disconnect()


def test_enable_cancelled():
    robot, _, policy = make()
    stop = threading.Event()
    stop.set()
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=5, stop_event=stop)
    robot.disconnect()
    assert result.error and "cancelled" in result.stop_reason and result.ticks == 0


def test_dream_policy_is_built_from_the_model(monkeypatch):
    robot, _, fake = make()
    built = {}

    def factory(model, sides, timeout_ms, **stand_ins):
        built.update(model=model, sides=sides, timeout_ms=timeout_ms)
        return fake

    monkeypatch.setattr(runner_module, "DreamPolicy", factory)
    result = DreamRunner(robot, "x", model="flash", settings=robot.settings).run(timeout_s=1.0)
    robot.disconnect()
    assert built == {"model": "flash", "sides": ["left", "right"], "timeout_ms": 60000}
    assert result.stop_reason == "timeout"


def test_nothing_moves_without_the_cameras_the_model_needs():
    robot, _ = sim.sim_robot("metal", sides=("left",), cameras=("top", "left"))
    robot.connect()
    policy = sim.FakePolicy(robot, ["left"])
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=5)
    assert result.error and "right camera" in result.stop_reason
    assert robot.states() == {"left": "connected"} and policy.calls == 0
    robot.disconnect()


def test_the_arms_freeze_before_the_run_logs_or_waits_for_its_threads():
    robot, _, policy = make(latency=0.5)
    order = []
    hold = robot.hold
    robot.hold = lambda: (order.append("hold"), hold())[1]
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy,
                         on_event=lambda kind, text: order.append(text))
    runner.run(timeout_s=1.0)
    robot.disconnect()
    assert order.index("hold") < order.index("run ended: timeout")


def test_an_error_after_enable_still_returns_to_rest(monkeypatch):
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    monkeypatch.setattr(runner, "_start_recording", lambda: (_ for _ in ()).throw(RuntimeError("disk full")))
    result = runner.run(timeout_s=5)
    assert result.error and "disk full" in result.stop_reason
    assert result.rest == {"left": True, "right": True} and robot.states() == {"left": "connected",
                                                                               "right": "connected"}
    robot.disconnect()


def test_a_reply_to_a_stale_observation_is_discarded(monkeypatch):
    monkeypatch.setattr(runner_module, "REPLY_MAX_AGE_S", 0.5)
    robot, _, policy = make(latency=0.8)     # the arms hold: nothing played caps how late a reply may land
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=3.0)
    robot.disconnect()
    assert result.chunks == 0 and policy.calls >= 2
    assert any("discarded" in e["text"] for e in runner.events)


def test_the_first_installed_chunk_is_capped_even_after_a_retry():
    robot, _, policy = make(errors=[dream.DreamServerError("busy", "DA-2000", "rate_limited", True, 0.1)])
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    caps = []
    install = runner._install
    runner._install = lambda request, reply: (caps.append(reply["cap"]), install(request, reply))[1]
    runner.run(timeout_s=8.0)   # long enough for a slow test machine to solve its replies
    robot.disconnect()
    assert caps[0] == 0.5 and runner.chunks >= 1


def test_a_session_expiry_drops_the_old_plan_and_caps_again():
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    runner.previous, runner.ramp = {"left": np.zeros((16, 6))}, False
    with runner.lock:
        runner._failed(dream.DreamSessionExpired("gone", "DA-3000", "session_expired"))
    assert runner.previous == {} and runner.ramp
    robot.disconnect()


def test_a_server_error_marked_not_retryable_ends_the_run_at_once():
    robot, _, policy = make(errors=[dream.DreamServerError("broken", "DA-2000", "internal", False, None)])
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert result.error and "broken" in result.stop_reason and policy.calls == 1


def test_a_hanging_retry_is_ended_by_the_servo(monkeypatch):
    monkeypatch.setattr(runner_module, "RETRY_FIRST_CHUNK_S", 1.0)
    robot, _, policy = make(latency=1.5, errors=[dream.DreamServerError("busy", "DA-2000", "rate_limited", True, 0.1)])
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=20)
    robot.disconnect()
    assert result.error and "retry window" in result.stop_reason
    # refused at 1.5 s, asked again at 2.0 s: the window ends the run at 2.5 s, not the reply at 3.5 s
    assert result.ticks < 3.0 * robot.settings.servo_hz


def test_the_planner_observation_is_always_installed():
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    pushed = []
    policy.push = lambda images, observation, stamp: pushed.append((observation, stamp))
    runner.last_push = 1e12       # a camera tick already pushed with a later stamp
    observation = {"prompt": "x"}
    assert runner._push_frames(observation)
    assert pushed == [(observation, 1e12)] and runner.latest_observation is observation
    assert not runner._push_frames()      # the camera thread: nothing newer is due
    robot.disconnect()


def test_policy_frames_are_pushed_only_when_the_window_takes_one():
    robot, _, policy = make()
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=2.0)
    robot.disconnect()
    assert policy.pushes <= 2.0 * runner_module.POLICY_FRAME_HZ + result.chunks + 3


def test_a_finished_policy_plays_its_last_chunk_to_the_end():
    robot, _, policy = make(limit=1, rows=32)
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    left = []
    sample = runner._sample
    runner._sample = lambda now: (sample(now), left.append(runner.schedule.remaining()))[0]
    result = runner.run(timeout_s=20)
    robot.disconnect()
    assert result.stop_reason == "no more chunks" and not result.error
    assert max(left) > 10 and left[-1] == 0


def test_a_task_carrying_a_key_is_masked_in_the_live_state():
    robot, _, policy = make()
    runner = DreamRunner(robot, "use dl_live_abcdef123456 to pick", settings=robot.settings, policy=policy)
    assert "abcdef123456" not in runner.state()["task"]
    robot.disconnect()


def test_an_invalid_time_limit_or_setting_is_refused_before_enable():
    robot, _, policy = make()
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=float("nan"))
    assert result.error and "time limit" in result.stop_reason and robot.states()["left"] == "connected"
    bad = Settings(record=False, camera_max_age_s=float("nan"))
    result = DreamRunner(robot, "x", settings=bad, policy=policy).run(timeout_s=5)
    assert result.error and "camera_max_age_s" in result.stop_reason and robot.states()["left"] == "connected"
    robot.disconnect()


def test_jax_ik_compiles_before_enable_and_other_lengths_use_numpy(monkeypatch):
    robot, _, policy = make(rows=16)
    robot.settings = Settings(record=False, ik_solver="jax")
    warmed, solved = [], []
    real_ik = robot.ik

    class FakeJax(type(real_ik("left", "numpy"))):
        def warmup(self, rows):
            warmed.append((rows, robot.states()["left"]))

        def solve(self, *args, **kwargs):
            solved.append("jax")
            return super().solve(*args, **kwargs)

    def ik(side, solver=None):
        numpy_ik = real_ik(side, "numpy")
        if (solver or robot.settings.ik_solver) != "jax":
            return numpy_ik
        numpy_ik.__class__ = FakeJax
        return numpy_ik

    monkeypatch.setattr(robot, "ik", ik)
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=1.5)
    robot.disconnect()
    assert warmed == [(48, "connected"), (48, "connected")]
    assert result.chunks >= 1 and solved == []      # 16-row replies: numpy


def test_a_video_failure_keeps_the_motion_log_and_the_run_error(tmp_path):
    from makermods_playground.core.recording import RunRecorder

    def frames():
        raise OSError("camera gone")

    recorder = RunRecorder(tmp_path, ["left"], frames, {"task": "x"}).start()
    assert sim.wait_until(lambda: recorder.error is not None)
    for i in range(5):              # the servo keeps logging after the videos stopped
        recorder.log.tick(float(i), 1, {"left": np.zeros(7)}, {"left": np.zeros(7)})
    assert recorder.finish({"error": True, "stopped_because": "fault"}) == "videos stopped: OSError: camera gone"
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["error"] is True and run["recording_error"] == "videos stopped: OSError: camera gone"
    assert len((tmp_path / "motion.csv").read_text().splitlines()) == 1 + 5


@pytest.mark.parametrize("arm_type", ["metal", "maker"])
def test_a_run_refused_by_an_arm_held_elsewhere_says_how_to_bring_it_down(arm_type):
    settings = Settings(record=False)
    robot, motors = sim.sim_robot(arm_type, settings=settings)
    arm, motors["right"] = sim.held_arm(arm_type)
    robot.arms["right"] = robot.group.arms["right"] = arm
    robot.connect()
    policy = sim.FakePolicy(robot, robot.sides)
    before = sim.log_lengths(motors["right"])
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=2.0)
    line = (f"the right arm is held by another program; nothing was sent to it. Bring it down with "
            f"'{arm_type}-arm rest --port gs_usb:right', then try again")
    assert result.error and result.stop_reason == f"start failed: {line}" and result.rest is None
    assert any(e["text"] == f"start failed: {line}" for e in runner.state()["events"])
    assert not any(sim.sent(motors["right"], before).values())
    robot.disconnect()


def test_a_thread_that_fails_to_start_still_ends_with_the_return_to_rest(monkeypatch):
    import types

    robot, motors, policy = make("metal", ("left",))

    class NoCameraThread(threading.Thread):
        def start(self):
            if self.name == "policy-cameras":
                raise RuntimeError("can't start new thread")
            super().start()

    patched = types.SimpleNamespace(**{**vars(threading), "Thread": NoCameraThread})
    monkeypatch.setattr(runner_module, "threading", patched)
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=5.0)
    assert result.error and "can't start new thread" in result.stop_reason and result.rest == {"left": True}
    assert robot.states() == {"left": "connected"}
    robot.disconnect()


def test_a_run_waits_for_the_control_loops_feedback_after_enable():
    robot, _, policy = make("metal", ("left",))
    real, enabled = robot.feedback_ages, []
    real_enable = robot.enable
    robot.enable = lambda **kw: (real_enable(**kw), enabled.append(time.monotonic()))

    def ages():                     # as on a slow computer: the enable's own replies are older than the limit at first
        if enabled and time.monotonic() - enabled[0] < 0.15:
            return {side: 0.25 for side in robot.sides}
        return real()

    robot.feedback_ages = ages
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=1.0)
    robot.disconnect()
    assert result.stop_reason == "timeout" and not result.error


def system_events(runner):
    return [e["text"] for e in runner.state()["events"] if e["kind"] == "system"]


def test_the_arms_solve_in_worker_processes():
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    pools = []
    solve = runner._solve
    runner._solve = lambda jobs: (pools.append(runner.pool), solve(jobs))[1]
    result = runner.run(timeout_s=8.0)
    robot.disconnect()
    assert result.chunks >= 1 and pools and all(p is not None for p in pools)
    assert runner.pool is None
    assert sim.wait_until(lambda: all(p.poll() is not None for p in pools[0].processes()), 5.0)
    assert not any("IK workers" in text for text in system_events(runner))


def test_without_workers_the_run_solves_in_its_own_process(monkeypatch):
    started = []
    monkeypatch.setattr(runner_module, "IKPool", lambda *a, **k: started.append(a))
    robot, _, policy = make(settings={"ik_workers": False})
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=8.0)
    robot.disconnect()
    assert result.chunks >= 1 and not result.error and started == []


def test_a_stopped_worker_falls_back_to_this_process(monkeypatch):
    def broken(self, jobs, **kwargs):
        raise WorkerError("the left IK worker stopped")

    monkeypatch.setattr(IKPool, "solve", broken)
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=8.0)
    robot.disconnect()
    assert result.chunks >= 1 and not result.error and result.rest == {"left": True, "right": True}
    assert sum("IK workers stopped" in text for text in system_events(runner)) == 1


def test_workers_that_do_not_start_leave_the_solve_here(monkeypatch):
    def refused(*args, **kwargs):
        raise OSError("no processes here")

    monkeypatch.setattr(runner_module, "IKPool", refused)
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=8.0)
    robot.disconnect()
    assert result.chunks >= 1 and not result.error
    assert any("did not start (OSError: no processes here)" in text for text in system_events(runner))


def test_nothing_is_solved_here_once_the_run_is_ending():
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    runner.numpy_iks = {}
    runner.done.set()
    assert runner._solve({"left": None}) is None
    robot.disconnect()


READY_DEG = [0.0, -55.0, 30.0, 0.0, 0.0, 0.0]


def test_the_arms_reach_the_ready_pose_before_the_first_request():
    robot, _, policy = make(settings={"ready_pose_deg": READY_DEG, "feedback_max_age_s": 0.5})   # a loaded CI runner
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    result = runner.run(timeout_s=8.0)
    robot.disconnect()
    assert result.chunks >= 1 and result.rest == {"left": True, "right": True}
    assert "moving to the ready pose" in system_events(runner)
    ready = np.radians(READY_DEG)
    for side in ("left", "right"):
        first = policy.observations[0][side]["tool"]
        expected = robot.tool_pose(side, ready)
        assert np.linalg.norm(first[:3, 3] - expected[:3, 3]) < 0.03   # the arrival: each joint within 2 deg


def test_a_ready_pose_outside_the_limits_is_refused_before_anything_moves():
    robot, _, policy = make(settings={"ready_pose_deg": [0.0, 30.0, 30.0, 0.0, 0.0, 0.0]})   # shoulder lift <= 0
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=3.0)
    assert result.error and "ready_pose_deg is outside the left arm's joint limits" in result.stop_reason
    assert robot.states() == {"left": "connected", "right": "connected"} and policy.calls == 0
    robot.disconnect()


def assert_home(robot, motors, sides=("left", "right")):
    for side in sides:
        np.testing.assert_allclose(motors[side].positions[:6], sim.rest_pose("metal")[:6],
                                   atol=robot.arms[side].config.rest_settle)


def test_stopping_on_the_way_to_the_ready_pose_brings_the_arms_home():
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    stop = threading.Event()
    sim.once_enabled(robot, lambda: (time.sleep(0.3), stop.set()))
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10, stop_event=stop)
    robot.disconnect()
    assert result.error and "ready pose" in result.stop_reason and policy.calls == 0
    assert result.rest == {"left": True, "right": True}
    assert_home(robot, motors)


def test_an_interrupt_on_the_way_to_the_ready_pose_brings_the_arms_home():
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    checks = []
    fault = robot._move_fault

    def interrupted(*args):
        checks.append(1)
        if len(checks) == 20:                        # partway through the move
            raise KeyboardInterrupt
        return fault(*args)

    robot._move_fault = interrupted
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert result.stop_reason == "start failed: stopped" and result.error and policy.calls == 0
    assert result.rest == {"left": True, "right": True}
    assert_home(robot, motors)


def test_the_arms_come_home_even_when_closing_the_policy_fails():
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    stop = threading.Event()
    sim.once_enabled(robot, stop.set)

    def close():
        raise RuntimeError("the session would not close")

    policy.close = close
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10, stop_event=stop)
    robot.disconnect()
    assert result.error and result.rest == {"left": True, "right": True}
    assert_home(robot, motors)


def test_no_ready_target_goes_out_on_stale_feedback():
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    robot.feedback_ages = lambda: {"left": 1.2, "right": 1.2}
    goals = []
    for side in robot.sides:
        move_to = robot.arms[side].move_to
        robot.arms[side].move_to = lambda q, *a, _m=move_to, **k: (goals.append(q), _m(q, *a, **k))[1]
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert "joint feedback is 1.20 s old" in result.stop_reason and policy.calls == 0
    assert not any(np.allclose(np.asarray(q[:6]), np.radians(READY_DEG)) for q in goals)


def test_a_move_that_stops_on_one_arm_holds_both():
    robot, motors = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    robot.enable()
    ready = {side: np.radians(READY_DEG) for side in robot.sides}
    why = robot.move_joints(ready, 0.5, tracking_limit=1e-9)
    assert "from its command" in why
    held = robot.commanded_positions()
    time.sleep(0.3)
    for side, q in robot.commanded_positions().items():
        np.testing.assert_allclose(q[:6], held[side][:6], atol=1e-6)
    assert robot.stop() == {"left": True, "right": True}
    robot.disconnect()


def test_a_move_refused_before_its_first_target_still_holds_every_arm():
    robot, _ = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    robot.enable()
    held = []
    for side in robot.sides:
        hold = robot.arms[side].hold_current_position
        robot.arms[side].hold_current_position = lambda _h=hold, _s=side: (held.append(_s), _h())[1]
    cancel = threading.Event()
    cancel.set()
    assert robot.move_joints({s: np.radians(READY_DEG) for s in robot.sides}, 0.5, cancel) == "stopped"
    assert sorted(held) == ["left", "right"]
    assert robot.stop() == {"left": True, "right": True}
    robot.disconnect()


def test_a_move_stops_on_a_moved_joint_without_a_reading_and_ignores_the_gripper():
    robot, motors = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    robot.enable()
    ready = {s: np.radians(READY_DEG) for s in robot.sides}
    measured = robot.arms["left"].get_joint_positions
    robot.arms["left"].get_joint_positions = lambda: [*measured()[:6], measured()[6] + 1.0]   # a gripper on an object
    assert robot.move_joints(ready, 1.0, tracking_limit=math.radians(20)) is None
    robot.arms["left"].get_joint_positions = lambda: [math.nan, *measured()[1:]]
    assert "has no reading" in robot.move_joints({"left": np.zeros(6)}, 1.0)
    robot.arms["left"].get_joint_positions = measured
    assert robot.stop() == {"left": True, "right": True}
    robot.disconnect()


def test_a_move_faster_than_the_arm_allows_is_given_the_time_the_arm_takes():
    robot, _ = sim.sim_robot("metal", sides=("left",))
    robot.connect()
    robot.enable()
    robot.arms["left"].config.max_velocity = 0.3                  # 0.9 rad takes 3 s; at 100 rad/s it would be 0.01
    target = np.asarray(robot.joint_positions()["left"][:6])
    target[1] -= 0.9
    assert robot.move_joints({"left": target}, 100.0) is None
    assert robot.stop() == {"left": True}
    robot.disconnect()


def test_move_joints_refuses_a_target_or_speed_that_is_not_a_number():
    robot, _ = sim.sim_robot("metal", sides=("left",))
    robot.connect()
    with pytest.raises(ValueError, match="not all finite"):
        robot.move_joints({"left": [math.nan] * 6}, 0.5)
    with pytest.raises(ValueError, match="speed"):
        robot.move_joints({"left": [0.0] * 6}, 0.0)
    robot.disconnect()


def ctrl_c():
    signal.raise_signal(signal.SIGINT)


@pytest.fixture
def interactive_ctrl_c():
    """Python's own Ctrl-C handler, as in a terminal: a CI runner may start the tests with SIGINT ignored."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def test_ctrl_c_on_the_way_to_the_ready_pose_ends_the_start_and_brings_the_arms_home(interactive_ctrl_c):
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    checks = []
    fault = robot._move_fault

    def interrupted(*args):
        checks.append(1)
        if len(checks) == 20:
            ctrl_c()
        return fault(*args)

    robot._move_fault = interrupted
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert "ready pose: stopped" in result.stop_reason and policy.calls == 0
    assert result.rest == {"left": True, "right": True}
    assert_home(robot, motors)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_ctrl_c_between_the_start_and_the_run_still_ends_at_rest(interactive_ctrl_c):
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    start_recording = runner._start_recording
    runner._start_recording = lambda: (ctrl_c(), start_recording())
    result = runner.run(timeout_s=10)
    robot.disconnect()
    assert result.stop_reason == "stopped" and result.rest == {"left": True, "right": True}
    assert_home(robot, motors)


def test_ctrl_c_during_the_return_to_rest_does_not_cut_it_short(interactive_ctrl_c):
    robot, motors, policy = make()
    stop = robot.stop
    robot.stop = lambda: (ctrl_c(), stop())[1]
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=2.0)
    robot.disconnect()
    assert result.rest == {"left": True, "right": True}
    assert_home(robot, motors)


def test_no_ik_starts_here_once_the_run_is_ending(monkeypatch):
    robot, _, policy = make()
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    solved = []
    monkeypatch.setattr(runner_module.decode, "solve", lambda *a: (solved.append(a), runner.done.set())[0])
    runner.iks = runner.numpy_iks = {"left": None, "right": None}
    runner.warmed = {48}
    jobs = {s: ({"eef_xyz": np.zeros((48, 3))},) for s in ("left", "right")}
    assert runner._solve(jobs) is None and len(solved) == 1      # the second arm is not started
    runner.warmed, solved[:] = None, []
    runner.done.clear()
    assert runner._solve(jobs) is None and len(solved) == 1
    robot.disconnect()


def signal_partway_through_the_ready_move(robot, signum):
    checks = []
    fault = robot._move_fault

    def check(*args):
        checks.append(1)
        if len(checks) == 20:
            signal.raise_signal(signum)
        return fault(*args)

    robot._move_fault = check


@pytest.fixture
def default_sigterm():
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    yield
    signal.signal(signal.SIGTERM, previous)


def test_sigterm_on_the_way_to_the_ready_pose_brings_the_arms_home(default_sigterm):
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    signal_partway_through_the_ready_move(robot, signal.SIGTERM)
    result = DreamRunner(robot, "x", settings=robot.settings, policy=policy).run(timeout_s=10)
    robot.disconnect()
    assert "ready pose: stopped" in result.stop_reason and result.rest == {"left": True, "right": True}
    assert_home(robot, motors)
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_a_move_whose_targets_cannot_be_read_still_holds_every_arm():
    robot, _ = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    robot.enable()
    held = []
    for side in robot.sides:
        hold = robot.arms[side].hold_current_position
        robot.arms[side].hold_current_position = lambda _h=hold, _s=side: (held.append(_s), _h())[1]

    def unreadable():
        raise OSError("bus gone")

    commanded = robot.arms["right"].get_commanded_positions
    robot.arms["right"].get_commanded_positions = unreadable
    with pytest.raises(OSError):
        robot.move_joints({s: np.radians(READY_DEG) for s in robot.sides}, 0.5)
    assert sorted(held) == ["left", "right"]
    robot.arms["right"].get_commanded_positions = commanded
    assert robot.stop() == {"left": True, "right": True}
    robot.disconnect()


def test_a_failed_start_reports_the_return_to_rest_while_it_runs():
    robot, motors, policy = make(settings={"ready_pose_deg": READY_DEG})
    stop = threading.Event()
    sim.once_enabled(robot, lambda: (time.sleep(0.3), stop.set()))
    runner = DreamRunner(robot, "x", settings=robot.settings, policy=policy)
    phases = []
    home = robot.stop
    robot.stop = lambda: (phases.append(runner.phase), home())[1]
    result = runner.run(timeout_s=10, stop_event=stop)
    robot.disconnect()
    assert phases == ["returning"] and runner.phase == "done" and result.rest == {"left": True, "right": True}


def test_move_joints_with_nothing_to_move_or_too_many_joints():
    robot, _ = sim.sim_robot("metal", sides=("left",))
    robot.connect()
    assert robot.move_joints({}, 0.5) is None
    with pytest.raises(ValueError, match="joints, not 9"):
        robot.move_joints({"left": [0.0] * 9}, 0.5)
    robot.disconnect()


def test_a_stop_between_the_arms_targets_reaches_neither_arm_afterwards():
    robot, _ = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    robot.enable()
    cancel = threading.Event()
    accepted = {}
    for side in robot.sides:
        move_to = robot.arms[side].move_to

        def tracked(q, *a, _m=move_to, _s=side, **k):
            accepted[_s] = _m(q, *a, **k)
            if _s == "left":
                cancel.set()                         # the stop lands as the left arm takes its target
            return accepted[_s]

        robot.arms[side].move_to = tracked
    assert robot.move_joints({s: np.radians(READY_DEG) for s in robot.sides}, 0.5, cancel) == "stopped"
    assert accepted == {"left": True, "right": False}
    assert robot.stop() == {"left": True, "right": True}
    robot.disconnect()
