import numpy as np
import sim

from makermods_playground.dream import decode
from makermods_playground.dream.ik_pool import IKPool


def test_the_pool_solves_each_arm_as_this_process_does():
    robot, _ = sim.sim_robot("metal", sides=("left", "right"))
    robot.connect()
    iks = {side: robot.ik(side, "numpy") for side in robot.sides}
    module = robot.sdk.trajectory_ik
    jobs = {}
    for side, dx in (("left", 0.02), ("right", -0.03)):
        q = robot.joint_positions()[side][:6]
        jobs[side] = (sim.head_near(robot, side, dx=dx), q, [q, q], 0, 0.5)
    robot.disconnect()
    pool = IKPool(iks, module.__name__)
    try:
        solved = pool.solve(jobs)
    finally:
        pool.close()
    for side, job in jobs.items():
        here = decode.solve(iks[side], module, *job)
        np.testing.assert_allclose(solved[side].q, here.q, atol=1e-9)
        np.testing.assert_allclose(solved[side].grip, here.grip)
        assert solved[side].trace["skip"] == 0
