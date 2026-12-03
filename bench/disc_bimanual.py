# SPDX-License-Identifier: GPL-3.0-only
"""Two-gripper IF42 candidate. Geometry supplies targets; simulation must establish feasibility."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from bench.kinematics import export_model, forward, top_down
from bench.span import arm_points
from bench.scenes import DISC_R, DISC_T, DISC_BEVEL, DISC_SEAT, DISC_MAT_CENTER, TABLE, POCKET_DEPTH
from bench.reference import both, wp


def grasp_poses(robot_usd, tilt=35, roll=0, lower_by=0):
    if not 0 <= lower_by < POCKET_DEPTH:
        raise ValueError('Lowering must leave the commanded fingertip above the table')
    q = [.5, 1., 1., -.6, 0., 0.]
    t = forward(export_model(robot_usd), q)
    clouds = arm_points(robot_usd, q, 'right', step=.0005)
    local = (np.vstack([clouds[n] for n in ('left_finger', 'right_finger')]) - t[:3, 3]) @ t[:3, :3]
    poses = {}
    for side, sign in [('right', -1), ('left', 1)]:
        rot = Rotation.from_euler('x', -sign * tilt, degrees=True).as_matrix() @ top_down(math.pi / 2)
        rot = Rotation.from_euler('y', sign * roll, degrees=True).as_matrix() @ rot
        v = local @ rot.T
        xshift = -v[np.argmin(v[:, 2]), 0] if roll else 0.
        v[:, 0] += xshift
        z = TABLE + POCKET_DEPTH + .00005 - v[:, 2].min()
        v[:, 2] += z
        radius = DISC_R - (v[:, 2] - TABLE) * math.tan(math.radians(DISC_BEVEL))
        mask = (v[:, 2] <= TABLE + DISC_T) & (abs(v[:, 0]) < radius)
        if not mask.any():
            raise ValueError('Fingertips do not reach the exposed bevel at this tilt')
        inset = np.max(-sign * v[mask, 1] + np.sqrt(radius[mask] ** 2 - v[mask, 0] ** 2))
        poses[side] = (np.array([DISC_SEAT[0] + xshift, DISC_SEAT[1] + sign * inset, z - lower_by]), rot)
    return poses


def two_gripper_plan(robot_usd, tilt=35, force=2., roll=0, lower_by=0):
    if not 0 < force <= 5.:
        raise ValueError('Candidate squeeze must be gentle (0 < force <= 5 N per arm)')
    poses = grasp_poses(robot_usd, tilt, roll, lower_by)
    def step(out=0., up=0., dx=0., press=False, steps=6, contact=True):
        arms = {}
        for side, sign in [('right', -1), ('left', 1)]:
            pos, rot = poses[side]
            push = dict(dir=[0, -sign, 0], force=force, part='disc', lead_start=0.) if press else None
            arms[side] = wp(pos + [dx, sign * out, up], 0., steps=steps, rot=rot, contact=contact, push=push)
        return both(arms['right'], arms['left'])
    plan = [step(out=.08, up=.08, steps=90, contact=False),
            step(out=.04, up=.04, steps=90, contact=False),
            step(out=.015, up=.015, steps=60, contact=False),
            step(out=.015, steps=60)]
    plan += [step(out=float(out)) for out in np.linspace(.014, 0., 15)]
    plan += [step(press=True) for _ in range(20)]
    plan += [step(up=float(z), press=True) for z in np.linspace(.00025, .015, 60)]
    lift_end = len(plan)
    distance = DISC_MAT_CENTER[0] - DISC_SEAT[0]
    plan += [step(up=.015, dx=float(x), press=True) for x in np.linspace(.001, distance, 120)]
    plan += [step(up=float(z), dx=distance, press=True) for z in np.linspace(.01475, .003, 48)]
    plan += [step(up=.003, dx=distance, out=float(out)) for out in np.linspace(.001, .025, 25)]
    plan += [step(up=.07, dx=distance, out=.04, steps=90), step(up=.07, dx=distance, out=.04, steps=60)]
    return plan, lift_end
