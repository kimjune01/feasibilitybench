# SPDX-License-Identifier: GPL-3.0-only
"""Candidate IF42 tip-and-grasp maneuver, with a measured gap before receiving."""
import functools
import math
import numpy as np
from scipy.spatial.transform import Rotation
from bench.kinematics import export_model, forward, quaternion_matrix, top_down
from bench.span import arm_points
from bench.reference import wp
from bench.scenes import DISC_R, DISC_T, DISC_BEVEL, DISC_SEAT, TABLE, POCKET_DEPTH, POCKET_GAP, POCKET_OUTER


@functools.lru_cache(maxsize=8)
def local_fingers(robot_usd, grip):
    q = [.5, 1., 1., -.6, 0., 0.]
    t = forward(export_model(robot_usd), q)
    clouds = arm_points(robot_usd, q, 'right', finger=-.0475 * grip, step=.0005)
    return {name: (clouds[name] - t[:3, 3]) @ t[:3, :3] for name in ('left_finger', 'right_finger')}


def tipping_plan(robot_usd, force=1., edge_inset=.0003, drag=.006):
    if not 0 < force <= 8. or not 0 <= edge_inset <= .002:
        raise ValueError('Use a gentle edge contact')
    rot = Rotation.from_euler('y', -15, degrees=True).as_matrix() @ Rotation.from_euler('x', 35, degrees=True).as_matrix() @ top_down(math.pi / 2)
    points = np.vstack(list(local_fingers(str(robot_usd), 0.).values())) @ rot.T
    tip = points[np.argmin(points[:, 2])]
    top_radius = DISC_R - DISC_T * math.tan(math.radians(DISC_BEVEL))
    touch = np.array([DISC_SEAT[0], DISC_SEAT[1] - top_radius + edge_inset, TABLE + DISC_T + .0001]) - tip
    def at(out=0., up=0., press=False, steps=6, contact=True):
        push = dict(dir=[0, 0, -1], force=force, part='disc', lead_start=0.) if press else None
        return wp(touch + [0, -out, up], 0., rot=rot, steps=steps, contact=contact, push=push)
    return [at(up=.08, steps=90, contact=False), at(up=.03, steps=60, contact=False),
            at(up=.005, steps=60, contact=False), at(steps=60),
            *[at(press=True) for _ in range(20)],
            *[at(out=float(d), press=True) for d in np.linspace(.0001, drag, math.ceil(drag/.0001))]]


def receiver_grasp(robot_usd, state, grip=.24):
    """An open left gripper aligned with the tilted disc, or None when its fingers lack clearance."""
    r = quaternion_matrix(state['quat'])
    normal, north = r[:, 2], r[:, 1]
    if normal[2] < .45 or north[2] < .15:
        return None
    # Jaw axis is the disc normal; tool axis approaches along the disc plane from its raised side.
    rot = np.column_stack([-normal, np.cross(-north, -normal), -north])
    clouds = local_fingers(str(robot_usd), grip)
    lower = max(clouds.values(), key=lambda v: v[:, 0].mean())
    distal = lower[lower[:, 2] > -.008]
    inner = distal[distal[:, 0] <= distal[:, 0].min() + .0005]
    pad = min(inner, key=lambda v: abs(v[1]) + abs(v[2] + .004))
    underside = np.asarray(state['pos']) + r @ np.array([0., DISC_R - .0015, 0.])
    pos = underside - rot @ pad - .0005 * normal
    world = np.vstack(list(clouds.values())) @ rot.T + pos
    lowest = float(world[:, 2].min())
    radius = np.linalg.norm(world[:, :2] - DISC_SEAT, axis=1)
    over_rim = (radius > DISC_R + POCKET_GAP) & (radius < POCKET_OUTER)
    rim_lowest = float(world[over_rim, 2].min()) if over_rim.any() else float('inf')
    if lowest <= TABLE + .0001 or rim_lowest <= TABLE + POCKET_DEPTH + .0001:
        return None
    return dict(pos=pos, rot=rot, grip=grip, lowest_finger_z=lowest, lowest_over_rim_z=rim_lowest,
                raised_edge_z=float((np.asarray(state['pos']) + r @ [0, DISC_R, 0])[2]))


def receiving_plan(grasp):
    pos, rot, grip = grasp['pos'], grasp['rot'], grasp['grip']
    outward = -rot[:, 2]
    def left(at, g=grip, steps=6, contact=True):
        return {'arms': {'left': wp(at, g, rot=rot, steps=steps, contact=contact)}}
    return [left(pos + .06*outward + [0,0,.03], steps=90, contact=False),
            left(pos + .03*outward, steps=60, contact=False),
            *[left(pos + float(d)*outward) for d in np.linspace(.029, 0., 30)],
            *[left(pos, float(g)) for g in np.linspace(grip, 0., 13)], left(pos, 0., steps=30)]
