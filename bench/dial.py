# SPDX-License-Identifier: GPL-3.0-only
"""IF47 geometry and evidence: how far one grasp can turn a spring-return dial in a recess. Pure Python.

The dial is a disc at the bottom of a fixed round bore (the recess). Its top is frictionless and flat but for
two holes on opposite sides, sized for the tips of the wide-open gripper, like a pin spanner. Only those
holes can turn it: the disc's top and rim are frictionless, so any other push passes through its axis. A
spring turns it back to its stop the moment nothing holds it, far faster than the wrist can unwind (below).
Only the right hand can hold it: the left cannot reach it upright, as the recess demands (search below).

The certificate, for one continuous grasp of the right hand:
  1. While anything holds the dial, some robot point is below the disc's top, so inside a hole. The open
     fingers straddle a round post in the disc's middle, and the coned bore round them keeps the hand upright
     and centred, so only the wide-open fingertips get there, and the holes' direction stays within `delta`
     of the hand's yaw (search: `misalignment`).
  2. The hand's yaw, followed continuously, stays within [lo, hi] while any point is in a hole (search; about
     the wrist roll's 240 degrees plus a little from joint 1 and tilt).
  The holes point along DIAL_ZERO at the stop, near the low end, so a grasp that ends with the hand at yaw
  psi <= hi leaves the dial at most psi + delta: one grasp turns it at most hi - DIAL_ZERO + delta.
  3. A new grasp starts over: once let go, the spring returns the dial to the stop in about 0.2 s, while
     bringing the hand back round to grip the holes at a new angle takes over a second at 1 rad/s.

Each search is differential evolution, then local refinement, over the arm's six joints, the finger opening
and the dial's angle: search evidence, not a proof. Poses with any hull point (vertices and points along
every hull edge, 2 mm apart) inside a solid cannot happen and are dropped.
"""
import math

import numpy as np
from scipy.optimize import differential_evolution, minimize

TABLE = .76
SIDE = 'right'                      # the arm the searches move (a script may set 'left')
DIAL = (.55, -.35)                  # the axis on the table, 0.30 m from the right arm's base
DISC_TOP, DISC_R, DISC_T = .801, .065, .012
HOLE_R = (.0445, .0530)             # the holes' inner and outer radius
HOLE_MID = sum(HOLE_R) / 2
HOLE_HALF = .010 / HOLE_MID         # each hole spans 20 mm along its centre line (rad, half)
HOLE_DEPTH = .008
POST_R, POST_H = .044, .025         # a round post the open fingers straddle: it keeps them wide open and centred
BORE_BOTTOM = DISC_TOP + .001       # the recess's wall stops 1 mm over the disc
BORE_TOP = BORE_BOTTOM + .030
BORE_RI = (.0555, .0655)            # a cone, bottom to top: the open fingers flare 4 mm per 10 mm up
BORE_RO = .070
HOUSING_HALF = .072                 # the clear housing round the disc, paddle and domino (square)
HOUSING_SKIN = .004
LID_TOP = BORE_BOTTOM + HOUSING_SKIN
OPEN = -.04695                      # the finger joint wide open (0 is closed)
STEP = .002                         # edge sampling for the solids check

# The indicator: a paddle under the disc knocks a small domino over.
DOMINO = (.024, .012, .004)         # height, width (radial), thickness (along the sweep), m
DOMINO_KG = .003
DOMINO_RADIUS = .036                # its centre from the axis
PADDLE_R = (.020, .052)             # the paddle's blade, from the axis
PADDLE_Z = (TABLE + .010, DISC_TOP - DISC_T - .002)
PADDLE_T = .003
STOP_MAX = math.radians(320)        # the dial's far stop (both scenes)
SPRING_NM_PER_RAD, SPRING_PRELOAD = .02, .5   # torque k (theta + preload) toward the stop
SPRING_DAMPING = .003


DOWN_Z = .007                       # the domino's centre this low over the table: it lies down (standing: 12 mm)


def domino_angle(turn):
    """Where the domino's centre stands on the sweep (rad from the paddle at the stop) for the paddle's leading
    face to first touch it at `turn`: the domino's trailing face, inner corner first, is hit when the blade's
    face gets there."""
    H, W, T = DOMINO
    x = DOMINO_RADIUS - W / 2  # the inner corner reaches the face first
    return turn + math.atan(T / 2 / x) + math.asin(PADDLE_T / 2 / math.hypot(x, T / 2))


def first_contact(phi):
    """The dial's turn at which the paddle first touches a domino centred at phi (the inverse, over the whole
    trailing face)."""
    H, W, T = DOMINO
    xs = np.linspace(DOMINO_RADIUS - W / 2, DOMINO_RADIUS + W / 2, 101)
    return float(min(phi - math.atan(T / 2 / x) - math.asin(PADDLE_T / 2 / math.hypot(x, T / 2)) for x in xs))


def _points(robot_usd, q, finger):
    from bench.span import arm_points
    d = arm_points(robot_usd, q, SIDE, finger=finger, step=STEP)
    return np.vstack([v for n, v in d.items() if n != 'arm'])


def yaw(robot_usd, q):
    """The hand's yaw: the direction of the finger opening, projected on the table (rad)."""
    from bench.kinematics import export_model, forward
    t = forward(export_model(robot_usd), q, SIDE)
    x = t[:3, 0]
    return math.atan2(x[1], x[0])


def lifted_yaw(robot_usd, q):
    """The hand's yaw followed continuously over the joint box: joint 1 minus joint 6 plus a quarter turn when
    the hand points down (the YAM's axes), plus the small remainder from the other joints."""
    base = q[0] - q[5]
    return base + (yaw(robot_usd, q) - base - YAW_OFFSET + math.pi) % (2 * math.pi) - math.pi + YAW_OFFSET


YAW_OFFSET = math.pi / 2  # yaw = J1 - J6 + 90 degrees with the hand pointing straight down


def _polar(P):
    dx, dy = P[:, 0] - DIAL[0], P[:, 1] - DIAL[1]
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def bore_radius(z):
    return BORE_RI[0] + (BORE_RI[1] - BORE_RI[0]) * np.clip((z - BORE_BOTTOM) / (BORE_TOP - BORE_BOTTOM), 0, 1)


def in_hole(P, theta):
    """Points inside either hole with the dial at theta."""
    r, a = _polar(P)
    off = (a - theta + math.pi / 2) % math.pi - math.pi / 2  # to the nearer of the two holes
    return (r >= HOLE_R[0]) & (r <= HOLE_R[1]) & (abs(off) <= HOLE_HALF) & (P[:, 2] < DISC_TOP) & (P[:, 2] >= DISC_TOP - HOLE_DEPTH)


def blocked(P, theta):
    """How deep points sit inside solids: the housing and its lid (but the bore), the bore's wall, the disc
    (but its holes) and its post, the table."""
    r, _ = _polar(P)
    z = P[:, 2]
    box = (abs(P[:, 0] - DIAL[0]) < HOUSING_HALF) & (abs(P[:, 1] - DIAL[1]) < HOUSING_HALF) & (z < LID_TOP)
    open_ = (((r < bore_radius(z)) & (z >= BORE_BOTTOM)) | ((z >= DISC_TOP) & (z < BORE_BOTTOM) & (r < DISC_R + .001))
             | in_hole(P, theta))
    wall = (r >= bore_radius(z)) & (r < BORE_RO) & (z >= BORE_BOTTOM) & (z < BORE_TOP)
    post = (r < POST_R) & (z >= DISC_TOP) & (z < DISC_TOP + POST_H)
    d = (np.where(box & ~open_, LID_TOP - z, 0.) + np.where(wall, BORE_TOP - z, 0.)
         + np.where(post, DISC_TOP + POST_H - z, 0.))
    return float(np.clip(d, 0, None).sum()) + float(np.clip(TABLE - z, 0, None).sum())


def _state(robot_usd, x):
    q, finger, theta = np.asarray(x[:6]), float(x[6]), float(x[7])
    P = _points(robot_usd, q, finger)
    return q, theta, P, blocked(P, theta), in_hole(P, theta)


def _engage_gap(P, theta):
    """A search penalty: how far the nearest point is from being in a hole."""
    r, a = _polar(P)
    off = (a - theta + math.pi / 2) % math.pi - math.pi / 2
    gap = (np.maximum(HOLE_R[0] - r, 0) + np.maximum(r - HOLE_R[1], 0) + np.maximum(abs(off) - HOLE_HALF, 0) * HOLE_MID
           + np.maximum(P[:, 2] - (DISC_TOP - .0005), 0))
    return float(gap.min())


def feasible_value(robot_usd, x, value, penalty=True):
    """value(q, theta) for an engaged pose that can happen, else (with penalty) minus how far it is off."""
    q, theta, P, dip, hole = _state(robot_usd, x)
    if dip > 0 or not hole.any():
        return -(100 * dip + 10 * (0. if hole.any() else _engage_gap(P, theta))) - 10. if penalty else None
    return value(q, theta)


def misalignment(robot_usd, q, theta):
    """How far the holes' direction is from the hand's yaw (rad, either hole)."""
    return abs((theta - yaw(robot_usd, q) + math.pi / 2) % math.pi - math.pi / 2)


def bounds(robot_usd):
    from bench.kinematics import export_model
    lim = [tuple(j['limits']) for j in export_model(robot_usd)['joints']]
    return lim + [(OPEN, 0.), (-math.pi, math.pi)]


def engaged_seeds(robot_usd, yaws, depth=.004):
    """Poses with the open fingertips `depth` into the holes, the hand straight down over the axis and the
    holes along the hand: (6 joints, finger, dial angle) for each yaw IK reaches."""
    from bench.kinematics import export_model, solve_ik, top_down
    from bench.reference import FINGERTIP
    m, out, q = export_model(robot_usd), [], [0, 1., 1., 0, 0, 0]
    for y in yaws:
        r = solve_ik(m, [*DIAL, DISC_TOP - depth + FINGERTIP], top_down(y), q, SIDE, attempts=8)
        if r['converged']:
            q = r['joints']
            out.append([*q, OPEN, (y + math.pi) % (2 * math.pi) - math.pi])
    return np.array(out)


def search(robot_usd, cost, seed=1, iterations=60, popsize=20, x0=None, seeds=None):
    """Maximise cost over (6 joints, finger, dial angle), starting from `seeds` (poses) and random ones.
    Returns (value, x)."""
    lim = np.array(bounds(robot_usd))
    f = lambda x: -cost(x)
    if x0 is None:
        n = popsize * len(lim)
        rng = np.random.default_rng(seed)
        init = rng.uniform(lim[:, 0], lim[:, 1], (n, len(lim)))
        if seeds is not None and len(seeds):
            k = min(len(seeds) * 3, n)
            pick = seeds[rng.integers(0, len(seeds), k)]
            init[:k] = np.clip(pick + rng.normal(0, .01, pick.shape) * [1, 1, 1, 1, 1, 1, .02, 1], lim[:, 0], lim[:, 1])
        r = differential_evolution(f, lim, seed=seed, maxiter=iterations, init=init, tol=1e-8, polish=False)
        x0, best = r.x, r.fun
    else:
        best = f(x0)
    p = minimize(f, x0, method='Nelder-Mead', bounds=lim, options={'xatol': 1e-6, 'fatol': 1e-7, 'maxiter': 4000})
    x = p.x if p.fun < best else x0
    return -min(p.fun, best), np.asarray(x)


# The searches (2026-11-17; scratch dsearch.py and dleft.py, one process each, single-threaded numpy): from 48
# engaged IK poses and random ones, differential evolution then Nelder-Mead. Right hand's yaw with a point in a
# hole: -42.2 to 206.0 degrees. Worst misalignment: 29.8 degrees (four seeds: 26.9, 29.8, 24.2, 18.8), a fingertip
# just touching a hole's edge with the hand off centre along the fingers' width. The left arm: no pose with a
# point in a hole (two seeds, best penalty -10.19).
YAW_LO, YAW_HI = -.7366, 3.5946
MISALIGN = .5194
LEFT_ENGAGE_BEST = -10.19
DIAL_ZERO = math.radians(-30)          # the holes' direction at the stop: 12 degrees inside the hand's low end
BOUND_TURN = YAW_HI - DIAL_ZERO + MISALIGN   # 265.7 degrees
TURN_MARGIN = 1.03                     # for what the searches may have missed
GO_TURN, NO_GO_TURN = math.radians(200), math.radians(280)   # the paddle's first touch on the domino
TOPPLE = math.radians(8)               # further turn that tips the domino over
REFERENCE_REACH = math.radians(230)    # how far the reference turns the hand top-down (to yaw 200)
