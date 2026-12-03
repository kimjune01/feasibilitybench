# SPDX-License-Identifier: GPL-3.0-only
"""IF46 geometry and evidence: how fast the YAM can flip a seesaw that flings a golf ball up a tube (every
joint capped at 1 rad/s, the sim's joint velocity limit). Pure Python (numpy, scipy); the scene builds from
these numbers.

The seesaw turns on a fixed pivot inside a sealed clear case. The robot reaches it only through a plunger: a
cap in a fixed sleeve on the case, sliding straight down onto the seesaw's short end. The cap fills the sleeve
over its whole stroke, so nothing else gets into the case.

The certificate, link by link:
  1. The plunger moves only along its axis, and nothing bounces (restitution 0), so it never moves down
     faster than the fastest robot point touching it: a dead push leaves it no faster than the pusher, and
     friction on its side can only drag it toward the pusher's speed.
  2. Its round tip, radius r, rests on the seesaw's top face, which lies in the pivot's plane, at a from the
     pivot. With the seesaw at angle t (short end up) the tip's centre is (r + a sin t) / cos t above the
     pivot, so the plunger descends (a + r sin t) / cos^2 t >= a per radian: the seesaw spins at most v / a.
  3. The ball sits in a cup on the long end. A dead cup flings it no faster than the cup's farthest point
     from the pivot moves, spin * b_out, and it rises at most u^2 / (2 g) above its release (the seesaw
     level, where it stops dead). The long end is the heavy one, so gravity only slows the flip.

Link 1 needs the fastest downward speed of any robot point that can be in the sleeve. For one pose and one
point that is sum_i |dz/dq_i| over the box |qdot_i| <= 1: exact. Over poses it is a search (differential
evolution, then local refinement), as in bench/hole.py: search evidence, not a proof. Poses with a hull
vertex inside a solid (the sealed case, the sleeve's wall, the table) cannot happen and are dropped; an edge
can cross a solid with every vertex outside, and those poses stay in, which only loosens the bound.
The historical search used closed fingers and sampled hull vertices; it is not a
certificate over all gripper configurations or collision-free trajectories. The executable reference
uses a separately checked open-finger pose. Neither a kinematic speed nor the ideal carried rise proves
a successful launch in the simulator.
"""
import math

import numpy as np
from scipy.optimize import differential_evolution, minimize

TABLE, G = .76, 9.81

# The seesaw: its top face lies in the pivot's plane (the bar hangs below it); at rest the long end is down.
PIVOT, PIVOT_Z = (.53, 0.), TABLE + .070
SHORT, LONG = .10, .19                     # the ends from the pivot
BAR_W, BAR_T, SEESAW_KG = .04, .012, .05
TILT = math.radians(15)                     # at rest; the stop is level

# The plunger, on the short end's side of the pivot.
PLUNGER_A = .08                             # its axis from the pivot, along the seesaw
TIP_R = .006                                # its round tip
CAP_R, SLEEVE_RI, SLEEVE_RO = .018, .020, .024
SLEEVE_TOP, SLEEVE_BOTTOM = PIVOT_Z + .053, PIVOT_Z + .0275
CAP_RECESS = .002                           # the cap's top under the sleeve's rim at rest
PLUNGER_KG = .010

# The cup and the ball (a regulation golf ball: 42.67 mm, 45.93 g).
CUP_B, CUP_RI, CUP_RO, CUP_H = .16, .012, .020, .010   # the ball's seat holds to 25 degrees of tilt
GOLF_R, GOLF_KG = .021335, .04593
B_OUT = math.hypot(CUP_B + CUP_RI, CUP_H)   # the cup's farthest point from the pivot

# The case: sealed but for the sleeve and the ball's tube, which the bell closes.
CASE_X, CASE_HALF_W, CASE_SKIN = (-.14, .22), .05, .004   # x from the pivot
CASE_TOP = PIVOT_Z + SHORT * math.sin(TILT) + .002         # 2 mm over the short end at rest
TUBE_RI, TUBE_SKIN = .025, .003
BELL_TOL = .008   # the bell hangs this far over the goal line: a touch stays over it for 40 ms, over a 30 Hz step


def tip_height(t):
    """The plunger tip's centre above the pivot with the seesaw at t rad (short end up)."""
    return (TIP_R + PLUNGER_A * math.sin(t)) / math.cos(t)


STROKE = tip_height(TILT) - tip_height(0.)
CAP_TOP = SLEEVE_TOP - CAP_RECESS            # at rest
CAP_ABOVE_TIP = CAP_TOP - (PIVOT_Z + tip_height(TILT))
CAP_BELOW_TIP = .0012                       # the cap's cylinder ends this far below the tip's centre


def plunger_x():
    return PIVOT[0] - PLUNGER_A


def ball_rest(t):
    """The ball's centre with the seesaw at t rad (long end down), seated on the cup's rim."""
    h = CUP_H + math.sqrt(GOLF_R ** 2 - CUP_RI ** 2)  # above the seesaw's top face
    return (PIVOT[0] + CUP_B * math.cos(t) + h * math.sin(t), PIVOT[1], PIVOT_Z - CUP_B * math.sin(t) + h * math.cos(t))


def _points(robot_usd, q, side):
    from bench.span import arm_points
    d = arm_points(robot_usd, q, side)
    names = [n for n in d if n != 'arm']
    return np.vstack([d[n] for n in names]), np.concatenate([[n] * len(d[n]) for n in names])


def jacobians(robot_usd, q, side, eps=1e-6):
    """Every collision-hull vertex of one arm (n, 3), their names, and their Jacobians (n, 3, 6)."""
    P, names = _points(robot_usd, q, side)
    cols = []
    for i in range(6):
        dq = np.array(q, float); dq[i] += eps
        cols.append((_points(robot_usd, dq, side)[0] - P) / eps)
    return P, names, np.stack(cols, -1)


def in_sleeve(P):
    """Points that could touch the plunger: inside the sleeve, from the cap's top at rest (it only goes down)
    to the sleeve's bottom, the gap round the cap included."""
    r = np.hypot(P[:, 0] - plunger_x(), P[:, 1] - PIVOT[1])
    return (r <= SLEEVE_RI) & (P[:, 2] <= CAP_TOP) & (P[:, 2] >= SLEEVE_BOTTOM)


def blocked(P):
    """How deep a pose's hull vertices sit inside solids: the sealed case (all of it but the sleeve), the
    sleeve's wall, the table. A pose with any is impossible."""
    x0, x1 = PIVOT[0] + CASE_X[0], PIVOT[0] + CASE_X[1]
    r = np.hypot(P[:, 0] - plunger_x(), P[:, 1] - PIVOT[1])
    top = CASE_TOP + CASE_SKIN
    case = (P[:, 0] > x0) & (P[:, 0] < x1) & (abs(P[:, 1] - PIVOT[1]) < CASE_HALF_W) & (P[:, 2] < top) & ~in_sleeve(P)
    wall = (r > SLEEVE_RI) & (r < SLEEVE_RO) & (P[:, 2] < SLEEVE_TOP) & (P[:, 2] > SLEEVE_BOTTOM)
    depth = np.where(case, top - P[:, 2], 0.) + np.where(wall & ~case, SLEEVE_TOP - P[:, 2], 0.)
    return float(np.clip(depth, 0, None).sum()) + float(np.clip(TABLE - P[:, 2], 0, None).sum())


def _guide(P):
    """A search penalty: how far the arm's nearest point is from the cap at rest."""
    d = np.hypot(np.hypot(P[:, 0] - plunger_x(), P[:, 1] - PIVOT[1]) - 0., 0.)
    return 10 * float(np.min(np.maximum(d - SLEEVE_RI, 0) + abs(P[:, 2] - CAP_TOP)))


def speed_at(robot_usd, q, side, penalty=False):
    """The fastest any robot point in the sleeve can move down at this pose (m/s), and which point and joint
    speeds: exact for the pose. Impossible poses score 0 (with `penalty`, minus how far off they are)."""
    P, names, J = jacobians(robot_usd, q, side)
    m = in_sleeve(P)
    dip = blocked(P)
    if dip > 0 or not m.any():
        return (-(100 * dip + (0. if m.any() else _guide(P))), None) if penalty else (0., None)
    v = np.abs(J[m][:, 2, :]).sum(1)
    k = int(np.argmax(v))
    qdot = -np.sign(J[m][k][2])
    return float(v[k]), (P[m][k], names[m][k], qdot)


def search(robot_usd, side, cost, seed=1, iterations=80, popsize=25):
    """Differential evolution over the arm's joints, then a local polish. Returns (value, joints)."""
    from bench.kinematics import export_model
    lim = np.array([j['limits'] for j in export_model(robot_usd)['joints']])
    f = lambda q: -cost(q)
    r = differential_evolution(f, lim, seed=seed, maxiter=iterations, popsize=popsize, tol=1e-8, polish=False)
    p = minimize(f, r.x, method='Nelder-Mead', bounds=lim, options={'xatol': 1e-5, 'fatol': 1e-6, 'maxiter': 3000})
    q = p.x if p.fun < r.fun else r.x
    return -min(p.fun, r.fun), np.asarray(q)


def spin(speed):
    """The fastest the plunger at `speed` m/s can spin the seesaw (rad/s)."""
    return speed / PLUNGER_A


def rise(speed):
    """How far the ball's centre can rise above its release when the plunger is struck at `speed`."""
    return (spin(speed) * B_OUT) ** 2 / (2 * G)


def carried_rise(speed):
    """The rise if the ball rides the cup rigidly to the stop: its centre's upward speed is spin * CUP_B."""
    return (spin(speed) * CUP_B) ** 2 / (2 * G)


# The search (2026-11-16; scratch runs pl.py and plf2/plf3.py, about 10 min each): differential evolution, then
# Nelder-Mead, three seeds per arm, with the case and sleeve as built. Fastest any point gets into the sleeve:
# 1.0675 m/s (the right hand's wrist camera; the left arm's best was 0.99). The fastest clean strike, a fingertip
# within 14 mm of the cap's axis that follows the cap 15 mm down before the hand meets the sleeve: 1.0485 m/s.
BOUND_SPEED = 1.0675
SPEED_MARGIN = 1.03          # for what the search may have missed
STRIKE = {'side': 'right', 'speed': 1.0485,
          'q': [1.034846, 1.213134, 0.446017, 0.358514, 0.108788, -1.84272],
          'qdot': [-1.0, 1.0, -1.0, -1.0, -1.0, -1.0]}
# A dead strike shares the arm's momentum with the plunger, seesaw and ball, and the drives win some back over
# the stroke; the go line sits at this share of the carried rise. To calibrate on the GPU.
GO_FRACTION = .80
GO_BELL_RISE = GO_FRACTION * carried_rise(STRIKE['speed'])
NO_GO_BELL_RISE = rise(BOUND_SPEED * SPEED_MARGIN)
