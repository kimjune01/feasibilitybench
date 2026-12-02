# SPDX-License-Identifier: GPL-3.0-only
"""IF44 evidence: two arms through one round hole in a clear box's lid, one button each on the floor.

The lid sits 30 mm over the flush button caps, so only the fingers reach in; the wrist block (the flange, the
finger roots and the side camera, about 104 x 135 x 46 mm) stays above the lid. One arm alone leans in from its own
side; with both in, the wrist blocks and the forearms meet over the middle unless the hole lets the hands stand
further apart.

This is search evidence, not a proof (the user's call, 2026-11-15: "full proof is not needed"). The searches run
over the whole arms' joint ranges and minimise the hole radius a pose needs, with the collision hulls point-
sampled (which can only understate the radius a pose needs: a sample can miss a hull's farthest point in the lid):
  - one arm alone needs about 71 mm (SEARCH_ONE_ARM_M; seeds 70.7 to 71.7 mm), leaning in with its wrist joint at
    its limit;
  - both arms at once need about 87.5 mm (SEARCH_TWO_ARMS_M). The global search stalls well above that (four seeds,
    114 to 131 mm); local searches from the best pairs, repeated until they stopped improving, reached 87.5 mm,
    with no sampled points within 2 or 6 mm of the other arm's;
  - one free hand, any opening up to wide open, stays 36 mm short of pressing both caps through the no-go hole
    (SEARCH_ONE_HAND_BOTH_SHORT_M): open fingertips span 103 mm against 140 mm between the caps. At a 100 mm hole
    and above it gets within about 5 mm (the caps are nearly uncovered there), which is why the holes stay small.
The reference poses (bench/reference.py) are checked exactly, on the convex hulls of the whole arms.
"""
import functools
import itertools
import math

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

import bench.span as span

SEARCH_ONE_ARM_M = .0707
SEARCH_TWO_ARMS_M = .0875
SEARCH_TWO_ARMS_BEST = [0.93923, 1.87551, 1.23751, -0.87081, 0.52323, 1.26319,  # right, then left
                        -0.70492, 2.00714, 1.51272, -1.15893, -0.00673, -1.04612]
SEARCH_ONE_HAND_BOTH_SHORT_M = .0359
HAND_BODIES = ('link_5', 'link_6', 'left_finger', 'right_finger', 'camera_mount', 'camera_d405')


def arm_pieces(robot_usd, q, side, finger=0.):
    """Every convex collision piece of one arm in the world, [(body, (n, 3) vertices)], at joints q."""
    span.arm_points(robot_usd, q, side, finger)  # loads and caches the model
    (base, children, hulls, _, _), bases = span._MODELS[str(robot_usd)]
    out, k = [], [0]

    def go(b, t):
        n = span._name(b)
        for v, _ in hulls.get(n, []):
            out.append((n, (t[:3, :3] @ v.T).T + t[:3, 3]))
        for c, f0, f1i, kind, lim, ax in children.get(b, []):
            if kind == 'rev':
                j = span._rot(ax, q[k[0]])[0]; k[0] += 1
            else:
                j = np.eye(4)
                if kind == 'pri':
                    j[ax, 3] = finger
            go(c, t @ f0 @ j @ f1i)
    t = np.eye(4); t[:3, 3] = bases[side]
    go(base, t)
    return out


def slab_section(P, z0, z1):
    """Vertices of a convex piece's part between heights z0 and z1 (its own vertices there plus edge crossings)."""
    pts = [P[(P[:, 2] >= z0) & (P[:, 2] <= z1)]]
    for s in ConvexHull(P).simplices:
        for a, b in itertools.combinations(s, 2):
            for z in (z0, z1):
                za, zb = P[a, 2] - z, P[b, 2] - z
                if za * zb < 0:
                    pts.append((P[a] + (P[b] - P[a]) * za / (za - zb))[None])
    return np.vstack(pts)


def lid_reach(pieces, centre, z0, z1, half):
    """How far from the hole's axis any robot part gets inside the lid's thickness, over the lid's square
    footprint (half-width `half`). The part of a convex piece in the slab is the hull of slab_section, so its
    farthest point is one of those vertices: exact."""
    r = 0.
    for _, P in pieces:
        if P[:, 2].min() > z1 or P[:, 2].max() < z0:
            continue
        Q = slab_section(P, z0, z1)
        Q = Q[(abs(Q[:, 0] - centre[0]) <= half) & (abs(Q[:, 1] - centre[1]) <= half)]
        if len(Q):
            r = max(r, float(np.hypot(Q[:, 0] - centre[0], Q[:, 1] - centre[1]).max()))
    return r


def lowest_outside(pieces, holes, radius, centre, half):
    """The lowest point of any piece over the box floor (the square of half-width half) but outside the cap discs."""
    low = math.inf
    for _, P in pieces:
        out = (abs(P[:, 0] - centre[0]) < half) & (abs(P[:, 1] - centre[1]) < half)
        for h in holes:
            out &= np.hypot(P[:, 0] - h[0], P[:, 1] - h[1]) > radius
        if out.any():
            low = min(low, float(P[out, 2].min()))
    return low


def _hulls_meet(A, B):
    na, nb = len(A), len(B)
    eq = np.zeros((5, na + nb)); eq[:3, :na] = A.T; eq[:3, na:] = -B.T; eq[3, :na] = 1; eq[4, na:] = 1
    return linprog(np.zeros(na + nb), A_eq=eq, b_eq=[0, 0, 0, 1, 1], bounds=(0, None), method='highs').status == 0


def contacts(pa, pb, margin=0.):
    """Pairs of bodies whose convex pieces overlap (each grown by `margin` along its own bounding box test first,
    then an exact hull-intersection LP on the pieces pushed apart by nothing)."""
    hits = set()
    for (a, A), (b, B) in itertools.product(pa, pb):
        if (A.min(0) - margin > B.max(0)).any() or (B.min(0) - margin > A.max(0)).any():
            continue
        if margin == 0. and _hulls_meet(A, B):
            hits.add((a, b))
        elif margin > 0. and min_distance(A, B) < margin:
            hits.add((a, b))
    return hits


def min_distance(A, B):
    """Distance between the convex hulls of two point sets (Gilbert-style via a small QP on the Minkowski hull)."""
    from scipy.optimize import minimize
    na, nb = len(A), len(B)
    f = lambda w: np.sum((w[:na] @ A - w[na:] @ B) ** 2)
    cons = [{'type': 'eq', 'fun': lambda w: w[:na].sum() - 1}, {'type': 'eq', 'fun': lambda w: w[na:].sum() - 1}]
    w0 = np.r_[np.full(na, 1 / na), np.full(nb, 1 / nb)]
    r = minimize(f, w0, bounds=[(0, 1)] * (na + nb), constraints=cons, method='SLSQP', options={'maxiter': 300})
    return math.sqrt(max(r.fun, 0.))


# The searches. A hand is the point-sampled collision hulls of HAND_BODIES in the tool frame, its fingertips at
# the origin and the tool axis up; a pose is the fingertip spot, a rotation vector and (one hand) the opening.
# The floor is z = 0 at the cap tops, the lid's underside z = gap; caps at (0, +-half_apart).
DOWN_POSE = [0, 2.6, 1.6, -.5712, 0, 0]  # the tool straight down


def hand_cloud(robot_usd, finger=0., per_piece=600, seed=0):
    from bench.kinematics import export_model, forward
    rng = np.random.default_rng(seed)
    t = forward(export_model(robot_usd), DOWN_POSE, side='right')
    out = []
    for n, P in arm_pieces(robot_usd, DOWN_POSE, 'right', finger):
        if n not in HAND_BODIES:
            continue
        P = (P - t[:3, 3]) @ t[:3, :3]  # tool frame: z toward the fingertips
        tri = P[ConvexHull(P).simplices]; idx = rng.integers(len(tri), size=per_piece)
        a = rng.random((per_piece, 2)); m = a.sum(1) > 1; a[m] = 1 - a[m]
        out.append(np.vstack([P, tri[idx, 0] + a[:, :1] * (tri[idx, 1] - tri[idx, 0]) + a[:, 1:] * (tri[idx, 2] - tri[idx, 0])]))
    C = np.vstack(out)
    return np.c_[C[:, 0], C[:, 1], C[:, 2].max() - C[:, 2]]  # tip at z = 0, axis up


def _layout():
    from bench.scenes import HOLE_BUTTONS, HOLE_CAP_R, HOLE_CENTER, HOLE_LID_GAP, HOLE_LID_T
    return math.dist(HOLE_BUTTONS[0], HOLE_CENTER), HOLE_CAP_R, HOLE_LID_GAP, HOLE_LID_T


def _floor_penalty(X, caps, capr):
    over = np.zeros(len(X), bool)
    for c in caps:
        over |= np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]) < capr
    return float(np.clip(-X[~over, 2], 0, None).sum()) * 50


@functools.lru_cache(maxsize=None)
def _arm_samples(robot_usd, per_piece=250, seed=0):
    """Each body's collision hulls as points in its own frame: the vertices plus per_piece samples on the faces."""
    span.arm_points(robot_usd, [0.] * 6, 'right', 0.)
    (base, children, hulls, _, _), bases = span._MODELS[str(robot_usd)]
    rng = np.random.default_rng(seed); local = {}
    for n, pieces in hulls.items():
        out = []
        for v, _ in pieces:
            tri = v[ConvexHull(v).simplices]; idx = rng.integers(len(tri), size=per_piece)
            a = rng.random((per_piece, 2)); m = a.sum(1) > 1; a[m] = 1 - a[m]
            out.append(np.vstack([v, tri[idx, 0] + a[:, :1] * (tri[idx, 1] - tri[idx, 0])
                                  + a[:, 1:] * (tri[idx, 2] - tri[idx, 0])]))
        local[n] = np.vstack(out)
    return base, children, bases, local


def arm_cloud(robot_usd, q, side, finger=0.):
    """One arm's point-sampled collision hulls in the world at joints q and gripper opening `finger`."""
    base, children, bases, local = _arm_samples(str(robot_usd))
    out, k = [], [0]

    def go(b, t):
        n = span._name(b)
        if n in local and n != 'arm':
            out.append((t[:3, :3] @ local[n].T).T + t[:3, 3])
        for c, f0, f1i, kind, lim, ax in children.get(b, []):
            if kind == 'rev':
                j = span._rot(ax, q[k[0]])[0]; k[0] += 1
            else:
                j = np.eye(4)
                if kind == 'pri':
                    j[ax, 3] = finger
            go(c, t @ f0 @ j @ f1i)
    t = np.eye(4); t[:3, 3] = bases[side]
    go(base, t)
    return np.vstack(out)


def _arm_cost(robot_usd, q, side):
    """(radius the lid hole must have, penalty, cloud) for one arm pressing its own cap at joints q. The penalty
    is zero when the points over the cap reach 4 mm below the floor, the tool centre is over the cap, nothing
    else inside the box is below the floor and nothing is in the walls."""
    from bench.kinematics import export_model, forward
    from bench.scenes import (HOLE_BOX_HALF as half, HOLE_BUTTONS, HOLE_CAP_R as capr, HOLE_CENTER as c,
                              HOLE_FLOOR_TOP as floor, HOLE_LID_GAP as gap, HOLE_LID_T as thick, HOLE_WALL)
    cap = HOLE_BUTTONS[0] if side == 'right' else HOLE_BUTTONS[1]
    X = arm_cloud(robot_usd, q, side); tcp = forward(_model(str(robot_usd)), q, side)[:3, 3]
    over = np.hypot(X[:, 0] - cap[0], X[:, 1] - cap[1]) < capr - .003
    pen = max(0., (X[over, 2].min() - (floor - .004)) if over.any() else .2) * 20
    pen += max(0., math.hypot(tcp[0] - cap[0], tcp[1] - cap[1]) - (capr - .004)) * 20
    inside = (abs(X[:, 0] - c[0]) < half) & (abs(X[:, 1] - c[1]) < half)
    outside = inside.copy()
    for h in HOLE_BUTTONS:
        outside &= np.hypot(X[:, 0] - h[0], X[:, 1] - h[1]) > capr
    pen += float(np.clip(floor + .001 - X[outside, 2], 0, None).sum()) * 5
    s = inside & (X[:, 2] > floor + gap - .001) & (X[:, 2] < floor + gap + thick + .001)
    need = float(np.hypot(X[s, 0] - c[0], X[s, 1] - c[1]).max()) if s.any() else 0.
    wall = inside & (X[:, 2] < floor + gap + thick) & (
        (abs(X[:, 0] - c[0]) > half - HOLE_WALL) | (abs(X[:, 1] - c[1]) > half - HOLE_WALL))
    return need, pen + wall.sum() * .002, X


@functools.lru_cache(maxsize=None)
def _model(robot_usd):
    from bench.kinematics import export_model
    return export_model(robot_usd)


def _limits(robot_usd):
    return [tuple(j['limits']) for j in _model(str(robot_usd))['joints']]


def search_one_arm(side='right', robot_usd=None, seed=1, iterations=300):
    """Smallest hole radius one arm alone needs to press its cap, over its whole joint range: (radius, q)."""
    from scipy.optimize import differential_evolution
    robot_usd = str(robot_usd or _robot())
    r = differential_evolution(lambda q: sum(_arm_cost(robot_usd, q, side)[:2]), _limits(robot_usd), seed=seed,
                               maxiter=iterations, popsize=30, polish=False, init='sobol', tol=1e-9)
    return _arm_cost(robot_usd, r.x, side)[0], r.x.tolist()


def search_two_arms(robot_usd=None, seed=1, iterations=300, gap_m=.004, around=None, width=.3):
    """Smallest hole radius both arms need at once, each pressing its own cap, no sampled points within gap_m
    of the other arm's: (radius, right q + left q). Over the whole joint ranges, or within `width` of each joint
    of the pair `around` (a local search, started from it)."""
    from scipy.optimize import differential_evolution
    from scipy.spatial import cKDTree
    robot_usd = str(robot_usd or _robot()); bounds = _limits(robot_usd) * 2

    def cost(v):
        a, pa, A = _arm_cost(robot_usd, v[:6], 'right'); b, pb, B = _arm_cost(robot_usd, v[6:], 'left')
        d, _ = cKDTree(A).query(B, distance_upper_bound=gap_m)
        return max(a, b) + pa + pb + np.isfinite(d).sum() * .002
    if around is None:
        r = differential_evolution(cost, bounds, seed=seed, maxiter=iterations, popsize=25, polish=False,
                                   init='sobol', tol=1e-9)
    else:
        x0 = np.clip(around, [l for l, _ in bounds], [h for _, h in bounds])
        bounds = [(max(l, x - width), min(h, x + width)) for (l, h), x in zip(bounds, x0)]
        r = differential_evolution(cost, bounds, seed=seed, maxiter=iterations, popsize=10, polish=False,
                                   init='sobol', tol=1e-9, x0=x0)
    return max(_arm_cost(robot_usd, r.x[:6], 'right')[0], _arm_cost(robot_usd, r.x[6:], 'left')[0]), r.x.tolist()


def search_one_hand_both(radius, robot_usd=None, seed=4, iterations=400):
    """How far short one hand stays of pressing both caps at once through a hole of `radius`, at any opening
    from closed to wide open: the sum over the caps of how far its lowest point over the cap is above pressed."""
    from bench.scenes import BUTTON_DEPTH
    from scipy.optimize import differential_evolution
    from scipy.spatial.transform import Rotation
    robot_usd = robot_usd or _robot(); half, capr, gap, thick = _layout()
    clouds = [hand_cloud(robot_usd, -.0475 * k / 8, per_piece=500) for k in range(9)]
    caps = [(0., -half), (0., half)]

    def short(v):
        X = clouds[int(round(v[6]))] @ Rotation.from_rotvec(v[3:6]).as_matrix().T + v[:3]
        pen = _floor_penalty(X, caps, capr) * 20 / 50
        s = (X[:, 2] > gap) & (X[:, 2] < gap + thick)
        pen += float(np.clip(np.hypot(X[s, 0], X[s, 1]) - radius, 0, None).sum()) * 20
        miss = 0.
        for c in caps:
            over = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]) < capr
            miss += max(0., (X[over, 2].min() if over.any() else .1) + BUTTON_DEPTH)
        return miss + pen
    b = [(-.1, .1), (-.12, .12), (-.01, .12)] + [(-math.pi, math.pi)] * 3 + [(0, 8)]
    return float(differential_evolution(short, b, seed=seed, maxiter=iterations, popsize=40, polish=False,
                                        init='sobol').fun)


def _robot():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
