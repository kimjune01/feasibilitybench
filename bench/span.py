# SPDX-License-Identifier: GPL-3.0-only
"""IF43 certificate: how far apart two points of one YAM arm can be while both touch button caps.

A button cap is pressed by touching it, and every point of a cap lies at most `cap_top` above the table (the
base's origin, on the tabletop). So two caps pressed by one arm at once need two of its points at most
`cap_top` high, as far apart as the caps' nearest points. This bounds that distance over every pose.

Which parts get that low: the fixed base never moves, and link_1 turns about the vertical joint-1 axis, so its
height never changes; its lowest point stays above `cap_top`. Joint 1 also leaves every height to joint 2,
so link_2's points that get low are found exactly: on a fine grid of joint-2 angles each convex collision hull
is clipped at `cap_top` plus the grid's slack (no point moves farther between grid angles), and the convex hull
of the clipped pieces, in link_2's frame, holds every low point of link_2 (the upper arm near the elbow).
Everything past joint 3 counts as low.

Cases, with P the upper arm's low points and D everything past joint 3 (fingers at both ends of travel; distance
is convex in a finger's slide):
  P with D: joints 1 and 2 move both rigidly, so the distance depends on joints 3 to 6 only. Branch and bound
    over those four, as in bench/reach.py: a box's value at its centre plus sum_i R_i * halfwidth_i bounds it.
    Pairs that cannot reach the target even by the triangle inequality through joint 3 are dropped first.
  D with D: through joint 4, the forearm's farthest point from it plus the farthest anything past it gets.
  P with P: P's diameter.

`python -m bench.span [metres]` re-proves CERTIFIED_SPAN_M (about 4 minutes).
"""
import math
import sys
import numpy as np

CAP_TOP_MAX_M = .040      # caps' top above the table: link_1 bottoms out at 0.0593
ATTAINED_SPAN_M = .7025   # farthest pair the search finds (upper arm under the elbow to a fingertip)
# python -m bench.span (2026-11-11, 4 min, 0.63 M boxes): proved.
CERTIFIED_SPAN_M = .75


def _name(path):
    return path.rsplit('/', 1)[-1]


def _rot(ax, q):
    q = np.atleast_1d(q)
    c, s = np.cos(q), np.sin(q)
    r = np.tile(np.eye(4), (len(q), 1, 1)); i, j = [(1, 2), (2, 0), (0, 1)][ax]
    r[:, i, i] = c; r[:, i, j] = -s; r[:, j, i] = s; r[:, j, j] = c
    return r


def _model(robot_usd):
    from bench.reach import _model as tree
    from bench.well import robot_bodies
    base, children, _ = tree(robot_usd)
    hulls = robot_bodies(robot_usd)
    paths = {}

    def walk(b):
        paths[_name(b)] = b
        for c in children.get(b, []):
            walk(c[0])
    walk(base)
    joint = {_name(c[0]): (b, *c[1:]) for b, lst in children.items() for c in lst}
    return base, children, hulls, paths, joint


def low_region(robot_usd, cap_top=CAP_TOP_MAX_M, samples=4001):
    """The parts of the arm that can get `cap_top` low: link_1's lowest height (it never can), and the convex hull
    vertices, in link_2's frame, of every link_2 point that can."""
    from scipy.spatial import ConvexHull
    base, children, hulls, paths, joint = _model(robot_usd)
    stack = lambda n: np.vstack([v for v, _ in hulls[n]])
    _, f0, f1i, _, _, ax = joint['link_1']
    t1 = f0 @ f1i  # joint 1 at zero; its axis must be vertical for heights to ignore it
    if abs(abs((f0[:3, :3] @ np.eye(3)[ax])[2]) - 1) > 1e-6:
        raise ValueError('joint 1 is not vertical')
    link1_low = float(((t1[:3, :3] @ stack('link_1').T).T + t1[:3, 3])[:, 2].min())
    if link1_low <= cap_top:
        raise ValueError(f'link_1 reaches {link1_low:.4f} m')
    _, g0, g1i, _, (lo, hi), ax2 = joint['link_2']
    grid = np.linspace(lo, hi, samples)
    t2 = t1 @ g0 @ _rot(ax2, grid) @ g1i
    pivot = (t1 @ g0)[:3, 3]
    reach = max(np.linalg.norm((t2[0, :3, :3] @ v.T).T + t2[0, :3, 3] - pivot, axis=1).max() for v, _ in hulls['link_2'])
    slack = reach * (grid[1] - grid[0]) / 2
    level = cap_top + slack
    points = []
    for t in t2:
        n, c = t[2, :3], t[2, 3]
        for v, e in hulls['link_2']:
            z = v @ n + c
            if z.min() > level:
                continue
            points.append(v[z <= level])
            a, b = z[e[:, 0]], z[e[:, 1]]
            cross = (a - level) * (b - level) < 0
            if cross.any():
                s = ((level - a[cross]) / (b[cross] - a[cross]))[:, None]
                points.append(v[e[cross, 0]] + s * (v[e[cross, 1]] - v[e[cross, 0]]))
    union = np.vstack(points)
    upper = union[ConvexHull(union).vertices]
    elbow = joint['link_3'][1][:3, 3]  # joint 3's origin in link_2's frame
    return {'link1_lowest_m': link1_low, 'upper_arm_points': upper, 'slack_m': float(slack),
            'upper_arm_from_elbow_m': float(np.linalg.norm(upper - elbow, axis=1).max())}


def _downstream(children, hulls, start):
    """Every body past the revolute joint `start` = (child, f0, f1i, ...): (name, hull vertices, joint path), and
    the revolute joints in column order."""
    cols, items = [], []

    def down(b, prefix):
        if _name(b) in hulls:
            items.append((_name(b), np.vstack([v for v, _ in hulls[_name(b)]]), prefix))
        for c, f0, f1i, kind, lim, ax in children.get(b, []):
            if kind == 'rev':
                cols.append(lim); down(c, prefix + [(f0, 'rev', ax, len(cols) - 1, f1i)])
            elif kind == 'pri':
                for end in lim:  # a finger at both ends of its travel
                    down(c, prefix + [(f0, 'pri', ax, end, f1i)])
            else:
                down(c, prefix + [(f0, 'fix', ax, None, f1i)])
    child, f0, f1i, kind, lim, ax = start
    cols.append(lim)
    down(child, [(f0, 'rev', ax, 0, f1i)])
    return np.array(cols), items


def _bound(prefix, v, k):
    """Per-vertex bound on the distance from joint column k's origin (None if the body is not past it)."""
    at = [i for i, p in enumerate(prefix) if p[1] == 'rev' and p[3] == k]
    if not at:
        return None
    i = at[0]; o = np.linalg.inv(prefix[i][4])[:3, 3]; acc = 0.
    for f0, kind, ax, arg, f1i in prefix[i + 1:]:
        acc += np.linalg.norm(f0[:3, 3] - o) + (abs(arg) if kind == 'pri' else 0.)
        o = np.linalg.inv(f1i)[:3, 3]
    return acc + np.linalg.norm(v - o, axis=1)


_MODELS = {}


def _edge_samples(hulls, step):
    """Each body's hull vertices plus points along every hull edge at most `step` apart, in the body frame."""
    out = {}
    for name, parts in hulls.items():
        pts = []
        for v, e in parts:
            pts.append(v)
            for i, j in e:
                n = int(np.ceil(np.linalg.norm(v[j] - v[i]) / step))
                if n > 1:
                    t = np.linspace(0, 1, n + 1)[1:-1, None]
                    pts.append(v[i] + t * (v[j] - v[i]))
        out[name] = np.vstack(pts)
    return out


def arm_points(robot_usd, q, side, finger=0., step=None):
    """World collision-hull vertices of every body of one arm, {body: (n, 3)}, at joints q (6 revolute) with both
    fingers at `finger` (0 closed). With `step`, points along every hull edge too, at most `step` apart. Bases
    as in bench/kinematics.py."""
    from bench.kinematics import export_model
    key = str(robot_usd)
    if key not in _MODELS:
        _MODELS[key] = (_model(robot_usd), export_model(robot_usd)['bases'])
    (base, children, hulls, _, _), bases = _MODELS[key]
    if step is not None:
        if (key, step) not in _MODELS:
            _MODELS[key, step] = _edge_samples(hulls, step)
        samples = _MODELS[key, step]
    out, k = {}, [0]

    def go(b, t):
        if _name(b) in hulls:
            local = [samples[_name(b)]] if step is not None else [v for v, _ in hulls[_name(b)]]
            out[_name(b)] = np.vstack([(t[:3, :3] @ v.T).T + t[:3, 3] for v in local])
        for c, f0, f1i, kind, lim, ax in children.get(b, []):
            if kind == 'rev':
                j = _rot(ax, q[k[0]])[0]; k[0] += 1
            else:
                j = np.eye(4)
                if kind == 'pri':
                    j[ax, 3] = finger
            go(c, t @ f0 @ j @ f1i)
    t = np.eye(4); t[:3, 3] = bases[side]
    go(base, t)
    return out


def certify(robot_usd, span=CERTIFIED_SPAN_M, cap_top=CAP_TOP_MAX_M, budget=20_000_000, log=print):
    """Prove no two arm points both `cap_top` low are farther apart than `span`; ValueError where a pose attains it."""
    low = low_region(robot_usd, cap_top)
    base, children, hulls, paths, joint = _model(robot_usd)
    upper = low['upper_arm_points']
    start = next(c for c in children[paths['link_2']] if c[3] == 'rev')
    lims, items = _downstream(children, hulls, start)
    # D with D, through joint 4: the forearm's farthest point from it, plus the farthest anything past it gets.
    past4 = max(b.max() for b in (_bound(p, v, 1) for _, v, p in items) if b is not None)
    forearm = next(v for n, v, _ in items if n == 'link_3')
    j4 = next(c for c in children[paths['link_3']] if c[3] == 'rev')[1][:3, 3]
    forearm_j4 = float(np.linalg.norm(forearm - j4, axis=1).max())
    diameter = float(np.linalg.norm(upper[:, None] - upper[None], axis=2).max())
    bounds = {'forearm_and_wrist_m': forearm_j4 + past4, 'past_the_wrist_m': 2 * past4, 'forearm_m': 2 * forearm_j4,
              'upper_arm_m': diameter}
    # P with D. Drop what the triangle inequality through joint 3 already settles.
    elbow = start[1][:3, 3]
    p_far = np.linalg.norm(upper - elbow, axis=1)
    r_far = max(_bound(p, v, 0).max() for _, v, p in items)
    upper = upper[p_far + r_far >= span]
    kept = []
    for n, v, p in items:
        keep = _bound(p, v, 0) + p_far.max() >= span
        if keep.any():
            kept.append((n, v[keep], p))
    radius = np.array([max([b.max() for b in (_bound(p, v, k) for _, v, p in kept) if b is not None] or [0.])
                       for k in range(len(lims))])

    def value(q):
        best = np.zeros(len(q))
        for _, v, prefix in kept:
            t = np.tile(np.eye(4), (len(q), 1, 1))
            for f0, kind, ax, arg, f1i in prefix:
                if kind == 'rev':
                    t = t @ f0 @ _rot(ax, q[:, arg]) @ f1i
                elif kind == 'pri':
                    j = np.eye(4); j[ax, 3] = arg; t = t @ (f0 @ j @ f1i)
                else:
                    t = t @ (f0 @ f1i)
            w = np.einsum('nij,pj->npi', t[:, :3, :3], v) + t[:, None, :3, 3]
            best = np.maximum(best, np.linalg.norm(w[:, :, None] - upper[None, None], axis=3).max(axis=(1, 2)))
        return best
    lo, hi = lims.T
    attained = value(np.random.default_rng(0).uniform(lo, hi, (2000, len(lo)))).max()
    c, h = ((lo + hi) / 2)[None], ((hi - lo) / 2)[None]
    boxes = 0
    while len(c):
        v = np.concatenate([value(c[i:i + 4000]) for i in range(0, len(c), 4000)])
        boxes += len(c)
        attained = max(attained, v.max())
        if attained > span:
            raise ValueError(f'two low points reach {attained:.4f} m apart')
        keep = v + (h * radius).sum(1) > span
        c, h = c[keep], h[keep]
        if not len(c):
            break
        if len(c) > budget:
            raise RuntimeError('Box budget exceeded; no certificate')
        d = np.argmax(h * radius, axis=1); h = h.copy(); rows = np.arange(len(h)); h[rows, d] /= 2
        step = np.zeros_like(c); step[rows, d] = h[rows, d]
        c, h = np.concatenate([c - step, c + step]), np.concatenate([h, h])
        log(f'{len(c)} open boxes, attained {attained:.4f} m')
    for k, v in bounds.items():
        if v > span:
            raise RuntimeError(f'the {k} bound {v:.4f} m exceeds {span} m')
    return {'certified_m': span, 'attained_m': float(attained), 'boxes': boxes, 'cap_top_m': cap_top,
            'link1_lowest_m': low['link1_lowest_m'], 'upper_arm_from_elbow_m': low['upper_arm_from_elbow_m'],
            **bounds}


if __name__ == '__main__':
    from pathlib import Path
    usd = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
    print(certify(usd, float(sys.argv[1]) if len(sys.argv) > 1 else CERTIFIED_SPAN_M))
