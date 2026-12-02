# SPDX-License-Identifier: GPL-3.0-only
"""IF28 certificate: how deep any robot link can reach into a round well. No simulator imports.

A well of radius R is bored straight down into the top of a block whose top face reaches at least W from
the well's axis. Below the top face, everything within W of the axis is block, except the well. A point
of the robot at depth d inside the well belongs to a rigid body: a union of convex collision hulls. Every
point of that body within rho = W - R of it lies within W of the axis, so if it is below the top face it
is inside the well. That gives a necessary condition, checked on the hulls' vertices and edges: the parts
of the body near its deepest point that are below the top face fit in a disc of radius R.

Over all directions, `certify` proves the test never reaches a given depth, by branch and bound on the
sphere of directions: turning a body by at most delta moves each point within rho of its lowest vertex by
at most eps = delta * rho, so if no vertex that could be lowest in a cell can sit depth - eps deep in a
well of radius R + eps at the cell's centre, nothing in the cell reaches depth. The well is round, so
turning about the vertical changes nothing, and the enclosing-circle test optimises horizontal position
exactly. Cells that cannot be closed split; a centre where the test itself reaches the depth refutes it.
The result bounds every orientation, not a sample. `penetration` bisects the same test for one direction.

`python -m bench.well [body ...]` re-proves CERTIFIED_DEPTH_M, one process per robot body (about a minute).
"""
import math
import random
from collections import deque
import sys
import numpy as np

WELL_RADIUS_M, TOP_REACH_M = .012, .045  # the scene's well (24 mm bore) and its block's half width
# python -m bench.well (2026-11-09, 57 s on 11 processes): every body proved under it. Deepest the test
# reaches: camera mount 12.65 mm, fingers 11.9, link_6 10.4, every other link under 9.
CERTIFIED_DEPTH_M = .0142


def robot_bodies(robot_usd):
    """{body name: [(hull vertices (n, 3), hull edges (m, 2))]}: every collision mesh's convex hull in
    its rigid body's frame. PhysX collides convex hulls of these meshes."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    stage = Usd.Stage.Open(str(robot_usd))
    bodies = {}
    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        to_world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
        from_body = np.linalg.inv(np.array(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0)).T)
        v = np.array(prim.GetAttribute('points').Get(), dtype=float)
        v = (from_body @ to_world @ np.c_[v, np.ones(len(v))].T).T[:, :3]
        hull = ConvexHull(v)
        index = {k: i for i, k in enumerate(hull.vertices)}
        edges = {tuple(sorted((index[s[i]], index[s[(i + 1) % 3]]))) for s in hull.simplices for i in range(3)}
        bodies.setdefault(body.GetName(), []).append((v[hull.vertices], np.array(sorted(edges))))
    return bodies


def enclosing_radius(points):
    """Radius of the minimum enclosing circle of 2-D points (Welzl's algorithm, iterative)."""
    p = [tuple(x) for x in np.unique(np.round(np.asarray(points, float), 12), axis=0)]
    if len(p) < 2:
        return 0.
    random.Random(0).shuffle(p)

    def two(a, b):
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        return c, math.dist(a, c)

    def three(a, b, c):
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-18:
            return max((two(x, y) for x, y in ((a, b), (a, c), (b, c))), key=lambda t: t[1])
        sa, sb, sc = a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2
        o = ((sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d,
             (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d)
        return o, math.dist(a, o)

    inside = lambda circle, q: math.dist(circle[0], q) <= circle[1] * (1 + 1e-12) + 1e-15
    circle = (p[0], 0.)
    for i, a in enumerate(p):
        if inside(circle, a):
            continue
        circle = (a, 0.)
        for j, b in enumerate(p[:i]):
            if inside(circle, b):
                continue
            circle = two(a, b)
            for c in p[:j]:
                if not inside(circle, c):
                    circle = three(a, b, c)
    return circle[1]


def fits_disc(points, radius):
    """Whether 2-D points fit in a disc of `radius`. Only the convex hull matters; the diameter D decides
    most cases at once: no fit if D > 2 radius, a fit if D <= sqrt(3) radius (Jung's theorem)."""
    from scipy.spatial import ConvexHull, QhullError
    pts = np.asarray(points, float)
    if len(pts) > 4:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:
            pass  # degenerate (collinear): keep them all
    if len(pts) < 2:
        return True
    diameter = math.sqrt(float(((pts[:, None] - pts[None]) ** 2).sum(-1).max()))
    if diameter > 2 * radius:
        return False
    if diameter <= math.sqrt(3) * radius:
        return True
    return enclosing_radius(pts) <= radius


def _frame(u):
    u = np.asarray(u, float) / np.linalg.norm(u)
    a = np.cross(u, [1., 0., 0.] if abs(u[0]) < .9 else [0., 1., 0.])
    a /= np.linalg.norm(a)
    return u, a, np.cross(u, a)


class Skeleton:
    """One rigid body's hulls flattened once: every edge as a start point and a vector, and the vertices of
    the convex hull of the whole body (its lowest point in any direction is one of them)."""
    def __init__(self, pieces):
        from scipy.spatial import ConvexHull
        self.start = np.vstack([v[e[:, 0]] for v, e in pieces])
        self.vector = np.vstack([v[e[:, 1]] - v[e[:, 0]] for v, e in pieces])
        verts = np.vstack([v for v, _ in pieces])
        self.extreme = verts[ConvexHull(verts).vertices]
        self.diameter = float(np.linalg.norm(np.ptp(verts, axis=0)))


def _skeleton(body):
    return body if isinstance(body, Skeleton) else Skeleton(body)


def _clipped_edges(skel, anchor, rho):
    """Every hull edge's part within rho of `anchor`, as segment end points (q0, q1). The edges are the
    hulls' whole skeletons, so the end points include every hull vertex within rho."""
    p, d = skel.start, skel.vector
    w = p - anchor
    A, B, C = (d * d).sum(1), 2 * (w * d).sum(1), (w * w).sum(1) - rho * rho
    disc = B * B - 4 * A * C
    ok = disc >= 0
    root = np.sqrt(np.where(ok, disc, 0.))
    t0 = np.clip((-B - root) / (2 * A), 0., 1.); t1 = np.clip((-B + root) / (2 * A), 0., 1.)
    ok &= t1 > t0
    return p[ok] + t0[ok, None] * d[ok], p[ok] + t1[ok, None] * d[ok]


def _fits_below(skel, u, anchor, radius, rho, depth):
    """Whether `anchor` can sit `depth` below the top face, u pointing down: the parts of the body within
    rho of it that are below the face fit a disc of `radius`. Deeper only adds to those parts, so the
    answer is monotone in depth."""
    u, a, b = _frame(u)
    q0, q1 = _clipped_edges(skel, anchor, rho)
    h0, h1 = q0 @ u, q1 @ u
    level = float(anchor @ u) - depth
    cut = (h0 - level) * (h1 - level) < 0
    t = (level - h0[cut]) / (h1[cut] - h0[cut])
    pts = np.vstack([q0[h0 >= level], q1[h1 >= level], q0[cut] + t[:, None] * (q1[cut] - q0[cut])])
    return fits_disc(np.c_[pts @ a, pts @ b], radius)


def _lowest(skel, u):
    return skel.extreme[int(np.argmax(skel.extreme @ u))]


def penetration(body, u, radius, rho, iterations=24):
    """Deepest the body's lowest vertex along u (pointing down) can sit below a well's top face, by
    bisection on `_fits_below`; inf if everything within rho fits the well (no bound from this test)."""
    skel = _skeleton(body)
    anchor = _lowest(skel, np.asarray(u, float) / np.linalg.norm(u))
    if _fits_below(skel, u, anchor, radius, rho, rho):
        return math.inf
    lo, hi = 0., rho
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _fits_below(skel, u, anchor, radius, rho, mid) else (lo, mid)
    return hi


def _cells(level):
    """Cube-sphere cells: (axis, sign, face coordinates of the centre, half width) per cell of a face grid."""
    n = 2 ** level
    return [(axis, sign, (-1 + 2 * (i + .5) / n, -1 + 2 * (j + .5) / n), 1 / n)
            for axis in range(3) for sign in (-1., 1.) for i in range(n) for j in range(n)]


def _direction(axis, sign, st):
    d = np.empty(3); d[axis] = sign; d[(axis + 1) % 3], d[(axis + 2) % 3] = st
    return d / np.linalg.norm(d)


def _radius(axis, sign, st, half):
    """Largest angle from the cell's centre direction to any direction in the cell (corners bound it:
    the cell is the gnomonic image of a square, so its farthest points are corners)."""
    c = _direction(axis, sign, st)
    return max(math.acos(min(1., float(c @ _direction(axis, sign, (st[0] + dx * half, st[1] + dy * half)))))
               for dx in (-1, 1) for dy in (-1, 1))


def deepest_sampled(body, radius=WELL_RADIUS_M, rho=TOP_REACH_M - WELL_RADIUS_M, samples=400):
    """(deepest found, its direction) over random directions: an attained value of the test, for the
    report and for failing fast. Not part of the proof."""
    skel = _skeleton(body)
    dirs = np.random.default_rng(0).normal(size=(samples, 3))
    depths = [penetration(skel, u, radius, rho) for u in dirs]
    k = int(np.argmax(depths))
    return float(depths[k]), dirs[k] / np.linalg.norm(dirs[k])


def certify(body, depth=CERTIFIED_DEPTH_M, radius=WELL_RADIUS_M, rho=TOP_REACH_M - WELL_RADIUS_M, start=4, min_half=1e-5):
    """Prove no orientation of one rigid body lets it reach `depth` into the well; returns the number of
    cells examined. Raises ValueError at a direction where the test itself reaches that deep, and
    RuntimeError if cells shrink below `min_half` undecided (the test peaks within microns of `depth`).

    A cell of directions within delta of its centre c is closed when, at c, no anchor can sit depth - eps
    deep in a well of radius + eps (eps = delta * rho). The anchors are the body's extreme vertices within
    delta * diameter of the lowest at c: the lowest anywhere in the cell is one of them. Turning the body
    by at most delta about that vertex moves everything within rho of it by at most eps, so closing the
    cell bounds every direction in it below `depth`. Open cells split in four.
    """
    skel = _skeleton(body)
    queue, examined, undecided = deque(_cells(start)), 0, 0
    while queue:  # breadth first: a cell inside a deep region refutes before the boundary is chased down
        axis, sign, st, half = queue.popleft()
        examined += 1
        c = _direction(axis, sign, st)
        delta = _radius(axis, sign, st, half)
        eps = delta * rho
        h = skel.extreme @ c
        anchors = skel.extreme[h >= h.max() - delta * skel.diameter - 1e-12]
        if eps < depth and not any(_fits_below(skel, c, x, radius + eps, rho, depth - eps) for x in anchors):
            continue
        if _fits_below(skel, c, _lowest(skel, c), radius, rho, depth):
            raise ValueError(f'the test reaches {depth * 1000:.2f} mm at direction {np.round(c, 4)}')
        if half < min_half:
            undecided += 1  # the test comes within microns of `depth` here: neither proved nor refuted
            continue
        queue.extend((axis, sign, (st[0] + dx * half, st[1] + dy * half), half / 2) for dx in (-.5, .5) for dy in (-.5, .5))
    if undecided:
        raise RuntimeError(f'{undecided} cells neither closed nor refuted: no proof at {depth * 1000:.2f} mm')
    return examined


def _certify_body(name):
    from pathlib import Path
    skel = Skeleton(robot_bodies(Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd')[name])
    found, where = deepest_sampled(skel)
    cells = certify(skel)
    print(f'{name}: no orientation reaches {CERTIFIED_DEPTH_M * 1000:.1f} mm ({cells} cells); deepest sampled '
          f'{found * 1000:.2f} mm at {np.round(where, 3)}', flush=True)
    return found


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    names = sys.argv[1:] or sorted(robot_bodies(Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'))
    with ProcessPoolExecutor() as pool:
        found = dict(zip(names, pool.map(_certify_body, names)))
    print(f'certified: no link of {len(found)} reaches {CERTIFIED_DEPTH_M * 1000:.1f} mm into the well', flush=True)
