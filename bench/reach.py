# SPDX-License-Identifier: GPL-3.0-only
"""Certified all-link reach of one YAM arm, for the IF38 no-go certificate.

The bound covers every point of every link's bounding box (visual and collision geometry,
cameras included) over the full joint box. It is measured from the joint-1 origin, which
lies on joint 1's axis, so joint 1 cannot change any distance. Finger travel enters at its
endpoints only, which is exact because distance is convex in a prismatic coordinate.
The remaining five revolute joints are searched by branch and bound: the value at a box
centre plus sum_i R_i * halfwidth_i, where R_i bounds the distance from joint i's origin to
any downstream point, upper-bounds the whole box. Boxes whose bound is within the certified
reach are closed and the rest split, so the result is a proof, not a sample.

`python -m bench.reach [metres]` re-proves CERTIFIED_REACH_M, or another bound.
"""
import math
import sys
import numpy as np

SHOULDER_OFFSET_M = .0631   # joint-1 origin above the arm base origin (vertical axis)
ATTAINED_REACH_M = .8318    # farthest robot point found by a 5-joint search from the joint-1 origin
# python -m bench.reach (2026-11-09, 3.5 min, 37.5 M boxes): proved; the farthest point found reaches
# 0.8321 (joint-2 offset 0.0455 + 0.7866 past joint 2).
CERTIFIED_REACH_M = .843


def _model(robot_usd):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    s = Usd.Stage.Open(str(robot_usd))
    root = str(s.GetDefaultPrim().GetPath())
    cache = UsdGeom.BBoxCache(0, ['default', 'proxy', 'guide', 'render'])

    def frame(p, q):
        w, x, y, z = q
        t = np.eye(4)
        t[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
        t[:3, 3] = p
        return t
    children = {}
    for p in s.Traverse():
        if not (p.IsA(UsdPhysics.Joint) and p.GetRelationship('physics:body0').GetTargets()):
            continue
        parent = str(p.GetRelationship('physics:body0').GetTargets()[0])
        child = str(p.GetRelationship('physics:body1').GetTargets()[0])
        f = []
        for k in (0, 1):
            q = p.GetAttribute(f'physics:localRot{k}').Get()
            f.append(frame(list(p.GetAttribute(f'physics:localPos{k}').Get()), [q.GetReal(), *q.GetImaginary()]))
        kind, lim, ax = 'fixed', None, None
        if p.IsA(UsdPhysics.RevoluteJoint):
            kind, lim = 'rev', [math.radians(p.GetAttribute('physics:' + v + 'Limit').Get()) for v in ('lower', 'upper')]
        elif p.IsA(UsdPhysics.PrismaticJoint):
            kind, lim = 'pri', [p.GetAttribute('physics:' + v + 'Limit').Get() for v in ('lower', 'upper')]
        if kind != 'fixed':
            ax = 'XYZ'.index(p.GetAttribute('physics:axis').Get())
        children.setdefault(parent, []).append((child, f[0], np.linalg.inv(f[1]), kind, lim, ax))

    def corners(body):
        prim = s.GetPrimAtPath(body)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            return np.zeros((0, 3))
        inv = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).GetInverse()
        lo, hi = box.GetMin(), box.GetMax()
        return np.array([list(inv.Transform(Gf.Vec3d(x, y, z))) for x in (lo[0], hi[0])
                         for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return f'{root}/arm/arm', children, corners


def certify(robot_usd, reach=CERTIFIED_REACH_M, budget=14_000_000, log=print):
    """Prove no robot point gets farther than `reach` from the joint-1 origin O; raises ValueError where one
    does. Shoulder links directly; past joint 2, |p - O| <= |O J2| + |p - J2|, so it proves
    max_{q3..q6} |p - J2| <= reach - |O J2| over everything past joint 2.

    Joints 1 and 2 rotate the whole downstream chain rigidly about axes through J2's ancestors and J2, so
    |p - J2| depends on q3..q6 only. Those four are searched by branch and bound with Lipschitz radii R_i
    (distance from joint i's origin to anything downstream): a box is closed when its centre's value plus
    sum_i R_i * halfwidth_i is within the target. The fingers are separate branches, so the worst case over
    both splits per finger, and each finger's travel needs only its two ends (distance is convex in it).
    """
    base, children, corners = _model(robot_usd)
    points, order, lims, kinds = {}, [], [], {}

    def walk(b):
        points[b] = corners(b)
        for ch, f0, f1i, kind, lim, ax in children.get(b, []):
            if kind != 'fixed':
                order.append(ch); lims.append(lim); kinds[ch] = kind
            walk(ch)
    walk(base)
    lims = np.array(lims)
    revolute = [b for b in order if kinds[b] == 'rev']
    link1, link2 = revolute[0], revolute[1]
    j1 = next(c for c in children[base] if c[0] == link1)
    origin = j1[1][:3, 3]
    j2 = next(c for c in children[link1] if c[0] == link2)
    # Joint-2 origin at q = 0, in the base frame.
    t_link1 = j1[1] @ j1[2]
    pivot = (t_link1 @ j2[1])[:3, 3]
    searched = revolute[2:]
    column = {b: k for k, b in enumerate(searched)}

    def rot(ax, q):
        c, s_ = np.cos(q), np.sin(q)
        r = np.tile(np.eye(4), (len(q), 1, 1)); i, j = [(1, 2), (2, 0), (0, 1)][ax]
        r[:, i, i] = c; r[:, i, j] = -s_; r[:, j, i] = s_; r[:, j, j] = c
        return r

    def value(q):
        """max |p - J2| over everything past joint 2, fingers anywhere in their travel, per row of q."""
        best = np.zeros(len(q))

        def go(b, t):
            nonlocal best
            if len(points[b]):
                w = np.einsum('nij,pj->npi', t[:, :3, :3], points[b]) + t[:, None, :3, 3] - pivot
                best = np.maximum(best, np.linalg.norm(w, axis=2).max(1))
            for ch, f0, f1i, kind, lim, ax in children.get(b, []):
                if kind == 'rev':
                    go(ch, t @ f0 @ rot(ax, q[:, column[ch]]) @ f1i)
                    continue
                for end in (lim if kind == 'pri' else (0.,)):
                    j = np.eye(4)
                    if kind == 'pri':
                        j[ax, 3] = end
                    go(ch, t @ (f0 @ j @ f1i))
        go(link2, np.tile(t_link1 @ j2[1] @ j2[2], (len(q), 1, 1)))
        return best

    def lever(b, o):
        r = np.max(np.linalg.norm(points[b] - o, axis=1)) if len(points[b]) else 0.
        for ch, f0, f1i, kind, lim, ax in children.get(b, []):
            extra = max(abs(v) for v in lim) if kind == 'pri' else 0.
            r = max(r, np.linalg.norm(f0[:3, 3] - o) + extra + lever(ch, np.linalg.inv(f1i)[:3, 3]))
        return r
    f1i_of = {ch: f1i for lst in children.values() for ch, _, f1i, _, _, _ in lst}
    radius = np.array([lever(b, np.linalg.inv(f1i_of[b])[:3, 3]) for b in searched])

    shoulder = max(np.max(np.linalg.norm(points[b] - origin, axis=1)) for b in (base, link1) if len(points[b]))
    offset = float(np.linalg.norm(pivot - origin))
    if shoulder > reach:
        raise ValueError(f'the shoulder links reach {shoulder:.4f} m')
    target = reach - offset
    lo, hi = lims[[order.index(b) for b in searched]].T
    attained = value(np.random.default_rng(0).uniform(lo, hi, (20000, len(lo)))).max()
    c, h = ((lo + hi) / 2)[None], ((hi - lo) / 2)[None]
    boxes = 0
    while len(c):
        v = np.concatenate([value(c[i:i + 20000]) for i in range(0, len(c), 20000)])
        boxes += len(c)
        attained = max(attained, v.max())
        if attained > target:
            raise ValueError(f'a point reaches {offset + attained:.4f} m')
        keep = v + (h * radius).sum(1) > target
        c, h = c[keep], h[keep]
        if not len(c):
            break
        if len(c) > budget:
            raise RuntimeError('Box budget exceeded; no certificate')
        d = np.argmax(h * radius, axis=1); h = h.copy(); rows = np.arange(len(h)); h[rows, d] /= 2
        step = np.zeros_like(c); step[rows, d] = h[rows, d]
        c, h = np.concatenate([c - step, c + step]), np.concatenate([h, h])
        log(f'{len(c)} open boxes, attained {offset + attained:.4f} m')
    return {'certified_m': reach, 'attained_m': float(offset + attained), 'joint2_offset_m': offset,
            'shoulder_links_m': float(shoulder), 'boxes': boxes, 'shoulder_offset_m': float(origin[2])}


if __name__ == '__main__':
    from pathlib import Path
    usd = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
    print(certify(usd, float(sys.argv[1]) if len(sys.argv) > 1 else CERTIFIED_REACH_M))
