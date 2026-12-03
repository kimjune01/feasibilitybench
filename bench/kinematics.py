# SPDX-License-Identifier: GPL-3.0-only
"""Robot-only FK/IK used by scripted references, the Cartesian adapter and the FK check.

Exports the USD joint frames; solutions are pose targets, not collision-free paths.
The Cartesian adapter exposes robot-only reachability checks; task geometry is not passed to it.
"""
import math
import numpy as np


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def transform(pos, quat):
    t = np.eye(4); t[:3, :3] = quaternion_matrix(quat); t[:3, 3] = pos
    return t


def export_model(robot_usd):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    stage = Usd.Stage.Open(str(robot_usd))
    root = str(stage.GetDefaultPrim().GetPath())
    joints = []
    for i in range(1, 7):
        joint = stage.GetPrimAtPath(f'{root}/joints/joint{i}')
        frames = []
        for k in (0, 1):
            p = joint.GetAttribute(f'physics:localPos{k}').Get()
            q = joint.GetAttribute(f'physics:localRot{k}').Get()
            frames.append(transform(list(p), [q.GetReal(), *q.GetImaginary()]).tolist())
        joints.append({'frames': frames, 'axis': joint.GetAttribute('physics:axis').Get(),
                       'limits': [math.radians(joint.GetAttribute('physics:'+v+'Limit').Get())
                                  for v in ('lower', 'upper')]})
    # Triangle-inequality bound on every body origin, with the entire visible
    # body's radius added. Bounding visual geometry also covers collision meshes.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    origins = {f'{root}/arm/arm': 0.}
    pending = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)
               and p.GetRelationship('physics:body0').GetTargets()]
    while pending:
        progress = False
        for joint in pending[:]:
            parent = str(joint.GetRelationship('physics:body0').GetTargets()[0])
            child = str(joint.GetRelationship('physics:body1').GetTargets()[0])
            if parent not in origins: continue
            extra = sum(np.linalg.norm(list(joint.GetAttribute(f'physics:localPos{k}').Get())) for k in (0, 1))
            if joint.IsA(UsdPhysics.PrismaticJoint):
                extra += max(abs(joint.GetAttribute('physics:'+v+'Limit').Get()) for v in ('lower', 'upper'))
            origins[child] = origins[parent] + float(extra)
            pending.remove(joint); progress = True
        if not progress: raise ValueError('Robot joint graph is disconnected')
    bounds = {}
    for path, radius in origins.items():
        prim = stage.GetPrimAtPath(path)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            bounds[path.rsplit('/', 1)[-1]] = radius
            continue
        inverse = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).GetInverse()
        low, high = box.GetMin(), box.GetMax()
        corners = [Gf.Vec3d(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
        bounds[path.rsplit('/', 1)[-1]] = radius + max(inverse.Transform(c).GetLength() for c in corners)
    return {'joints': joints, 'bases': {'left': [.2525, .305, .76], 'right': [.2525, -.305, .76]},
            'tcp_offset': [0., 0., .14256], 'link_bounds_m': bounds,
            'reach_upper_bound_m': max(bounds.values()),
            'units': 'meters and radians; world Z up; TCP is midpoint of finger tips',
            'scope': 'Robot geometry only. IK does not check collisions or task feasibility.'}


def forward(model, q, side='right', base=None, tcp=True):
    t = np.eye(4); t[:3, 3] = model['bases'][side] if base is None else base
    for value, joint in zip(q, model['joints']):
        if joint['axis'] != 'X': raise ValueError('Expected YAM X-axis joint frame')
        c, s = math.cos(value), math.sin(value)
        r = np.eye(4); r[1:3, 1:3] = [[c, -s], [s, c]]
        t = t @ np.array(joint['frames'][0]) @ r @ np.linalg.inv(joint['frames'][1])
    if tcp: t[:3, 3] += t[:3, :3] @ model['tcp_offset']
    return t


def rotvec(r):
    # Robust around pi, where the skew formula becomes singular.
    angle = math.acos(float(np.clip((np.trace(r)-1)/2, -1, 1)))
    skew = np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]])
    if angle < 1e-7: return skew / 2
    if math.pi-angle < 1e-4:
        values, vectors = np.linalg.eigh((r+r.T)/2)
        return vectors[:, np.argmax(values)] * angle
    return skew * angle / (2*math.sin(angle))


def solve_ik(model, position, rotation, current, side='right', attempts=4):
    position, rotation = np.asarray(position), np.asarray(rotation)
    limits = np.array([j['limits'] for j in model['joints']])
    lo, hi = limits[:, 0]+1e-5, limits[:, 1]-1e-5
    seeds = [np.asarray(current, dtype=float)]
    rng = np.random.default_rng(7)
    seeds += [np.clip(seeds[0]+rng.normal(0, .6, 6), lo, hi) for _ in range(attempts-1)]
    best = None
    for seed in seeds:
        q = np.clip(seed, lo, hi)
        for _ in range(130):
            t = forward(model, q, side)
            ep = position-t[:3, 3]; er = rotvec(rotation @ t[:3, :3].T)
            cost = np.linalg.norm(ep) + .15*np.linalg.norm(er)
            if best is None or cost < best[0]: best = (cost, q.copy(), float(np.linalg.norm(ep)), float(np.linalg.norm(er)))
            if np.linalg.norm(ep)<.0005 and np.linalg.norm(er)<.004: break
            jac = np.zeros((6, 6)); eps = 1e-5
            for j in range(6):
                dq = q.copy(); dq[j] += eps; pert = forward(model, dq, side)
                jac[:3, j] = (pert[:3, 3]-t[:3, 3])/eps
                jac[3:, j] = .15*rotvec(pert[:3, :3] @ t[:3, :3].T)/eps
            error = np.r_[ep, .15*er]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + .002**2*np.eye(6), error)
            q = np.clip(q + np.clip(delta, -.15, .15), lo, hi)
        if best[2] < .0005 and best[3] < .004: break
    return {'joints': best[1].tolist(), 'position_error_m': best[2], 'rotation_error_rad': best[3],
            'converged': best[2]<.002 and best[3]<.02}


def top_down(yaw=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.]])
