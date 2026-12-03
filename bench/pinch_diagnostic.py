# SPDX-License-Identifier: GPL-3.0-only
"""Isolated IF42 experiments; these scene variants are never benchmark goldens."""
import numpy as np
from pxr import Sdf, UsdPhysics, UsdShade

from bench.scenes import api, bind_physics, physics_material

VARIANTS = ('baseline', 'high-friction', 'small-offset', 'oily')


def lowest_point_z(state, points):
    """World height of the lowest actual disc vertex, so tipping cannot count as lifting."""
    w, x, y, z = np.asarray(state['quat']) / np.linalg.norm(state['quat'])
    vertical = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x*x + y*y)])
    return float(state['pos'][2] + np.min(np.asarray(points) @ vertical))


def configure_variant(stage, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant in ('high-friction', 'oily'):
        mat = stage.GetPrimAtPath('/World/PhysicsMaterials/Disc')
        mu = 2. if variant == 'high-friction' else .1
        physics = UsdPhysics.MaterialAPI(mat)
        physics.GetStaticFrictionAttr().Set(mu)
        physics.GetDynamicFrictionAttr().Set(mu)
    pads = None
    if variant == 'high-friction':
        pads = physics_material(stage, '/World/PhysicsMaterials/DiagnosticPads', 2., 2., 'min')
    materials, offsets = {}, {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        finger = 'finger/collisions' in path
        relevant = finger or path.startswith(('/World/Props/disc/', '/World/Fixture/Pocket/', '/World/Table'))
        if not relevant:
            continue
        if finger and pads:
            bind_physics(prim, pads)
        if variant == 'small-offset':
            api(prim, 'PhysxCollisionAPI')
            prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.00005)
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')[0]
        if mat:
            pm = UsdPhysics.MaterialAPI(mat)
            materials[path] = dict(material=str(mat.GetPath()), static=pm.GetStaticFrictionAttr().Get(),
                                   dynamic=pm.GetDynamicFrictionAttr().Get(),
                                   combine=mat.GetPrim().GetAttribute('physxMaterial:frictionCombineMode').Get())
        offsets[path] = prim.GetAttribute('physxCollision:contactOffset').Get()
    stage.GetRootLayer().Save()
    return dict(variant=variant, benchmark_eligible=False, materials=materials, contact_offsets=offsets)


def contact_summary(forces, paths, threshold=.001):
    """History x filtered body x xyz normal forces; require simultaneous finger contacts."""
    forces = np.asarray(forces)
    if forces.ndim != 3 or forces.shape[1:] != (len(paths), 3):
        raise ValueError('Expected history x filtered body x xyz')
    norms = np.linalg.norm(forces, axis=-1)
    left = paths.index('/World/RightArm/arm/left_finger')
    right = paths.index('/World/RightArm/arm/right_finger')
    return dict(bilateral=bool(np.any((norms[:, left] > threshold) & (norms[:, right] > threshold))),
                peak_n=dict(zip(paths, norms.max(axis=0).tolist())),
                latest_normal_force_w=dict(zip(paths, forces[0].tolist())))
