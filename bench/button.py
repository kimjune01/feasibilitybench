# SPDX-License-Identifier: GPL-3.0-only
"""Guarded button dimensions and a proposed corner-contact reference pose."""
import math
import numpy as np
from bench.kinematics import top_down

REST_Z = .901
CAP_HEIGHT = .006
GUARD_TOP = .905
GUARD_BOTTOM = .880
APERTURE_RADIUS = .009
STROKE = .0012
PRESS_DEPTH = .0006
CORNER_LINK6 = np.array([-.002428127733346004, .006103523580979998, .14494009917171488])


def corner_rotation():
    roll, pitch = math.radians(35), math.radians(20)
    c, s = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return top_down(-math.pi/2) @ np.array([[1,0,0],[0,c,-s],[0,s,c]]) @ np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])


def corner_tcp(contact_point):
    return (np.asarray(contact_point) - corner_rotation() @ (CORNER_LINK6 - [0,0,.14256])).tolist()
