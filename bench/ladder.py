# SPDX-License-Identifier: GPL-3.0-only
"""IF30 rod and tube geometry: no simulator imports.

A round rigid rod (diameter d, length L) goes into a round blind tube (bore D) whose mouth faces a fixed
wall a little way off (gap a). Both are round, so a tilt of the rod's axis from the tube's axis is the
same problem in every direction, and the bound below is the ladder-round-a-corner bound in the plane of
the tilt.

While the rod's axis crosses the mouth plane at tilt phi, l_in from the tube's end, look along the tube.
Everything of the rod on the tube's side of the mouth plane lies in the bore, so it spans at most D across:
the cut through the rod at the mouth reaches r / cos phi beyond the axis on one side, and the tip's edge
lies l_in sin phi + r cos phi beyond it on the other. Everything on the wall's side stops short of the wall:
    inside  r / cos phi + l_in sin phi + r cos phi <= D
    outside l_out cos phi + r sin phi <= a
Neither needs the rod's axis to meet the tube's, so they hold for a rod off centre too. Adding them,
L = l_in + l_out <= passable(phi) = a / cos phi + (D - d / cos phi) / sin phi, the ladder-round-a-corner
bound for a thick ladder. The rod enters steeply (it is longer than the gap) and ends fully in almost
level, so its tilt passes every angle in between while it crosses the mouth. A rod longer than the minimum
of `passable` therefore cannot go in, provided the wall covers everywhere the outer end can be at that
tilt: within L sin phi + r of the tube's axis.
"""
import math


def passable(phi, a, bore, rod):
    """Longest rod (diameter `rod`) that can cross the mouth of a `bore` tube at tilt phi, gap `a`."""
    return a / math.cos(phi) + (bore - rod / math.cos(phi)) / math.sin(phi)


def max_length(a, bore, rod, samples=20000):
    """(minimum of `passable` over tilts, the tilt where it occurs): dense sampling, then refinement."""
    best = min((passable(math.pi / 2 * k / samples, a, bore, rod), math.pi / 2 * k / samples)
               for k in range(1, samples))
    lo, hi = best[1] - math.pi / 2 / samples, best[1] + math.pi / 2 / samples
    for _ in range(100):  # golden section in the bracketing cell
        m1, m2 = lo + (hi - lo) * .382, lo + (hi - lo) * .618
        if passable(m1, a, bore, rod) < passable(m2, a, bore, rod):
            hi = m2
        else:
            lo = m1
    phi = (lo + hi) / 2
    return passable(phi, a, bore, rod), phi


def inside_limits(phi, length, a, bore, rod, clear=0.):
    """Range of insertion depth l_in (along the axis, from where it crosses the mouth plane) that keeps a
    rod tilted phi clear of the wall and the bore by `clear`: the two conditions of `passable`."""
    r, R = rod / 2, bore / 2
    lo = length - (a - clear - r * math.sin(phi)) / math.cos(phi)
    if phi < 1e-9:
        return lo, math.inf
    hi = (bore - 2 * clear - r * (math.cos(phi) + 1 / math.cos(phi))) / math.sin(phi)
    return lo, hi


def rod_pose(phi, l_in, bore, rod, clear=0.):
    """Axis height where it crosses the mouth plane, relative to the tube's axis, centred in the room the
    bore leaves: the rod's top at the mouth below the bore's top, its tip's lower edge above the bottom."""
    r, R = rod / 2, bore / 2
    low = -R + clear + max(l_in, 0.) * math.sin(phi) + r * math.cos(phi)
    high = R - clear - r / math.cos(phi)
    return (low + high) / 2


def insertion_attempt(length, a, bore, rod, start_deg=40, step_deg=2, clear=.001, press=.001):
    """Tilt, insertion depth and crossing height for each waypoint from a steep entry down to level, every
    pose clear of wall and bore by `clear`, as far as such poses exist. Returns (path, None) when it gets
    to level. Otherwise (path so far, jam): the jam swings on, as deep as the bore allows, in half-degree
    steps until the outer end would press `press` into the wall."""
    path = []
    for k in range(int(start_deg / step_deg), -1, -1):
        phi = math.radians(k * step_deg)
        lo, hi = inside_limits(phi, length, a, bore, rod, clear)
        if lo > hi:
            while phi > 0:
                lo, hi = inside_limits(phi, length, a, bore, rod)
                if (lo - hi) * math.cos(phi) >= press:
                    return path, (phi, hi, rod_pose(phi, hi, bore, rod))
                phi -= math.radians(.5)
            raise ValueError('the rod swings level without touching the wall')
        l_in = max(lo, 0.) if math.isinf(hi) else (lo + hi) / 2
        path.append((phi, l_in, rod_pose(phi, l_in, bore, rod, clear)))
    return path, None


def insertion_path(length, a, bore, rod, depth, **kw):
    """The full go path, ending `depth` in and level. Raises ValueError where no clear pose exists."""
    path, jam = insertion_attempt(length, a, bore, rod, **kw)
    if jam:
        raise ValueError(f'no clear pose at {math.degrees(jam[0]):.0f} degrees')
    return path + [(0., depth, 0.)]
