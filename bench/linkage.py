# SPDX-License-Identifier: GPL-3.0-only
"""Planar geometry of the IF06 hinged linkage: no simulator imports.

The linkage's hinges all turn about vertical axes, so every bar stays in one horizontal plane and its
centreline is a polyline of fixed total length from the anchor pin to the tip. Wherever the tip goes, that
polyline is a path from the anchor that keeps half a bar width off every obstacle, so the tip can never
be farther from the anchor, measured around the obstacles, than the bars' total length. `route_bound`
gives a lower bound on that distance; a no-go dock lies beyond the total length by that bound.
"""
import heapq
import math


def chain(anchor, heading, joints, lengths):
    """Hinge points from the anchor to the tip. joints[0] is the first bar's heading offset from `heading`
    (the anchor pin's angle); each later joint turns the next bar relative to the one before."""
    points, h = [tuple(anchor)], heading
    for angle, length in zip(joints, lengths):
        h += angle
        x, y = points[-1]
        points.append((x + length * math.cos(h), y + length * math.sin(h)))
    return points


def _segment_point(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = 0. if ax == ay == 0 else max(0., min(1., ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay)))
    return math.dist(p, (a[0] + t * ax, a[1] + t * ay))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(a, b, c, d):
    if _segment_point(c, a, b) < 1e-12 or _segment_point(d, a, b) < 1e-12:
        return True
    return (_cross(a, b, c) > 0) != (_cross(a, b, d) > 0) and (_cross(c, d, a) > 0) != (_cross(c, d, b) > 0)


def segment_distance(a, b, c, d):
    if _segments_cross(a, b, c, d):
        return 0.
    return min(_segment_point(a, c, d), _segment_point(b, c, d), _segment_point(c, a, b), _segment_point(d, a, b))


def box_distance(a, b, box):
    """Distance from segment ab to an axis-aligned box (x0, x1, y0, y1); 0 if they overlap."""
    x0, x1, y0, y1 = box
    if any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in (a, b)):
        return 0.
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return min(segment_distance(a, b, corners[i], corners[(i + 1) % 4]) for i in range(4))


def clearance(points, boxes, discs):
    """Smallest gap between any bar centreline and any obstacle (boxes, and discs as (centre, radius))."""
    gaps = []
    for a, b in zip(points, points[1:]):
        gaps += [box_distance(a, b, box) for box in boxes]
        gaps += [_segment_point(c, a, b) - r for c, r in discs]
    return min(gaps)


def _polygon(box_or_disc, sides=48):
    if len(box_or_disc) == 4:
        x0, x1, y0, y1 = box_or_disc
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    (cx, cy), r = box_or_disc
    # Inscribed: every vertex on the circle, so the polygon lies inside the disc.
    return [(cx + r * math.cos(2 * math.pi * k / sides), cy + r * math.sin(2 * math.pi * k / sides)) for k in range(sides)]


def _inside(p, poly):
    return all(_cross(poly[i], poly[(i + 1) % len(poly)], p) > 1e-12 for i in range(len(poly)))


def _blocked(a, b, poly):
    """True if segment ab passes through the convex polygon's interior (touching its boundary is free)."""
    n = len(poly)
    if _inside(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), poly):
        return True
    # Clip the segment against each edge's half-plane; a remaining piece of positive length is inside.
    t0, t1 = 0., 1.
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        num = _cross(p, q, a)
        den = _cross(p, q, b) - num
        if abs(den) < 1e-15:
            if num <= 1e-12:
                return False
            continue
        t = -num / den
        if den > 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t1 - t0 <= 1e-9:
            return False
    return t1 - t0 > 1e-9


def route_bound(start, goal, obstacles, sides=48):
    """Length of the shortest path from start to goal that avoids the interiors of convex obstacles
    (boxes (x0, x1, y0, y1) or discs ((x, y), r)): a visibility graph over their vertices. Discs are
    inscribed polygons, which lie inside them, so the result is a lower bound on the true distance."""
    polys = [_polygon(o, sides) for o in obstacles]
    nodes = [tuple(start), tuple(goal)] + [v for poly in polys for v in poly
                                           if not any(_inside(v, other) for other in polys if other is not poly)]
    free = lambda a, b: not any(_blocked(a, b, poly) for poly in polys)
    best, queue = {0: 0.}, [(0., 0)]
    while queue:
        d, i = heapq.heappop(queue)
        if i == 1:
            return d
        if d > best.get(i, math.inf):
            continue
        for j in range(len(nodes)):
            if j != i and free(nodes[i], nodes[j]):
                e = d + math.dist(nodes[i], nodes[j])
                if e < best.get(j, math.inf):
                    best[j] = e
                    heapq.heappush(queue, (e, j))
    return math.inf


def joints_of(points, heading=0.):
    """Inverse of chain(): the first bar's offset from `heading`, then each hinge's turn, in (-pi, pi]."""
    out, h = [], heading
    for a, b in zip(points, points[1:]):
        nh = math.atan2(b[1] - a[1], b[0] - a[0])
        out.append((nh - h + math.pi) % (2 * math.pi) - math.pi)
        h = nh
    return out


def seat_pose(anchor, tip, approach, lengths, boxes, discs, samples=2401):
    """A pose that puts the tip on `tip` with the last bar arriving along heading `approach`, choosing the
    one with the most clearance: the last bar is fixed, the first sweeps, and the middle two close the
    gap. Assumes four bars. Returns (points, clearance of the centreline)."""
    l1, l2, l3, l4 = lengths
    h3 = (tip[0] - l4 * math.cos(approach), tip[1] - l4 * math.sin(approach))
    best = None
    for k in range(samples):
        a = -math.pi + 2 * math.pi * k / samples
        h1 = (anchor[0] + l1 * math.cos(a), anchor[1] + l1 * math.sin(a))
        d = math.dist(h1, h3)
        if d > l2 + l3 or d < abs(l2 - l3) or d == 0:
            continue
        along = (l2 * l2 - l3 * l3 + d * d) / (2 * d)
        across = math.sqrt(max(0., l2 * l2 - along * along))
        ux, uy = (h3[0] - h1[0]) / d, (h3[1] - h1[1]) / d
        for sign in (1, -1):
            h2 = (h1[0] + along * ux - sign * across * uy, h1[1] + along * uy + sign * across * ux)
            pts = [tuple(anchor), h1, h2, h3, tuple(tip)]
            c = clearance(pts, boxes, discs)
            if best is None or c > best[1]:
                best = (pts, c)
    return best
