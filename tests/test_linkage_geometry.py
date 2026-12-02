# SPDX-License-Identifier: GPL-3.0-only
"""Planar geometry behind the IF06 linkage certificate (bench/linkage.py), on cases with known answers."""
import math
import unittest

from bench.linkage import chain, clearance, route_bound, segment_distance


class Chain(unittest.TestCase):
    def test_straight_and_folded(self):
        pts = chain((0, 0), 0., [0, 0], [1, 1])
        self.assertAlmostEqual(pts[-1][0], 2); self.assertAlmostEqual(pts[-1][1], 0)
        pts = chain((0, 0), 0., [0, math.pi / 2], [1, 1])
        self.assertAlmostEqual(pts[-1][0], 1); self.assertAlmostEqual(pts[-1][1], 1)


class Distances(unittest.TestCase):
    def test_segment_distance(self):
        self.assertAlmostEqual(segment_distance((0, 0), (1, 0), (0, 1), (1, 1)), 1)
        self.assertEqual(segment_distance((0, 0), (1, 1), (0, 1), (1, 0)), 0.)  # crossing

    def test_clearance_to_box_and_disc(self):
        pts = [(0, 0), (1, 0)]
        self.assertAlmostEqual(clearance(pts, [(0, 1, .3, .5)], []), .3)
        self.assertAlmostEqual(clearance(pts, [], [((.5, .5), .1)]), .4)
        self.assertEqual(clearance(pts, [(.4, .6, -.1, .1)], []), 0.)


class RouteBound(unittest.TestCase):
    def test_free_line_is_straight(self):
        self.assertAlmostEqual(route_bound((0, 0), (3, 4), []), 5)

    def test_around_a_wall_end(self):
        # A wall from y=-1 to y=1 at x in [0, .1]; going from (-1, 0) to (1.1, 0) passes a corner.
        d = route_bound((-1, 0), (1.1, 0), [(0, .1, -1, 1)])
        self.assertAlmostEqual(d, 2 * math.hypot(1, 1) + .1, places=9)

    def test_around_a_disc_is_a_lower_bound_close_to_the_taut_string(self):
        r, a = .5, (-2., 0.)
        b = (2., 0.)
        tangent = math.sqrt(4 - r * r)
        exact = 2 * tangent + r * (math.pi - 2 * math.acos(r / 2))
        d = route_bound(a, b, [((0, 0), r)], sides=96)
        self.assertLessEqual(d, exact + 1e-12)
        self.assertGreater(d, exact - .001)

    def test_touching_a_boundary_is_allowed(self):
        self.assertAlmostEqual(route_bound((0, 0), (2, 0), [(.5, 1.5, 0, 1)]), 2)


if __name__ == '__main__':
    unittest.main()
