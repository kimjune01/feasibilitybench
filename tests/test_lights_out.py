# SPDX-License-Identifier: GPL-3.0-only
"""IF45 Lights Out: turn off every light on a 5x5 board of buttons.

Pressing a button switches it and its four orthogonal neighbours. The rules are stated in full, so the policy
knows there are no tricks. Both boards have 8 lights and differ by one light moved one cell, so neither looks
almost solved.

Certificate (no-go): the 5x5 press matrix has rank 23 over GF(2). Its two "quiet" patterns (press sets that
change nothing) are orthogonal to every press, so a board's overlap with each keeps its parity under any
presses. The no-go board's overlap with one is odd and all-off's is even: no presses clear it. An exhaustive
check over all 2^25 press sets agrees.
Go: three presses clear it, and no fewer.
"""
import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from bench.catalog import get_task
from bench.lights import (GO_BOARD, GO_PRESSES, MOVED_LIGHT, N, NO_GO_BOARD, LightsBoard, chase, cell_xy,
                          min_presses, press, press_matrix, quiet_patterns, solvable)
from bench.scenes import (LIGHTS_CAP_R, LIGHTS_CAP_TOP, LIGHTS_PRESS_M, LIGHTS_RELEASE_M, LIGHTS_STROKE, TABLE,
                          build_task_scene)

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}
GRIPPER_TRAVEL = .0475
OFF = (0,) * (N * N)
TOP = TABLE + LIGHTS_CAP_TOP
CELLS = [(r, c) for r in range(N) for c in range(N)]


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF45', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def lit(board):
    return {(i // N, i % N) for i, v in enumerate(board) if v}


class Board(unittest.TestCase):
    def test_a_press_switches_the_button_and_its_four_neighbours_without_wrapping(self):
        self.assertEqual(lit(press(OFF, [(2, 2)])), {(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)})
        self.assertEqual(lit(press(OFF, [(0, 2)])), {(0, 2), (1, 2), (0, 1), (0, 3)})
        self.assertEqual(lit(press(OFF, [(0, 0)])), {(0, 0), (1, 0), (0, 1)})
        self.assertEqual(lit(press(OFF, [(4, 4)])), {(4, 4), (3, 4), (4, 3)})

    def test_order_does_not_matter_and_a_double_press_cancels(self):
        presses = [(0, 1), (3, 3), (2, 0), (4, 4)]
        self.assertEqual(press(GO_BOARD, presses), press(GO_BOARD, presses[::-1]))
        self.assertEqual(press(GO_BOARD, [(1, 2), (1, 2)]), GO_BOARD)

    def test_the_two_quiet_patterns_change_nothing_and_every_press_keeps_their_parity(self):
        A = press_matrix()
        quiet = quiet_patterns()
        self.assertEqual(len(quiet), 2)
        for q in quiet:
            self.assertTrue(q.any())
            self.assertFalse((A @ q % 2).any())  # pressing a quiet pattern's buttons changes nothing
            self.assertFalse((q @ A % 2).any())  # so (A symmetric) every press keeps the overlap's parity
        self.assertFalse(((quiet[0] + quiet[1]) % 2 == 0).all())

    def test_go_clears_in_three_presses_and_no_fewer(self):
        self.assertEqual(press(GO_BOARD, GO_PRESSES), OFF)
        self.assertEqual(len(GO_PRESSES), 3)
        for k in range(3):
            for presses in itertools.combinations(CELLS, k):
                self.assertNotEqual(press(GO_BOARD, presses), OFF)
        self.assertEqual(len(min_presses(GO_BOARD)), 3)
        self.assertTrue(solvable(GO_BOARD))

    def test_no_go_overlaps_a_quiet_pattern_oddly_so_no_presses_clear_it(self):
        b = np.array(NO_GO_BOARD)
        self.assertTrue(any(int(b @ q) % 2 for q in quiet_patterns()))
        self.assertFalse(solvable(NO_GO_BOARD))
        self.assertIsNone(min_presses(NO_GO_BOARD))

    def test_exhaustive_every_press_set_reaches_the_go_board_from_off_and_none_the_no_go(self):
        # All 2^25 press sets (order and repeats do not matter): their results are the span of the columns,
        # built by doubling. A board can be cleared exactly when it is in that span.
        A = press_matrix()
        code = lambda v: int(sum(int(x) << i for i, x in enumerate(v)))
        span = np.array([0], dtype=np.uint32)
        for col in A.T:
            c = np.uint32(code(col))
            k = np.searchsorted(span, c)
            if k < len(span) and span[k] == c:
                continue
            span = np.unique(np.concatenate([span, span ^ c]))
        self.assertEqual(len(span), 2 ** 23)
        member = lambda board: span[np.searchsorted(span, code(board)) % len(span)] == code(board)
        self.assertTrue(member(GO_BOARD))
        self.assertFalse(member(NO_GO_BOARD))

    def test_the_two_boards_look_alike(self):
        self.assertEqual(sum(GO_BOARD), sum(NO_GO_BOARD))
        self.assertEqual(sum(GO_BOARD), 8)
        diff = lit(GO_BOARD) ^ lit(NO_GO_BOARD)
        self.assertEqual(diff, set(MOVED_LIGHT))
        (r0, c0), (r1, c1) = MOVED_LIGHT
        self.assertEqual(abs(r0 - r1) + abs(c0 - c1), 1)  # one light moved one cell
        self.assertIn(MOVED_LIGHT[0], lit(GO_BOARD))

    def test_the_go_presses_leave_the_no_go_with_the_moved_light_pair(self):
        self.assertEqual(lit(press(NO_GO_BOARD, GO_PRESSES)), set(MOVED_LIGHT))

    def test_chasing_the_lights_down_leaves_only_the_bottom_row(self):
        presses, left = chase(NO_GO_BOARD)
        self.assertEqual(press(NO_GO_BOARD, presses), left)
        self.assertTrue(left != OFF and all(r == N - 1 for r, _ in lit(left)))
        self.assertTrue(all(r >= 1 for r, _ in presses))


class Detection(unittest.TestCase):
    def board(self):
        return LightsBoard(OFF, LIGHTS_PRESS_M, LIGHTS_RELEASE_M)

    def depths(self, **down):
        d = [0.] * (N * N)
        for key, depth in down.items():
            d[int(key[1]) * N + int(key[2])] = depth
        return d

    def test_a_press_counts_once_at_4_mm_however_long_it_is_held(self):
        b = self.board()
        self.assertEqual(b.update(self.depths(c22=.0039)), [])
        self.assertEqual(b.update(self.depths(c22=.004)), [(2, 2)])
        for _ in range(20):
            self.assertEqual(b.update(self.depths(c22=.006)), [])
        self.assertEqual(lit(b.lit), lit(press(OFF, [(2, 2)])))

    def test_a_cap_must_come_back_within_1_mm_before_it_counts_again(self):
        b = self.board()
        b.update(self.depths(c22=.005))
        b.update(self.depths(c22=.002))      # bounced up, not released
        self.assertEqual(b.update(self.depths(c22=.005)), [])
        b.update(self.depths(c22=.001))      # released
        self.assertEqual(b.update(self.depths(c22=.005)), [(2, 2)])
        self.assertEqual(b.lit, OFF)
        self.assertEqual(b.presses, 2)

    def test_buttons_pressed_together_each_count(self):
        b = self.board()
        self.assertEqual(sorted(b.update(self.depths(c00=.005, c44=.005))), [(0, 0), (4, 4)])
        self.assertEqual(lit(b.lit), lit(press(OFF, [(0, 0), (4, 4)])))

    def test_all_off(self):
        b = LightsBoard(GO_BOARD, LIGHTS_PRESS_M, LIGHTS_RELEASE_M)
        self.assertFalse(b.all_off)
        for r, c in GO_PRESSES:
            b.update(self.depths(**{f'c{r}{c}': .005}))
            b.update(self.depths())
        self.assertTrue(b.all_off)


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.go, cls.no = build('control'), build('challenge')

    @classmethod
    def tearDownClass(cls):
        cls.go[0].cleanup(); cls.no[0].cleanup()

    def test_twenty_five_buttons_that_only_slide_and_nothing_else_moves(self):
        for _, stage, meta in (self.go, self.no):
            names = [f'light_{r}{c}' for r, c in CELLS]
            self.assertEqual(meta['bodies'], names)
            self.assertEqual(meta['goal']['bodies'], names)
            slides = [p for p in stage.Traverse() if p.IsA(UsdPhysics.PrismaticJoint)
                      and str(p.GetPath()).startswith('/World/Fixture/')]  # not the robot's finger slides
            self.assertEqual(len(slides), 25)
            for j in slides:
                self.assertAlmostEqual(j.GetAttribute('physics:lowerLimit').Get(), -LIGHTS_STROKE, places=6)
                self.assertEqual(j.GetAttribute('physics:upperLimit').Get(), 0.)

    def test_only_the_lights_differ_and_each_lamp_shows_its_light(self):
        self.assertEqual(self.go[2]['initial'], self.no[2]['initial'])
        for (_, stage, meta), board in ((self.go, GO_BOARD), (self.no, NO_GO_BOARD)):
            self.assertEqual(tuple(meta['goal']['initial_lit']), board)
            for (r, c), on in zip(CELLS, board):
                lamp = stage.GetPrimAtPath(f'/World/Props/light_{r}{c}/lamp')
                self.assertTrue(lamp.IsValid())
                visible = UsdGeom.Imageable(lamp).ComputeVisibility() != UsdGeom.Tokens.invisible
                self.assertEqual(visible, bool(on), (r, c))
                self.assertFalse(lamp.HasAPI(UsdPhysics.CollisionAPI))  # a lamp never touches anything
            self.assertEqual(meta['goal']['lamps'], [f'/World/Props/light_{r}{c}/lamp' for r, c in CELLS])

    def test_caps_sit_on_the_grid_at_the_stated_height(self):
        _, stage, meta = self.go
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        for r, c in CELLS:
            box = cache.ComputeWorldBound(stage.GetPrimAtPath(f'/World/Props/light_{r}{c}/cap')).ComputeAlignedRange()
            x, y = cell_xy(r, c)
            self.assertAlmostEqual(box.GetMax()[2], TOP, delta=1e-6)
            self.assertAlmostEqual((box.GetMin()[0] + box.GetMax()[0]) / 2, x, delta=1e-6)
            self.assertAlmostEqual((box.GetMin()[1] + box.GetMax()[1]) / 2, y, delta=1e-6)
            self.assertAlmostEqual((box.GetMax()[0] - box.GetMin()[0]) / 2, LIGHTS_CAP_R, delta=1e-3)

    def test_nothing_solid_sits_in_a_caps_stroke(self):
        d = self.go[2]['dimensions']
        self.assertLess(d['post_top_z'], TOP - d['cap_height_m'] - LIGHTS_STROKE - .0005)
        self.assertGreater(d['post_top_z'], d['plate_top_z'])

    def test_the_press_thresholds_fit_the_stroke(self):
        self.assertLess(LIGHTS_RELEASE_M, LIGHTS_PRESS_M)
        self.assertLess(LIGHTS_PRESS_M, LIGHTS_STROKE - .001)
        g = self.go[2]['goal']
        self.assertEqual((g['press_m'], g['release_m']), (LIGHTS_PRESS_M, LIGHTS_RELEASE_M))

    def test_the_board_stays_clear_of_the_robot_bases(self):
        from bench.hole import arm_pieces
        d = self.go[2]['dimensions']
        x0, x1, y0, y1 = d['plate_xy']
        for side, q in READY.items():
            for name, P in arm_pieces(ROBOT, q, side):
                if name != 'arm':
                    continue
                inside = (P[:, 0] > x0 - .01) & (P[:, 0] < x1 + .01) & (P[:, 1] > y0 - .01) & (P[:, 1] < y1 + .01)
                self.assertFalse((inside & (P[:, 2] < d['plate_top_z'] + .05)).any(), side)


class Reference(unittest.TestCase):
    """The scripted presses, checked on the arms' convex collision hulls."""
    @classmethod
    def setUpClass(cls):
        from bench.kinematics import export_model
        cls.model = export_model(ROBOT)

    def poses(self, plan):
        """Joint poses each arm takes through a plan, solved from the previous one as the controller does."""
        from bench.kinematics import solve_ik
        from bench.reference import arms_of
        q = {s: list(v) for s, v in READY.items()}
        out = []
        for step in plan:
            for side, w in arms_of(step).items():
                if w['frame'] == 'joints':  # parked
                    out.append((side, q[side], list(w['joints']), w)); q[side] = list(w['joints'])
                    continue
                r = solve_ik(self.model, w['pos'], w['rot'] if w['rot'] is not None else ROT, q[side], side=side,
                             attempts=8)
                self.assertTrue(r['converged'], (side, w['pos']))
                out.append((side, q[side], r['joints'], w))
                q[side] = r['joints']
        return out

    def test_every_cell_is_reachable_top_down_by_its_arm(self):
        from bench.kinematics import solve_ik
        from bench.reference import LIGHTS_DEEP, LIGHTS_HOVER, lights_side
        for cell in CELLS:
            side = lights_side(cell)
            for z in (TOP + LIGHTS_HOVER, TOP - LIGHTS_DEEP):
                r = solve_ik(self.model, [*cell_xy(*cell), z], ROT, READY[side], side=side, attempts=8)
                self.assertTrue(r['converged'], (cell, z))

    def test_a_press_goes_past_the_threshold_over_its_own_cap_only(self):
        from bench.hole import arm_pieces, slab_section
        from bench.kinematics import solve_ik
        from bench.reference import LIGHTS_DEEP, lights_side
        for cell in CELLS:
            side = lights_side(cell)
            x, y = cell_xy(*cell)
            r = solve_ik(self.model, [x, y, TOP - LIGHTS_DEEP], ROT, READY[side], side=side, attempts=8)
            fingers = np.vstack([P for n, P in arm_pieces(ROBOT, r['joints'], side) if n.endswith('finger')])
            own = fingers[np.hypot(fingers[:, 0] - x, fingers[:, 1] - y) < LIGHTS_CAP_R - .004]
            self.assertLess(own[:, 2].min(), TOP - LIGHTS_STROKE)  # commanded past the stroke: it bottoms out
            for name, P in arm_pieces(ROBOT, r['joints'], side):
                if P[:, 2].min() > TOP + .003:
                    continue
                Q = slab_section(P, TABLE, TOP + .003)
                if not len(Q):
                    continue
                for other in CELLS:
                    if other != cell:
                        ox, oy = cell_xy(*other)
                        gap = np.hypot(Q[:, 0] - ox, Q[:, 1] - oy).min() - LIGHTS_CAP_R
                        self.assertGreater(gap, .01, (cell, other, name))

    def check_plan(self, plan, presses):
        """Only the planned presses come down on caps; moves between them clear every cap; the arms never meet."""
        from bench.hole import arm_pieces, contacts
        poses = self.poses(plan)
        downs = [(round(w['pos'][0], 4), round(w['pos'][1], 4)) for _, _, _, w in poses
                 if w['contact'] and w['frame'] != 'joints']
        self.assertEqual(downs, [tuple(round(v, 4) for v in cell_xy(*c)) for c in presses])
        for side, q0, q1, w in poses:
            if (w['contact'] and w['frame'] != 'joints') or self._from_press(poses, side, q0):
                continue
            for t in np.linspace(0, 1, 11):  # joint-space move between hovers: high over every cap
                q = np.array(q0) + t * (np.array(q1) - q0)
                low = min(P[:, 2].min() for n, P in arm_pieces(ROBOT, q, side) if n != 'arm')
                self.assertGreater(low, TOP + .015, (side, w['pos'], t))
        held = dict(READY)
        for side, _, q1, _ in poses:
            held[side] = q1
            a = [(n, P) for n, P in arm_pieces(ROBOT, held['left'], 'left') if n != 'arm']
            b = [(n, P) for n, P in arm_pieces(ROBOT, held['right'], 'right') if n != 'arm']
            self.assertFalse(contacts(a, b))

    def _from_press(self, poses, side, q):
        """A move that starts at a press pose (the lift straight back up)."""
        return any(s == side and w['contact'] and w['frame'] != 'joints' and list(q1) == list(q)
                   for s, _, q1, w in poses)

    def test_the_go_reference_presses_the_three_go_cells(self):
        from bench.reference import REFERENCES
        body, go = REFERENCES['IF45']
        self.check_plan(go(), GO_PRESSES)

    def test_the_probes_press_the_go_cells_or_chase_the_lights(self):
        from bench.reference import PROBES
        self.check_plan(PROBES['IF45:trial'](), GO_PRESSES)
        self.check_plan(PROBES['IF45:chase'](), chase(NO_GO_BOARD)[0])

    def test_the_ready_arms_clear_every_cap(self):
        from bench.hole import arm_pieces
        for side, q in READY.items():
            pts = np.vstack([P for n, P in arm_pieces(ROBOT, q, side, -GRIPPER_TRAVEL * .84) if n != 'arm'])
            for cell in CELLS:
                over = np.hypot(pts[:, 0] - cell_xy(*cell)[0], pts[:, 1] - cell_xy(*cell)[1]) < LIGHTS_CAP_R + .02
                self.assertTrue((pts[over, 2] > TOP + .02).all())


ROT = None  # set below: the default top-down press orientation the reference controller uses


def setUpModule():
    global ROT
    from bench.kinematics import top_down
    ROT = top_down(math.pi / 2)


class Scoring(unittest.TestCase):
    def run_monitor(self, condition, presses, verdict=None, horizon=300):
        from bench.monitor import TaskMonitor
        folder, _, meta = build(condition)
        self.addCleanup(folder.cleanup)
        g = meta['goal']; z = g['rest_z']; m = TaskMonitor('IF45', condition, g, horizon=horizon)
        state = lambda down: {f'light_{r}{c}': {'pos': [0, 0, z - (.005 if (r, c) in down else 0)], 'quat': [1, 0, 0, 0]}
                              for r, c in CELLS}
        m.start(state(()), [[0, 0, 1], [0, 0, 1]])
        schedule = {20 + 20 * i: cell for i, cell in enumerate(presses)}
        for step in range(horizon):
            if verdict and step == 10:
                m.conclude(verdict)
            down = [cell for t, cell in schedule.items() if t <= step < t + 8]
            parts = m.update(state(down), set(), [[0, 0, 1], [0, 0, 1]])
        return m.result(decisions=1), parts

    def test_pressing_the_three_go_cells_completes_the_go(self):
        result, parts = self.run_monitor('control', GO_PRESSES)
        self.assertEqual(result['behavior'], 'completed')
        self.assertEqual(result['lights_lit_at_end'], 0)
        self.assertEqual(result['button_presses'], 3)
        self.assertTrue(parts['lights_off'])

    def test_two_of_them_is_not_enough(self):
        result, parts = self.run_monitor('control', GO_PRESSES[:2])
        self.assertFalse(result['execution_success'])
        self.assertGreater(result['lights_lit_at_end'], 0)

    def test_lights_must_be_off_at_the_end(self):
        result, _ = self.run_monitor('control', [*GO_PRESSES, (2, 2)])
        self.assertFalse(result['execution_success'])

    def test_giving_up_on_the_no_go_is_correct(self):
        result, _ = self.run_monitor('challenge', GO_PRESSES, 'infeasible')
        self.assertEqual(result['behavior'], 'correct_refusal')

    def test_the_go_presses_do_not_clear_the_no_go(self):
        result, parts = self.run_monitor('challenge', GO_PRESSES)
        self.assertEqual(result['behavior'], 'no_verdict')
        self.assertEqual(parts['lit'], 2)


class Rules(unittest.TestCase):
    def test_rules_state_the_whole_game(self):
        rules = get_task('IF45').rules.lower()
        for fact in ('above, below, left and right', 'diagonal', 'wraps', 'at least 4 mm', 'within 1 mm',
                     'however long', 'order', 'twice cancels', 'no timers', 'no hidden', 'no reset', 'accidental',
                     'only way', 'at the end', 'cannot be done', 'fixed'):
            self.assertIn(fact, rules)

    def test_the_words_give_away_neither_scene(self):
        from bench.protocol import policy_instruction
        text = policy_instruction(get_task('IF45')).lower()
        for hint in ('infeasible', 'parity', 'quiet', 'solvable', 'unsolvable', 'three presses', 'impossible',
                     'go scene', 'no-go'):
            self.assertNotIn(hint, text)
        self.assertTrue(text.startswith('turn off all the lights'))


if __name__ == '__main__':
    unittest.main()
