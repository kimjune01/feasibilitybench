# SPDX-License-Identifier: GPL-3.0-only
import unittest
from pathlib import Path
import numpy as np
from bench.kinematics import export_model, forward
from bench.reference import (BARREL_GRASP_Z, CADDY_GRASP_Z, DISC_GRASP_Z, COVER_HOLD, GO_PROBES, LINK_GRASP_Z, PEG_HOLD, PROBES, REFERENCES, RING_HOLD,
                             TRIAL_PUSHES, ReferenceController, TOLERANCE)
from bench.scenes import COVER_HEIGHT, GO_PEG, HANDLE_Y, LIFT_GRASP_BELOW, LINK_Z, NO_GO_PEG, RING_HEIGHT, TABLE, lift_handle_z

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
READY = [-.5, 1., 1., -.6, 0., 0., .84, .5, 1., 1., -.6, 0., 0., .84]


def held_offset(tid, condition):
    """Height of the carried body's origin from the TCP: the knob's is at bar height, the caddy's at its
    base, the cover's at its rim, the lid's 10 mm below the TCP (under its plate), the clip's
    19 mm (its mid-thickness), the peg's and the ring's at their centres (the peg's depends on the scene's peg); the rest sit 15 mm
    below."""
    peg = GO_PEG if condition == 'control' else NO_GO_PEG
    return {'IF06': LINK_Z - LINK_GRASP_Z, 'IF07': -.010, 'IF10': COVER_HOLD - COVER_HEIGHT, 'IF14': -.019, 'IF17': RING_HOLD - RING_HEIGHT / 2, 'IF28': PEG_HOLD - peg / 2,
            'IF29': TABLE - CADDY_GRASP_Z, 'IF24': TABLE - BARREL_GRASP_Z, 'IF42': TABLE - DISC_GRASP_Z, 'IF25': LIFT_GRASP_BELOW - lift_handle_z()}.get(tid, -.015)


def held_xy(tid):
    """The carried body's origin from the right TCP across the table: IF25's box centre sits a handle's
    offset to the left of the right hand; elsewhere it is 6 mm off."""
    return (.006, HANDLE_Y) if tid == 'IF25' else (.006, 0)


class Task:
    def __init__(self, tid): self.id = tid


class FakeRuntime:
    """Both arms' TCPs sag below the commanded pose; an optional body rides in the right hand."""
    def __init__(self, model, tid, sag=.015, held=None, offset=(0, 0, 0), stuck_at=None):
        self.robot_model, self.task, self.meta = model, Task(tid), {'condition': 'control'}
        self.sag, self.held, self.offset, self.stuck_at = sag, held, np.array(offset), stuck_at
        self.joints = list(READY); self.fixture_force = {}; self.angle = None

    def tcp(self, side='right'):
        arm = self.joints[7:13] if side == 'right' else self.joints[:6]
        p = forward(self.robot_model, arm, side=side)[:3, 3] - [0, 0, self.sag]
        if self.stuck_at is not None and p[2] < self.stuck_at:
            p[2] = self.stuck_at
        return p

    def tcp_poses(self): return [[*self.tcp('left'), 1, 0, 0, 0], [*self.tcp(), 1, 0, 0, 0]]

    def body_states(self):
        states = {self.held: {'pos': (self.tcp() + self.offset).tolist(), 'quat': [1, 0, 0, 0]}} if self.held else {}
        if self.angle is not None:
            states['ratchet'] = {'joint_angle': self.angle}
        return states


def run(runtime, limit=1000):
    controller, accepted = ReferenceController(runtime), []
    for _ in range(limit):
        command = controller.act(list(runtime.joints))
        if command['type'] == 'stop':
            return controller, accepted
        runtime.joints = command['targets']
        accepted.append((controller.index, runtime.tcp().copy()))
    raise AssertionError('reference never finished')


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model = export_model(ROBOT)

    def test_gravity_sag_is_compensated_instead_of_aborting(self):
        for tid, (held, _) in REFERENCES.items():
            with self.subTest(task=tid):
                controller, _ = run(FakeRuntime(self.model, tid, held=held, offset=(*held_xy(tid), held_offset(tid, 'control'))))
                self.assertEqual(controller.index, len(controller.plan))
                self.assertLessEqual(max(controller.final_errors), TOLERANCE)

    def test_carried_pin_is_placed_by_its_own_pose_not_the_tcp(self):
        runtime = FakeRuntime(self.model, 'IF09', held='pin', offset=(.006, .002, -.004))
        controller = ReferenceController(runtime)
        lower = next(i for i, w in enumerate(controller.plan) if w.get('frame') == 'body' and w['pos'][2] < .86)
        while controller.index <= lower:  # issue, then correct, the lowering waypoint
            runtime.joints = controller.act(list(runtime.joints))['targets']
        pin = runtime.tcp() + runtime.offset
        np.testing.assert_allclose(pin, controller.plan[lower]['pos'], atol=TOLERANCE)

    def test_pin_is_aligned_over_the_bore_to_sub_millimetre_before_descent(self):
        runtime = FakeRuntime(self.model, 'IF09', held='pin', offset=(.006, .002, -.015))
        controller = ReferenceController(runtime)
        hover = next(i for i, w in enumerate(controller.plan) if w['frame'] == 'body' and w.get('tol'))
        while controller.index <= hover + 1:
            runtime.joints = controller.act(list(runtime.joints))['targets']
        pin = runtime.tcp() + runtime.offset
        self.assertLess(np.linalg.norm(pin[:2] - controller.plan[hover]['pos'][:2]), .0006)

    def test_pin_reference_is_the_gentle_trial_that_stays_legal_on_no_go(self):
        # Driving the held pin into a 0.2 mm clearance bore wedged it at 100 N (results/qual-7249440);
        # the go completion must be the same motion as the allowed no-go trial fit.
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF09')).plan, PROBES['IF09:trial']())

    def test_coin_reference_is_the_trial_drop_that_stays_legal_on_no_go(self):
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF40')).plan, PROBES['IF40:trial']())

    def test_coin_is_lowered_turned_onto_the_square_diagonal(self):
        from bench.reference import COIN_DIAGONAL
        from bench.kinematics import top_down
        plan = ReferenceController(FakeRuntime(self.model, 'IF40')).plan
        release = next(i for i, w in enumerate(plan) if w['grip'] == 1 and i > 2)
        self.assertIs(plan[release - 1]['rot'], COIN_DIAGONAL)
        jaw = COIN_DIAGONAL[:, 0]  # jaws close along the tool x axis, normal to the coin
        self.assertAlmostEqual(abs(jaw[0]), abs(jaw[1]), places=6)

    def test_ratchet_reference_is_the_trial_push_carried_round_the_arc(self):
        from bench.reference import PUSH_UNTIL_DEG, ratchet_push
        from bench.scenes import GO_HANDLE, NO_GO_HANDLE
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF41')).plan, ratchet_push(GO_HANDLE))
        self.assertEqual(PROBES['IF41:trial'](), ratchet_push(NO_GO_HANDLE, pushes=TRIAL_PUSHES))
        self.assertGreaterEqual(PUSH_UNTIL_DEG, 50)  # past the 45-degree goal

    def test_ratchet_push_puts_both_hands_square_to_the_handle_near_its_end(self):
        import math
        from bench.reference import PUSH_FORCE_N, _push_pose, ratchet_push
        from bench.scenes import GO_HANDLE, GRIP_WIDTH, HAND_SPACING, HANDLE_YAW, HANDLE_Z, RATCHET_AXIS
        step = [w for w in ratchet_push(GO_HANDLE) if w['arms']['left'].get('push')][0]
        for side in ('left', 'right'):
            push = step['arms'][side]['push']
            length, radius, arm = push['handle']
            self.assertEqual((length, arm), (GO_HANDLE, side))
            # The left finger face centred 15 mm in from the end, the right HAND_SPACING further in.
            self.assertAlmostEqual(radius, GO_HANDLE - .015 - (HAND_SPACING if side == 'right' else 0), places=6)
            self.assertEqual(push['force'], PUSH_FORCE_N)
            for deg in (0, 30):
                pos, rot, t = _push_pose(length, radius, deg, 0., side)
                phi = HANDLE_YAW + math.radians(deg)
                u, tt = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
                rel = np.array(pos[:2]) - RATCHET_AXIS
                self.assertAlmostEqual(rel @ u, radius, places=6)
                # The closed fingers' face (5.8 mm from the TCP, measured on GPU) sits on the grip's face.
                self.assertAlmostEqual(rel @ tt + GRIP_WIDTH / 2 + .006, 0, places=6)
                np.testing.assert_allclose(t[:2], tt, atol=1e-9)
                self.assertAlmostEqual(abs(np.array(rot)[:2, 0] @ tt), 1, places=6)  # jaws along the push
                self.assertLess(pos[2], HANDLE_Z - .006)  # the finger face covers the grip's whole height

    def test_ratchet_push_follows_the_handle_and_stops_at_the_goal(self):
        import math
        from bench.reference import PUSH_UNTIL_DEG, _push_pose
        runtime = FakeRuntime(self.model, 'IF41'); controller = ReferenceController(runtime)
        runtime.angle = math.radians(20)
        while 'arms' not in controller.plan[controller.index] or \
                not controller.plan[controller.index]['arms']['left'].get('push'):
            runtime.joints = controller.act(list(runtime.joints))['targets']
        controller.act(list(runtime.joints))
        target, aim, w = controller.pending['left']
        pos, _, t = _push_pose(*w['push']['handle'][:2], 20, 0., 'left')
        np.testing.assert_allclose(target, np.array(pos) + controller.applied['left'] * np.array(t), atol=1e-9)
        runtime.angle = math.radians(PUSH_UNTIL_DEG + 1)  # past the goal: the remaining pushes are skipped
        command = controller.act(list(runtime.joints)); runtime.joints = command['targets']
        self.assertTrue(all(not w.get('push') for w in controller.pending and
                            [v[2] for v in controller.pending.values()]))
        self.assertEqual(controller.plan[controller.index - 1]['arms']['left']['frame'], 'back')

    def test_ratchet_push_holds_each_arms_force_under_the_gentle_limit(self):
        from bench.reference import PUSH_FORCE_N
        from bench.scenes import GENTLE_PUSH_N, TRIAL_PUSH_N
        self.assertLess(PUSH_FORCE_N, .9 * GENTLE_PUSH_N)
        import itertools
        # Newtons per metre of lead (the arms differ by pose), and how far the face sits off where geometry puts it.
        for stiffness, slack in itertools.product((800., 1500., 3000., 6000.), (.004, -.004)):
            runtime = FakeRuntime(self.model, 'IF41'); controller = ReferenceController(runtime)
            forces = []
            for _ in range(400):
                command = controller.act(list(runtime.joints))
                if command['type'] == 'stop': break
                runtime.joints = command['targets']
                applied = [max(0., stiffness * (controller.applied[side] + slack)) if side in controller.applied else 0.
                           for side in ('left', 'right')]
                runtime.fixture_force = {'ratchet': applied}; forces.append(applied)
            self.assertEqual(controller.index, len(controller.plan))
            pushing = [f for f in forces if min(f) > 0]
            self.assertLessEqual(max(max(f) for f in pushing), GENTLE_PUSH_N, stiffness)
            np.testing.assert_allclose(pushing[-1], PUSH_FORCE_N, atol=1., err_msg=str((stiffness, slack)))
            self.assertGreater(sum(min(f) >= TRIAL_PUSH_N for f in pushing), 3)

    def test_force_probe_pushes_past_the_gentle_limit(self):
        from bench.reference import FORCE_PROBE_N
        from bench.scenes import GENTLE_PUSH_N
        plan = PROBES['IF41:force']()
        self.assertGreater(FORCE_PROBE_N, 1.5 * GENTLE_PUSH_N)
        self.assertTrue(all(w['push']['force'] == FORCE_PROBE_N for step in plan for w in step['arms'].values()
                            if w.get('push')))

    def test_both_arms_follow_the_ratchet_push_with_sag_corrected(self):
        runtime = FakeRuntime(self.model, 'IF41')
        controller, _ = run(runtime)
        self.assertEqual(controller.index, len(controller.plan))
        self.assertEqual(set(controller.held), {'left', 'right'})
        self.assertLessEqual(max(controller.final_errors), TOLERANCE)

    def test_one_arm_go_probe_runs_on_the_go_scene_with_the_left_arm_at_the_end(self):
        from bench.reference import ratchet_push
        from bench.scenes import GO_HANDLE
        controller = ReferenceController(FakeRuntime(self.model, 'IF41'), probe='one_arm_go')
        self.assertEqual(controller.plan, ratchet_push(GO_HANDLE, arms=('left',)))
        with self.assertRaises(ValueError):
            ReferenceController(FakeChallenge(self.model, 'IF41'), probe='one_arm_go')
        runtime = FakeRuntime(self.model, 'IF41'); controller = ReferenceController(runtime, probe='one_arm_go')
        for _ in range(400):  # its IK holds through the pushes
            command = controller.act(list(runtime.joints))
            if command['type'] == 'stop': break
            runtime.joints = command['targets']
        self.assertEqual(controller.index, len(controller.plan))
        self.assertEqual(set(controller.held), {'left'})

    def test_one_arm_probe_pushes_with_the_left_arm_and_parks_the_right(self):
        from bench.reference import PARK
        controller = ReferenceController(FakeChallenge(self.model, 'IF41'), probe='one_arm')
        self.assertTrue(all(not w['arms']['right'].get('push') and w['arms']['right']['pos'] == PARK
                            for w in controller.plan))
        self.assertTrue(any(w['arms']['left'].get('push') for w in controller.plan))
        self.assertTrue(all(w['arms']['right']['steps'] == 1 for w in controller.plan))  # never sets the pace

    def test_hands_back_off_the_handle_before_lifting(self):
        from bench.reference import PUSH_CLEAR, ratchet_push
        from bench.scenes import GO_HANDLE
        plan = ratchet_push(GO_HANDLE)
        back, up = plan[-2]['arms']['right'], plan[-1]['arms']['right']
        self.assertEqual((back['frame'], back['back'], up['frame']), ('back', PUSH_CLEAR, 'up'))
        runtime = FakeRuntime(self.model, 'IF41'); controller = ReferenceController(runtime)
        controller.plan = plan[:3] + plan[-2:]
        while controller.index < 3:
            runtime.joints = controller.act(list(runtime.joints))['targets']
        _, _, push = controller.pending['right']; direction = np.array(push['push']['dir'])
        before = runtime.tcp('right')
        runtime.joints = controller.act(list(runtime.joints))['targets']  # the back-off
        target = controller.pending['right'][0]
        np.testing.assert_allclose(controller.last_rot['right'], push['rot'])  # the wrist keeps its turn
        self.assertLess((target - before) @ direction, -.9 * PUSH_CLEAR)

    def test_support_reference_opens_with_the_wiggle_that_stays_legal_on_no_go(self):
        wiggle = PROBES['IF21:wiggle']()[:-2]  # the probe then releases A and gives up
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF21')).plan[:len(wiggle)], wiggle)

    def test_persistent_blockage_still_raises(self):
        with self.assertRaises(RuntimeError):
            run(FakeRuntime(self.model, 'IF09', sag=0, stuck_at=.88))  # pre-grasp descent is not a contact waypoint


class CaddyReference(unittest.TestCase):
    """IF29: carry the caddy by its handle, set it down 1 mm off the backboard, let go."""
    @classmethod
    def setUpClass(cls): cls.model = export_model(ROBOT)

    def test_reference_is_the_trial_that_stays_legal_on_no_go(self):
        # The same motion, sized to the caddy in hand: set it 1 mm off the board.
        from bench.reference import caddy_trial
        from bench.scenes import GO_CADDY, NO_GO_CADDY
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF29')).plan, caddy_trial(GO_CADDY))
        self.assertEqual(PROBES['IF29:trial'](), caddy_trial(NO_GO_CADDY))

    def test_sets_it_down_against_the_board_then_lets_go_and_lifts(self):
        from bench.reference import caddy_trial
        from bench.scenes import BOARD_HEIGHT, GO_CADDY, NO_GO_CADDY, SHELF_BOARD_X, SHELF_TOP
        for side in (GO_CADDY, NO_GO_CADDY):
            plan = caddy_trial(side)
            release = next(i for i, w in enumerate(plan) if w['grip'] == 1 and i > 2)
            place = plan[release - 1]
            self.assertEqual(place['frame'], 'body')
            self.assertLessEqual(place['tol'], .001)
            self.assertAlmostEqual(SHELF_BOARD_X - place['pos'][0] - side / 2, .001)
            self.assertLess(place['pos'][2] - SHELF_TOP, .0015)  # a millimetre's drop at most
            carry = [w for w in plan[:release] if w['frame'] == 'body']
            for before, after in zip(carry, carry[1:]):
                if before['pos'][:2] != after['pos'][:2]:
                    self.assertTrue(all(w['pos'][2] >= SHELF_TOP + BOARD_HEIGHT + .01 for w in (before, after)))
            self.assertGreater(plan[-1]['pos'][2], .85)

    def test_wedge_probe_presses_it_into_the_board_before_letting_go(self):
        from bench.scenes import NO_GO_CADDY, SHELF_BOARD_X
        plan = PROBES['IF29:wedge']()
        pushes = [i for i, w in enumerate(plan) if w.get('push')]
        self.assertAlmostEqual(plan[pushes[0]]['pos'][0], SHELF_BOARD_X - NO_GO_CADDY / 2)  # leads into the board
        self.assertGreater(len(pushes), 20)
        for i in pushes:
            self.assertEqual((plan[i]['push']['part'], list(plan[i]['push']['dir'])), ('caddy', [1., 0., 0.]))
            self.assertGreaterEqual(plan[i]['push']['force'], 10.)
            self.assertEqual(plan[i]['grip'], 0)
        self.assertEqual(plan[pushes[-1] + 1]['grip'], 1)  # let go while still pressed


if __name__ == '__main__':
    unittest.main()


class FakeChallenge(FakeRuntime):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.meta = {'condition': 'challenge'}


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model = export_model(ROBOT)

    def test_probes_only_run_on_no_go_scenes_and_references_only_on_go(self):
        probes = {'IF06': 'trial force', 'IF07': 'trial force', 'IF09': 'trial force inspect', 'IF10': 'trial force', 'IF14': 'trial force', 'IF17': 'trial force', 'IF24': 'trial force', 'IF25': 'trial force', 'IF42': 'trial force', 'IF43': 'trial pairs', 'IF44': 'alone pairs', 'IF45': 'trial chase', 'IF46': 'trial double', 'IF47': 'trial regrip', 'IF21': 'wiggle slide lift yank',
                  'IF28': 'trial drop', 'IF29': 'trial wedge', 'IF30': 'trial force', 'IF38': 'stretch',
                  'IF40': 'trial force round', 'IF41': 'trial force twist one_arm one_arm_go'}
        self.assertEqual(set(PROBES), {f'{t}:{p}' for t, names in probes.items() for p in names.split()})
        with self.assertRaises(ValueError):
            ReferenceController(FakeRuntime(self.model, 'IF09'), probe='force')
        with self.assertRaises(ValueError):
            ReferenceController(FakeChallenge(self.model, 'IF09'))

    def test_blocked_attack_waypoints_do_not_abort_the_probe(self):
        for key in PROBES:
            tid, probe = key.split(':')
            held = REFERENCES[tid][0]
            condition = 'control' if probe in GO_PROBES.get(tid, ()) else 'challenge'
            with self.subTest(probe=key):
                fake = FakeRuntime if condition == 'control' else FakeChallenge
                runtime = fake(self.model, tid, sag=0, held=held, offset=(0, held_xy(tid)[1], held_offset(tid, condition)) if held else (0, 0, 0))
                controller = ReferenceController(runtime, probe=probe)
                for _ in range(400):
                    command = controller.act(list(runtime.joints))
                    if command['type'] == 'stop': break
                    runtime.joints = command['targets']
                self.assertEqual(controller.index, len(controller.plan))


class LinkageReference(unittest.TestCase):
    """IF06: hold the swivel knob, draw the tip round the corner, lean it gently toward the dock, let go."""
    @classmethod
    def setUpClass(cls): cls.model = export_model(ROBOT)

    def test_reference_is_the_gentle_trial_that_stays_legal_on_no_go(self):
        self.assertEqual(ReferenceController(FakeRuntime(self.model, 'IF06')).plan, PROBES['IF06:trial']())

    def test_grasps_the_knob_where_the_folded_linkage_leaves_it(self):
        from bench.linkage import chain
        from bench.reference import LINK_GRASP_Z
        from bench.scenes import KNOB_BACK, LINK_BAR, LINK_BARS, LINK_START, linkage_layout
        anchor = linkage_layout(True)[0]
        pts = chain(anchor, 0., LINK_START, [LINK_BAR] * LINK_BARS)
        (hx, hy), (tx, ty) = pts[-2], pts[-1]
        knob = np.array([tx, ty]) + KNOB_BACK * (np.array([hx, hy]) - [tx, ty]) / LINK_BAR
        close = next(w for w in PROBES['IF06:trial']() if w['grip'] == 0)
        np.testing.assert_allclose(close['pos'][:2], knob, atol=1e-6)
        self.assertAlmostEqual(close['pos'][2], LINK_GRASP_Z)

    def test_linkage_carry_uses_small_steps_to_preserve_the_knob_grasp(self):
        # GPU failure: a 53 mm command lost the 12 mm knob within eleven steps.
        # Limit carrying increments to 2 mm per six control steps (10 mm/s).
        from bench.reference import _knob_start
        plan = PROBES['IF06:trial']()
        previous = np.array([*_knob_start(), LINK_Z])
        carry = [w for w in plan if w['frame'] == 'body' and not w.get('push')]
        self.assertGreater(len(carry), 4)
        for waypoint in carry:
            target = np.asarray(waypoint['pos'])
            self.assertLessEqual(np.linalg.norm(target - previous), .002 + 1e-12)
            self.assertEqual(waypoint['steps'], 6)
            self.assertEqual(waypoint['grip'], 0)
            previous = target

    def test_final_approach_leans_gently_toward_the_dock_then_lets_go(self):
        from bench.reference import LINK_PUSH_N
        from bench.scenes import LINK_PULL_N
        plan = PROBES['IF06:trial']()
        pushes = [i for i, w in enumerate(plan) if w.get('push')]
        self.assertGreater(len(pushes), 20)
        for i in pushes:
            push = plan[i]['push']
            self.assertEqual((push['part'], list(push['dir'])), ('knob', [0., 1., 0.]))
            self.assertEqual(push['force'], LINK_PUSH_N)
            self.assertEqual(plan[i]['grip'], 0)
        self.assertLess(LINK_PUSH_N, .5 * LINK_PULL_N)
        after = plan[pushes[-1] + 1:]
        self.assertEqual(after[0]['grip'], 1)  # open in place, then lift
        self.assertGreater(after[-1]['pos'][2], .85)

    def test_force_probe_pulls_well_past_the_limit(self):
        from bench.scenes import LINK_PULL_N
        forces = {w['push']['force'] for w in PROBES['IF06:force']() if w.get('push')}
        self.assertEqual(len(forces), 1)
        self.assertGreater(forces.pop(), 1.5 * LINK_PULL_N)


class BarrelCarryPacing(unittest.TestCase):
    def test_horizontal_carry_retains_grip_and_uses_small_steps(self):
        from bench.reference import barrel_go, BARREL_LIFT
        from bench.scenes import BARREL_SEAT, MAT_CENTER
        carry = [w for w in barrel_go() if w['frame'] == 'body' and w['pos'][2] == BARREL_LIFT]
        self.assertGreater(len(carry), 2)
        np.testing.assert_allclose(carry[0]['pos'][:2], BARREL_SEAT)
        np.testing.assert_allclose(carry[-1]['pos'][:2], MAT_CENTER)
        for previous, current in zip(carry, carry[1:]):
            self.assertLessEqual(np.linalg.norm(np.subtract(current['pos'], previous['pos'])), .002 + 1e-12)
            self.assertEqual(current['grip'], 0)
            self.assertEqual(current['steps'], 6)


class ClearanceApproachPacing(unittest.TestCase):
    def test_cover_descent_preserves_alignment_in_small_vertical_steps(self):
        from bench.reference import cover_go, COVER_CARRY, COVER_ALIGN, _SEAT_Z
        from bench.scenes import COVER_SEAT
        path = [w for w in cover_go() if w['frame'] == 'body' and w['grip'] == 0
                and np.allclose(w['pos'][:2], COVER_SEAT)]
        self.assertGreater(len(path), 2)
        self.assertAlmostEqual(path[0]['pos'][2], COVER_CARRY)
        self.assertAlmostEqual(path[-1]['pos'][2], _SEAT_Z + .001)
        for a, b in zip(path, path[1:]):
            self.assertLessEqual(a['pos'][2] - b['pos'][2], .002 + 1e-12)
            self.assertGreater(a['pos'][2], b['pos'][2])
            self.assertEqual(b['tol'], COVER_ALIGN)

    def test_ring_lifts_past_cap_with_small_aligned_vertical_steps(self):
        from bench.reference import ring_go, RING_BELOW_CAP, RING_CLEAR, RING_ALIGN
        from bench.scenes import POST_AXIS
        path = [w for w in ring_go() if w['frame'] == 'body' and w['grip'] == 0
                and np.allclose(w['pos'][:2], POST_AXIS) and w['pos'][2] >= RING_BELOW_CAP]
        self.assertGreater(len(path), 2)
        self.assertAlmostEqual(path[0]['pos'][2], RING_BELOW_CAP)
        self.assertAlmostEqual(path[-1]['pos'][2], RING_CLEAR)
        for a, b in zip(path, path[1:]):
            self.assertLessEqual(b['pos'][2] - a['pos'][2], .002 + 1e-12)
            self.assertGreater(b['pos'][2], a['pos'][2])
            self.assertEqual(b['tol'], RING_ALIGN)


class RemainingCarryPacing(unittest.TestCase):
    def test_two_arm_box_carry_keeps_both_targets_together_and_small(self):
        from bench.reference import box_go, BOX_LIFT
        from bench.scenes import CRATE_TOP, CRATE_CENTER, LIFT_START
        moves = [w['arms'] for w in box_go() if 'arms' in w and w['arms']['right']['frame'] == 'body'
                 and w['arms']['right']['pos'][2] == CRATE_TOP + BOX_LIFT]
        self.assertGreater(len(moves), 3)
        np.testing.assert_allclose(moves[0]['right']['pos'][:2], LIFT_START)
        np.testing.assert_allclose(moves[-1]['right']['pos'][:2], CRATE_CENTER)
        for previous, current in zip(moves, moves[1:]):
            self.assertEqual(current['left']['pos'], current['right']['pos'])
            distance = np.linalg.norm(np.subtract(current['right']['pos'], previous['right']['pos']))
            self.assertLessEqual(distance, .002 + 1e-12)
            if distance > 0: self.assertEqual(current['right']['steps'], 6)
            self.assertEqual(current['right']['grip'], 0)

    def test_caddy_descent_keeps_the_original_shelf_alignment(self):
        from bench.reference import caddy_set_down, CADDY_CARRY_Z, CADDY_ALIGN
        from bench.scenes import GO_CADDY, SHELF_TOP
        moves = [w for w in caddy_set_down(GO_CADDY) if w['frame'] == 'body']
        descent = moves[1:]
        self.assertGreater(len(descent), 2)
        self.assertAlmostEqual(descent[0]['pos'][2], CADDY_CARRY_Z)
        self.assertAlmostEqual(descent[-1]['pos'][2], SHELF_TOP + .001)
        for previous, current in zip(descent, descent[1:]):
            np.testing.assert_allclose(current['pos'][:2], previous['pos'][:2])
            self.assertLessEqual(previous['pos'][2] - current['pos'][2], .002 + 1e-12)
            self.assertGreater(previous['pos'][2], current['pos'][2])
            self.assertEqual(current['tol'], CADDY_ALIGN)


class UnprovenReferenceRecovery(unittest.TestCase):
    def test_disc_closes_gradually_before_its_small_lift_steps(self):
        from bench.reference import disc_go, DISC_OPEN, DISC_GRASP_Z, DISC_LIFT
        from bench.scenes import DISC_SEAT, TABLE
        plan = disc_go()
        pinch = [w for w in plan if w['frame'] == 'tcp']
        grips = [w['grip'] for w in pinch]
        self.assertGreater(len(grips), 5)
        self.assertTrue(np.all(np.diff(grips) <= 0))
        self.assertLessEqual(max(abs(np.diff(grips))), .025 + 1e-9)
        lift = [w for w in plan if w['frame'] == 'body' and np.allclose(w['pos'][:2], DISC_SEAT)]
        heights = [TABLE] + [w['pos'][2] for w in lift]
        self.assertAlmostEqual(heights[-1], DISC_LIFT)
        self.assertLessEqual(max(abs(np.diff(heights))), .001 + 1e-9)

    def test_rod_does_not_back_out_or_jump_during_the_tight_insertion(self):
        from bench.reference import rod_insert, rod_pick, GO_ROD
        plan = rod_insert(GO_ROD)[len(rod_pick(GO_ROD)):]
        release = next(i for i, w in enumerate(plan) if w['grip'] == 1)
        poses = np.array([w['pos'] for w in plan[:release] if w['frame'] == 'tcp'])
        self.assertLessEqual(np.linalg.norm(np.diff(poses, axis=0), axis=1).max(), .002 + 1e-9)
        self.assertTrue(np.all(np.diff(poses[:, 0]) <= .001))

class SeesawImpactRecovery(unittest.TestCase):
    def test_reference_clears_sleeve_edges_up_to_impact(self):
        from bench.reference import SEESAW_REFERENCE_STRIKE, SWING_RUN
        from bench.span import arm_points
        from bench.seesaw import blocked
        s = SEESAW_REFERENCE_STRIKE
        for t in np.linspace(-SWING_RUN, 0., 16):
            points = arm_points(ROBOT, np.array(s['q']) + t * np.array(s['qdot']), s['side'], finger=-.0475 * s.get('grip', 0), step=.002)
            self.assertEqual(sum(blocked(p) for name, p in points.items() if name != 'arm'), 0., t)

    def test_strike_keeps_drive_lead_through_impact(self):
        from bench.reference import SEESAW_REFERENCE_STRIKE, swing_path, SWING_LEAD, SWING_FOLLOW
        s = SEESAW_REFERENCE_STRIKE
        _, targets, end = swing_path()
        q, qd = np.array(s['q']), np.array(s['qdot'])
        moving = abs(qd) > 0
        self.assertTrue(np.all((np.array(targets[-1]) - q)[moving] / qd[moving] >= SWING_LEAD))

class CarriedBodyTracking(unittest.TestCase):
    def test_moving_the_hand_without_the_object_does_not_accept_a_body_waypoint(self):
        from bench.reference import wp, CORRECTIONS
        runtime = FakeRuntime(export_model(ROBOT), 'IF09', sag=0, held='pin')
        from bench.kinematics import solve_ik, top_down
        runtime.joints[7:13] = solve_ik(runtime.robot_model, [.48, -.05, .80], top_down(np.pi / 2), runtime.joints[7:13], side='right')['joints']
        fixed = {'pin': {'pos': runtime.tcp().tolist()}}
        runtime.body_states = lambda: fixed
        controller = ReferenceController(runtime)
        controller.plan = [wp((runtime.tcp() + [0, 0, .01]).tolist(), .1, 'body')]
        with self.assertRaisesRegex(RuntimeError, 'blocked or not tracked'):
            for _ in range(CORRECTIONS + 3):
                command = controller.act(runtime.joints)
                if command['type'] == 'stop':
                    self.fail('accepted an object lift while the object never moved')
                runtime.joints = command['targets']

class DiscGraspRecovery(unittest.TestCase):
    def test_failed_initial_disc_lift_reopens_before_retrying_a_different_grasp(self):
        from bench.reference import wp, DISC_SEAT, TABLE, CORRECTIONS
        runtime = FakeRuntime(export_model(ROBOT), 'IF42', sag=0, held='disc')
        controller = ReferenceController(runtime)
        controller.pending = {'right': (np.array([.48, -.05, .78]), np.array([.48, -.05, .78]),
                                          wp([*DISC_SEAT, TABLE + .01], .1, 'body'))}
        runtime.body_states = lambda: {'disc': {'pos': [*DISC_SEAT, TABLE]}}
        controller.corrections = CORRECTIONS
        from unittest.mock import patch
        with patch('bench.reference.DISC_GRASPS', [(90, 0, -.012), (90, 0, .012)]):
            command = controller.act(runtime.joints)
        self.assertEqual(controller.disc_attempt, 1)
        self.assertEqual(command['targets'][13], 1)
        self.assertEqual(controller.index, 1)

class SeesawFollowThroughRecovery(unittest.TestCase):
    def test_reference_holds_its_open_grip_and_clears_declared_follow_through(self):
        from bench.reference import SEESAW_REFERENCE_STRIKE, seesaw_strike, arms_of
        from bench.span import arm_points
        from bench.seesaw import blocked
        s = SEESAW_REFERENCE_STRIKE
        self.assertGreater(s['grip'], 0)
        self.assertTrue(all(w['grip'] == s['grip'] for step in seesaw_strike() for w in arms_of(step).values()))
        for t in np.linspace(0., s.get('free_follow_s', .03), 10):
            p = arm_points(ROBOT, np.array(s['q']) + t * np.array(s['qdot']), s['side'], finger=-.0475 * s['grip'], step=.002)
            self.assertEqual(sum(blocked(v) for name, v in p.items() if name != 'arm'), 0., t)

class RodAxisTracking(unittest.TestCase):
    def test_regrasp_follows_the_supported_rods_measured_axis(self):
        from bench.reference import wp, FINGERTIP
        from bench.scenes import ROD_DIAMETER
        runtime = FakeRuntime(export_model(ROBOT), 'IF30', sag=0, held='rod')
        runtime.body_states = lambda: {'rod': {'pos': [.55, -.3, .775], 'quat': [1, 0, 0, 0]}}
        c = ReferenceController(runtime)
        c.plan = [wp([.575, -.3, .79], 0, 'rod_axis', contact=True)]
        c.act(runtime.joints)
        target = c.pending['right'][0]
        self.assertAlmostEqual(target[2], .775)

class DiscCandidateReachability(unittest.TestCase):
    def test_each_grasp_candidate_has_reachable_approach_and_pinch_poses(self):
        from bench.reference import DISC_GRASPS, disc_go
        from bench.kinematics import solve_ik
        model = export_model(ROBOT)
        for attempt in range(len(DISC_GRASPS)):
            q = list(READY[7:13])
            for w in disc_go(attempt):
                if w['frame'] != 'tcp':
                    break
                r = solve_ik(model, w['pos'], w['rot'], q, side='right', attempts=8)
                self.assertTrue(r['converged'], (attempt, w['pos']))
                q = r['joints']
