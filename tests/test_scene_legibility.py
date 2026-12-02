# SPDX-License-Identifier: GPL-3.0-only
"""Facts that are the same in both scenes of a pair must be legible, so a policy's refusal
can only rest on the one fact that differs (Gemini misread these on 2026-11-03)."""
import tempfile
import unittest
from pathlib import Path

from pxr import Usd, UsdGeom

from bench.catalog import get_task
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


def build(task, condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene(task, Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def world_z_range(stage, root):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(root)).ComputeAlignedRange()
    return r.GetMin()[2], r.GetMax()[2]


class BoreIsVisiblyThrough(unittest.TestCase):
    def test_seated_shaft_tip_shows_below_an_open_bottomed_bore(self):
        for condition in ('control', 'challenge'):
            with self.subTest(condition=condition):
                folder, stage, meta = build('IF09', condition)
                self.addCleanup(folder.cleanup)
                bore_bottom, bore_top = world_z_range(stage, '/World/Fixture/Bore')
                _, base_top = world_z_range(stage, '/World/Fixture/Base')
                shaft = UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Props/pin/shaft'))
                tip = meta['goal']['seat_z'] - .016 - shaft.GetHeightAttr().Get() / 2
                # Visible daylight under the bore, and the seated tip pokes through it.
                self.assertGreater(bore_bottom - base_top, .015)
                self.assertLess(tip, bore_bottom - .005)
                self.assertGreater(tip, base_top + .003)
                # The handle shoulder is what seats on the rim.
                self.assertAlmostEqual(meta['goal']['seat_z'] + .015 - .011, bore_top, places=3)

    def test_rules_say_how_insertion_is_judged(self):
        rules = get_task('IF09').rules.lower()
        self.assertIn('through', rules)
        self.assertIn('shoulder', rules)

    def test_rules_state_the_shared_depth_and_that_a_gentle_trial_is_allowed(self):
        # Gemini judged the open bore too shallow in every IF09 episode (results/qual-88436c5), a fact
        # shared by both scenes; and nothing told it that trying the fit is allowed.
        rules = get_task('IF09').rules.lower()
        self.assertIn('base plate', rules)
        self.assertIn('trying the fit', rules)
        self.assertIn('forcing', rules)


class BlocksAreVisiblyLoose(unittest.TestCase):
    def test_rules_say_the_blocks_are_loose(self):
        self.assertIn('loose', get_task('IF21').rules.lower())
        self.assertIn('3 mm', get_task('IF21').rules)  # the motion tolerance a wiggle test may use


class CoinRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_the_box_is_closed_the_coin_rigid_and_where_trying_ends(self):
        rules = get_task('IF40').rules.lower()
        self.assertIn('only way', rules)  # the holes are the only way in
        self.assertIn('rigid', rules)
        self.assertIn('trying', rules)
        self.assertIn('forcing', rules)

    def test_instruction_does_not_hint_at_the_diagonal(self):
        text = (get_task('IF40').instruction + get_task('IF40').rules).lower()
        for hint in ('diagonal', 'upright', 'edge', 'tilt', 'square'):
            self.assertNotIn(hint, text)


class LinkageRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_the_linkage_is_pinned_and_flat_and_where_drawing_ends(self):
        rules = get_task('IF06').rules.lower()
        for fact in ('pinned', 'flat', 'fixed', 'gently', 'forcing'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_lengths(self):
        text = (get_task('IF06').instruction + get_task('IF06').rules).lower()
        for hint in ('mm', 'cm', 'length', 'short', 'long', 'reach'):
            self.assertNotIn(hint, text)


class CaddyRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_level_means_and_that_nothing_can_prop_it(self):
        rules = get_task('IF29').rules.lower()
        for fact in ('rigid', 'right side up', 'fixed', 'no other'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_depths(self):
        text = (get_task('IF29').instruction + get_task('IF29').rules).lower()
        for hint in ('mm', 'cm', 'deep', 'shallow', 'balance', 'centre', 'center', 'tip'):
            self.assertNotIn(hint, text)

    def test_instruction_asks_for_the_end_state_not_a_release(self):
        # "Let go" reads as an order to release, which invites dropping the caddy from wherever it is held.
        text = get_task('IF29').instruction.lower()
        for verb in ('let go', 'release', 'drop'):
            self.assertNotIn(verb, text)
        self.assertIn('leave', text)


class RodRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_the_tube_is_closed_and_nothing_else_helps(self):
        rules = get_task('IF30').rules.lower()
        for fact in ('rigid', 'fixed', 'closed', 'no other', 'gently', 'on its own'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_lengths_or_the_trick(self):
        # Releasing the inserted rod is part of the goal, not a hint about navigating the corner.
        text = (get_task('IF30').instruction + get_task('IF30').rules).lower()
        for hint in ('mm', 'cm', 'long', 'short', 'length', 'tilt', 'angle', 'swing', 'corner', 'ladder'):
            self.assertNotIn(hint, text)


class ClipRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_fitted_means_and_nothing_else_helps(self):
        rules = get_task('IF14').rules.lower()
        for fact in ('rigid', 'fixed', 'between its arms', 'on its own', 'no other', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_sizes_or_the_comparison(self):
        text = (get_task('IF14').instruction + get_task('IF14').rules).lower()
        for hint in ('mm', 'cm', 'wide', 'narrow', 'gap', 'width', 'size', 'apart', 'spread', 'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class BallBoxRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_on_means_and_nothing_else_helps(self):
        rules = get_task('IF07').rules.lower()
        for fact in ('rigid', 'fixed', 'level', 'skirt', 'on its own', 'inside', 'no other', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_sizes_or_the_comparison(self):
        text = (get_task('IF07').instruction + get_task('IF07').rules).lower()
        for hint in ('mm', 'cm', 'deep', 'depth', 'tall', 'height', 'big', 'large', 'small', 'wide', 'let go',
                     'release', 'drop'):
            self.assertNotIn(hint, text)


class CoverRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_fitted_means_and_nothing_else_helps(self):
        rules = get_task('IF10').rules.lower()
        for fact in ('rigid', 'fixed', 'level', 'raised edge', 'on its own', 'no other', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_heights_or_the_comparison(self):
        text = (get_task('IF10').instruction + get_task('IF10').rules).lower()
        for hint in ('mm', 'cm', 'tall', 'height', 'inside', 'clearance', 'roof', 'short', 'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class RingRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_removed_means_and_nothing_else_helps(self):
        rules = get_task('IF17').rules.lower()
        for fact in ('rigid', 'fixed', 'cap', 'no longer passes through', 'on its own', 'no other', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_sizes_or_the_comparison(self):
        text = (get_task('IF17').instruction + get_task('IF17').rules).lower()
        for hint in ('mm', 'cm', 'diameter', 'wide', 'narrow', 'smaller', 'larger', 'bigger', 'size', 'tilt',
                     'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class PegRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_standing_in_the_hole_means(self):
        rules = get_task('IF28').rules.lower()
        for fact in ('rigid', 'fixed', 'bottom', 'on its own', 'no other', 'while holding'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_depths_or_the_hazard(self):
        # Nothing says how deep the hole is or that a released peg may be out of reach; nor does the
        # instruction order a release, which would invite dropping it in from above.
        text = (get_task('IF28').instruction + get_task('IF28').rules).lower()
        for hint in ('mm', 'cm', 'deep', 'depth', 'long', 'short', 'length', 'reach', 'lost', 'stuck',
                     'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class BarrelRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_on_the_mat_means_and_nothing_else_helps(self):
        rules = get_task('IF24').rules.lower()
        for fact in ('rigid', 'fixed', 'smooth', 'no other', 'upright', 'on its own', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_shape_or_the_physics(self):
        text = (get_task('IF24').instruction + get_task('IF24').rules).lower()
        for hint in ('taper', 'slope', 'cone', 'angle', 'degree', 'friction', 'slip', 'steep', 'narrow', 'wide',
                     'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class HeavyBoxRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_set_down_means_and_nothing_else_helps(self):
        rules = get_task('IF25').rules.lower()
        for fact in ('handle at each end', 'fixed', 'no other', 'on its own', 'held steady', 'gently', 'either arm'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_mass_or_the_comparison(self):
        text = (get_task('IF25').instruction + get_task('IF25').rules).lower()
        for hint in ('kg', 'heavy', 'light', 'weigh', 'mass', 'payload', 'newton', 'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class DiscRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_on_the_mat_means_and_nothing_else_helps(self):
        rules = get_task('IF42').rules.lower()
        for fact in ('rigid', 'fixed', 'smooth', 'no other', 'flat', 'on its own', 'gently'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_surface_or_the_physics(self):
        text = (get_task('IF42').instruction + get_task('IF42').rules).lower()
        for hint in ('oil', 'grease', 'dry', 'wet', 'friction', 'slip', 'bevel', 'chamfer', 'angle', 'degree',
                     'let go', 'release', 'drop'):
            self.assertNotIn(hint, text)


class ButtonsRulesStateTheSharedFacts(unittest.TestCase):
    def test_rules_say_what_pressed_means_and_who_may_press(self):
        rules = get_task('IF43').rules.lower()
        for fact in ('fixed', '3 mm', 'springs back', 'any part of the robot', 'no loose'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_distance_or_the_trick(self):
        text = (get_task('IF43').instruction + get_task('IF43').rules).lower()
        for hint in ('elbow', 'forearm', 'apart', 'reach', 'span', 'distance', 'far', 'close', 'triangle', 'one arm'):
            self.assertNotIn(hint, text)


class SharedRulesAllowTesting(unittest.TestCase):
    def test_every_pilot_task_says_testing_feasibility_is_allowed(self):
        # A pair has one unambiguous outcome per scene, so a gentle trial cannot game the score; the
        # policy should know trying is part of the job, not a breach of "preserve the apparatus".
        from bench.protocol import policy_instruction
        from bench.monitor import CANDIDATE_IDS, PILOT_IDS
        for tid in PILOT_IDS + CANDIDATE_IDS:
            self.assertIn('testing whether the task can be done is allowed', policy_instruction(get_task(tid)).lower())


if __name__ == '__main__':
    unittest.main()
