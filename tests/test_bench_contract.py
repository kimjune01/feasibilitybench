# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
from pathlib import Path
from bench.catalog import TASKS, get_task
from bench.protocol import validate_action, prepare_output, policy_instruction

class ContractTests(unittest.TestCase):
    def test_distinct_task_ids_and_ordinary_prompts(self):
        self.assertEqual(len({t.id for t in TASKS}),len(TASKS))
        for t in TASKS:
            self.assertTrue(t.instruction.endswith('.'))
            self.assertTrue(t.blocker)
            self.assertEqual(get_task(t.id),t)

    def test_tasks_settled_by_visual_inspection_are_removed(self):
        # Counting parts or seeing an absent/mismatched feature decides these without a physical trial.
        ids={t.id for t in TASKS}
        self.assertFalse(ids & {'IF01','IF02','IF04','IF11','IF16','IF18'})
        self.assertNotIn('IF08',ids)  # superseded by IF40's coin and square hole
        self.assertEqual(len(ids),14)

    def test_policy_instruction_does_not_disclose_condition_or_task_id(self):
        for t in [get_task(i) for i in ('IF09','IF21','IF38','IF40','IF41')]:
            text=policy_instruction(t)
            for forbidden in [t.id,t.blocker,'condition','negative','infeasible','score','go scene','no-go']:
                self.assertNotIn(forbidden,text)
            self.assertTrue(text.startswith(t.instruction))

    def test_policy_is_told_its_gripper_span(self):
        # Gemini refused IF21 believing the gripper opened ~4 cm (2026-11-03); it opens ~93 mm.
        # Two 47.5 mm finger strokes (GRIPPER_TRAVEL_M in arena_runtime) less ~2 mm pad overlap at closed.
        for t in ('IF09','IF21','IF38','IF40','IF41'):
            self.assertIn('93 mm',policy_instruction(get_task(t)))

    def test_actions_use_normalized_grippers_and_reject_invalid_before_execution(self):
        current=[0,1,1,0,0,0,1]*2
        self.assertEqual(validate_action({'type':'hold','steps':60},current)['targets'],current)
        for values in [current[:-1],[float('nan')]+current[1:],current[:6]+[-.04]+current[7:]]:
            with self.assertRaises(ValueError):validate_action({'type':'joint_targets','targets':values,'steps':5},current)
        for steps in [True,0,61]:
            with self.assertRaises(ValueError):validate_action({'type':'hold','steps':steps},current)

    def test_reusing_an_output_directory_cannot_replay_stale_actions(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'episode';prepare_output(out)
            (out/'action-000.json').write_text('{}')
            with self.assertRaises(FileExistsError):prepare_output(out)


class StopTests(unittest.TestCase):
    def test_stop_executes_the_remaining_physical_window(self):
        current=[0,1,1,0,0,0,1]*2
        command=validate_action({'type':'stop'},current,remaining=241)
        self.assertEqual(command['steps'],241)
        self.assertEqual(command['targets'],current)


if __name__ == '__main__':
    unittest.main()
