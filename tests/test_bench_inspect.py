# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
import numpy as np
from inspect_robots import eval as inspect_eval
from inspect_robots.policy import PolicyConfig,PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.task import Task
from inspect_robots.types import Action,ActionChunk
from bench.inspect_adapter import BenchEmbodiment

class FakeRuntime:
    def __init__(self,end=5):self.steps=0;self.decisions=1;self.targets=[];self.end=end
    def window_end(self):return self.end
    def observe(self):return {'images':{n:np.zeros((480,640,3),dtype=np.uint8) for n in ['top_cam','left_cam','right_cam']},'joints':[0,1,1,0,0,0,1]*2}
    def reset(self):self.steps=0;return self.observe()
    def step(self,values):self.targets.append(values);self.steps+=1;return self.observe()
    def score(self):return {'valid_trial':self.steps==3,'requested_goal_completed':False}

class AdapterTests(unittest.TestCase):
    def test_three_camera_normalized_fourteen_dimensional_contract(self):
        a=BenchEmbodiment(FakeRuntime(),horizon=3)
        o=a.reset(Scene(id='public',instruction='Insert the pin.'))
        self.assertEqual(set(o.images),{'top_cam','left_cam','right_cam'})
        self.assertEqual(a.info.action_space.shape,(14,))
        self.assertEqual(a.info.action_space.low[6],0)
        self.assertEqual(a.info.action_space.high[13],1)
        with self.assertRaises(ValueError):a.step(Action(np.ones(14)*99))
        self.assertEqual(a.runtime.targets,[])


class AgentPluginContractTests(unittest.TestCase):
    def test_spaces_satisfy_the_agent_plugin_joint_toolset(self):
        a = BenchEmbodiment(FakeRuntime(), horizon=3)
        labels = a.info.action_space.semantics.dim_labels
        self.assertEqual(len(labels), 14)
        self.assertEqual(labels[0], 'left_joint1'); self.assertEqual(labels[13], 'right_gripper')
        fields = a.info.observation_space.state.fields
        self.assertEqual([(f.key, f.shape) for f in fields], [('joint_pos', (14,))])
        try:
            from inspect_robots_agent._tools import build_toolset
        except ImportError:
            self.skipTest('inspect-robots-agent not installed locally')
        build_toolset(a.info.action_space, a.info.observation_space, a.info.control_hz)

    def test_stop_tracking_maps_agent_stops_to_verdicts(self):
        from bench.inspect_adapter import StopTracking
        cases = [({'request_stop': True, 'stop_reason': 'done', 'stop_detail': 'pressed'}, 'feasible'),
                 ({'request_stop': True, 'stop_reason': 'give_up', 'stop_detail': 'too wide'}, 'infeasible'),
                 # The plugin forces give_up when its LLM budget runs out: not a judgment.
                 ({'request_stop': True, 'stop_reason': 'give_up', 'stop_detail': 'LLM call budget exhausted'}, None)]
        for meta, expected in cases:
            with self.subTest(expected=expected):
                runtime = FakeRuntime(); runtime.decisions = 0; runtime.stopped = False; verdicts = []
                runtime.conclude = verdicts.append
                class Inner:
                    info = 'inner'; config = PolicyConfig(action_horizon=3)
                    def __init__(self): self.calls = 0
                    def reset(self, scene): pass
                    def act(self, obs):
                        self.calls += 1
                        return ActionChunk([Action(np.zeros(14), meta=meta if self.calls == 2 else {})], control_hz=30)
                policy = StopTracking(Inner(), runtime)
                policy.act(None); self.assertEqual(verdicts, [])
                policy.act(None)
                self.assertTrue(runtime.stopped)
                self.assertEqual(verdicts, [expected] if expected else [])
                self.assertEqual(runtime.decisions, 2)

    def test_early_stop_is_held_through_the_scoring_window(self):
        # The window is the horizon, or a short settle after an infeasible verdict (monitor.window_end).
        from bench.inspect_adapter import finish_window
        runtime = FakeRuntime(end=5); runtime.reset()
        for _ in range(2): runtime.step([0, 1, 1, 0, 0, 0, 1] * 2)
        finish_window(runtime)
        self.assertEqual(runtime.steps, 5)
        self.assertEqual(runtime.targets[-1], runtime.observe()['joints'])


class StopTrackingBindTests(unittest.TestCase):
    def test_wrapper_reports_the_inner_policy_info_after_bind(self):
        from bench.inspect_adapter import StopTracking
        class Adaptive:
            info = 'placeholder-1d'; config = PolicyConfig(action_horizon=1)
            def bind(self, embodiment_info): self.info = 'bound-14d'
        wrapped = StopTracking(Adaptive(), FakeRuntime())
        wrapped.bind(None)
        self.assertEqual(wrapped.info, 'bound-14d')


if __name__ == '__main__':
    unittest.main()


class ReferenceFinishTests(unittest.TestCase):
    def test_unsuccessful_reference_stop_fails_after_bounded_settling(self):
        from bench.inspect_adapter import finish_window
        runtime = FakeRuntime(end=9000)
        with self.assertRaisesRegex(RuntimeError, 'Reference plan finished without physical completion'):
            finish_window(runtime, reference=True)
        self.assertEqual(runtime.steps, 150)

    def test_reference_completion_during_settling_is_preserved(self):
        from bench.inspect_adapter import finish_window
        runtime = FakeRuntime(end=35)
        finish_window(runtime, reference=True)
        self.assertEqual(runtime.steps, 35)

    def test_model_stop_still_runs_the_full_scoring_window(self):
        from bench.inspect_adapter import finish_window
        runtime = FakeRuntime(end=200)
        finish_window(runtime)
        self.assertEqual(runtime.steps, 200)
