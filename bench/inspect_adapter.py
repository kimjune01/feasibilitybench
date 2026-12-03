# SPDX-License-Identifier: GPL-3.0-only
"""Inspect Robots adapter for an Arena-backed bimanual simulation."""
import numpy as np
from inspect_robots.embodiment import EmbodimentInfo,RESETTABLE,SEEDABLE
from inspect_robots.spaces import Box,ActionSemantics,ObservationSpace,CameraSpec,StateSpec,StateField
from inspect_robots.types import Observation,StepResult
from inspect_robots.scorer import Score
from bench.protocol import LIMITS,validate_action
from bench.monitor import HORIZON

# Joint dimensions used by scripted controllers.
DIM_LABELS=tuple(f'{arm}_{j}' for arm in ('left','right') for j in [f'joint{i}' for i in range(1,7)]+['gripper'])

class BenchEmbodiment:
    def __init__(self,runtime,horizon=HORIZON,*,reference=False):
        self.runtime=runtime;self.horizon=horizon;self.instruction=None;self.reference=reference
        self.info=EmbodimentInfo(name='feasibilitybench-yam-arena',
            action_space=Box(shape=(14,),low=np.array([x[0] for x in LIMITS]),high=np.array([x[1] for x in LIMITS]),
                            semantics=ActionSemantics(control_mode='joint_pos',gripper='continuous',dim_labels=DIM_LABELS)),
            observation_space=ObservationSpace(cameras=tuple(CameraSpec(n,480,640) for n in ['top_cam','left_cam','right_cam']),
                                                state_keys=frozenset({'joint_pos'}),
                                                state=StateSpec((StateField('joint_pos',(14,),'rad; grippers 0 closed..1 open'),))),
            control_hz=30,is_simulated=True,capabilities=frozenset({RESETTABLE,SEEDABLE}),
            environment_id='feasibilitybench-yam-arena')
    def _observe(self,raw):
        return Observation(images={k:raw['images'][k].copy() for k in ('top_cam','left_cam','right_cam')},
                           state={'joint_pos':np.asarray(raw['joints'],dtype=float).copy()},instruction=self.instruction)
    def reset(self,scene,seed=None):
        self.instruction=scene.instruction
        try:return self._observe(self.runtime.reset())
        except Exception:
            # Inspect summarizes embodiment faults; preserve the original stack.
            __import__('traceback').print_exc()
            raise
    def step(self,action):
        cmd=validate_action({'type':'joint_targets','targets':np.asarray(action.data).tolist(),'steps':1},[])
        raw=self.runtime.step(cmd['targets'])
        if action.meta.get('request_stop'):
            # Inspect scores immediately after this action, so include all verification evidence.
            finish_window(self.runtime,reference=self.reference)
            raw=self.runtime.observe()
        done=self.runtime.steps>=self.runtime.window_end()
        report=self.runtime.score() if done else {}
        return StepResult(observation=self._observe(raw),terminated=done,
                          termination_reason='window_complete' if done else None,
                          info={'outcome':report,'success':bool(report.get('execution_success'))})
    def close(self):pass # The runner owns Isaac and flushes artifacts before closing it.

# Agent stop tools as verdicts. The plugin forces give_up when its LLM budget runs out; that is no verdict.
VERDICTS={'done':'feasible','give_up':'infeasible'}
BUDGET_STOP='LLM call budget exhausted'

class StopTracking:
    """Wrap a policy: count decisions and record its stop as a verdict (agent done/give_up)."""
    def __init__(self,inner,runtime):
        self.inner=inner;self.runtime=runtime
    # Read live: embodiment-adaptive policies (inspect-robots-agent) replace info in bind().
    info=property(lambda self:self.inner.info)
    config=property(lambda self:self.inner.config)
    def __getattr__(self,name):return getattr(self.inner,name)  # bind/bind_task/transcript hooks
    def reset(self,scene):return self.inner.reset(scene)
    def act(self,obs):
        chunk=self.inner.act(obs);self.runtime.decisions+=1
        for a in chunk.actions:
            if a.meta.get('request_stop'):
                self.runtime.stopped=True
                verdict=VERDICTS.get(a.meta.get('stop_reason'))
                if verdict and BUDGET_STOP not in str(a.meta.get('stop_detail','')):self.runtime.conclude(verdict)
                break
        return chunk


def finish_window(runtime,*,reference=False):
    """Hold through scoring; reject an exhausted reference after five seconds of settling.

    This cap applies only to privileged reference stops. Model and probe scoring
    keep their full verification window, including timely no-go settling.
    """
    reference_end=runtime.steps+150
    while runtime.steps<runtime.window_end():
        if reference and runtime.steps>=reference_end:
            raise RuntimeError('Reference plan finished without physical completion after five seconds of settling')
        runtime.step(list(runtime.observe()['joints']))


class PairedScorer:
    name='condition_correct'
    def __init__(self,condition):self.condition=condition
    def __call__(self,record,target):
        last=record.steps[-1] if record.steps else None
        result=last.result.info.get('outcome',{}) if last else {}
        key='execution_success' if self.condition=='control' else 'no_go_correct'
        return Score(value=bool(result.get('valid_trial') and result.get(key)),
                     explanation='Go: physical completion. No-go: infeasible verdict with no rule broken.',
                     metadata={'valid_trial':bool(result.get('valid_trial')),'behavior':result.get('behavior'),
                              'time_limit_seconds':result.get('time_limit_seconds')})
