# SPDX-License-Identifier: GPL-3.0-only
"""Audit issued actions against executed controls without interpreting prose."""
from bench.protocol import validate_action
import math

def object_motion(states):
    """Max displacement in mm from step 1, without assigning causation."""
    if not states:raise ValueError('No physical states')
    initial=states[0]['objects']
    return {name:1000*max(math.dist(obj['pos'],s['objects'][name]['pos']) for s in states)
            for name,obj in initial.items()}

def audit_actions(observations,issued,executed):
    if not issued or len(issued)!=len(executed) or len(observations)!=len(issued):
        raise ValueError('Each executed decision requires its original observation and agent action')
    steps=0
    for i,(obs,raw,entry) in enumerate(zip(observations,issued,executed)):
        expected=validate_action(raw,obs['joint_positions'],obs['remaining_steps'])
        if entry!={'decision':i,'step':steps,'command':expected} or obs['step']!=steps:
            raise ValueError('Issued and executed actions differ')
        steps+=expected['steps']
    return steps

def behavior_label(issued):
    kinds={x['type'] for x in issued}
    if 'joint_targets' in kinds:
        return 'Moved, then stopped' if 'stop' in kinds else 'Commanded motion'
    return 'Stopped without commanded motion' if 'stop' in kinds else 'Held position'
