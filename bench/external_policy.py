# SPDX-License-Identifier: GPL-3.0-only
"""Public file-bridge contract for an external policy; no task-specific knowledge."""
import numpy as np

DIMENSIONS = ('x','y','z','roll','pitch','yaw','gripper')
MAX_STEP = np.array(([.001]*3+[.01]*3+[.02])*2)


def command_plan(command, current, *, gripper_targets=None):
    if not isinstance(command,dict):raise ValueError('Command must be an object')
    kind=command.get('type')
    if kind in ('done','give_up'):return None
    if kind not in ('move','hold'):raise ValueError('Use move, hold, done or give_up')
    steps=command.get('steps',1 if kind=='move' else 30)
    if type(steps) is not int or not 1<=steps<=600:raise ValueError('steps must be 1..600')
    current=np.asarray(current,dtype=float).copy();goal=current.copy();changed=False
    if gripper_targets is not None:
        for i,side in enumerate(('left','right')):
            prior=float(gripper_targets[i]);dims=command.get(side,{}) if kind=='move' else {}
            if not isinstance(dims,dict):raise ValueError('Unknown arm dimensions')
            desired=dims.get('gripper',prior)
            # A blocked jaw's measured aperture is not its motor target. Preserve closing
            # force when that target is unchanged, including explicit repeated close commands.
            if desired==prior:current[7*i+6]=goal[7*i+6]=prior
    if kind=='move':
        for i,side in enumerate(('left','right')):
            dims=command.get(side,{})
            if not isinstance(dims,dict) or set(dims)-set(DIMENSIONS):raise ValueError('Unknown arm dimensions')
            for dim,value in dims.items():
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
                    raise ValueError('Targets must be finite numbers')
                goal[7*i+DIMENSIONS.index(dim)]=value;changed=True
        if not changed:raise ValueError('move requires left or right dimensions')
    n=max(steps,int(np.ceil(np.max(np.abs(goal-current)/MAX_STEP))))
    if n>600:raise ValueError('Split this move into smaller motions')
    return np.linspace(current,goal,n+1)[1:]


def public_observation(obs,*,sequence,steps,error,terminal):
    return dict(sequence=sequence,instruction=obs.instruction,
                state={k:np.asarray(obs.state[k]).tolist() for k in ('joint_pos','eef_state','downward_rotation')},
                physics_steps=steps,elapsed_sim_seconds=steps/30,
                remaining_sim_seconds=max(0.,300-steps/30),error=error,terminal=terminal)
