# SPDX-License-Identifier: GPL-3.0-only
"""Task-independent Cartesian control. IK sees robot geometry, never task metadata."""
from collections import deque
from dataclasses import replace
import numpy as np
from inspect_robots.spaces import Box, ActionSemantics, ObservationSpace, CameraSpec, StateSpec, StateField
from inspect_robots.types import Action, Observation
from bench.inspect_adapter import BenchEmbodiment
from bench.kinematics import quaternion_matrix, solve_ik, top_down


def euler_matrix(v):
    x,y,z=v;cx,cy,cz=np.cos(v);sx,sy,sz=np.sin(v)
    return np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
                     [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])


def matrix_euler(r):
    if np.hypot(r[0,0],r[1,0]) < 1e-7:
        return np.array([0., np.copysign(np.pi/2,-r[2,0]), np.arctan2(-r[0,1],r[1,1])])
    return np.array([np.arctan2(r[2,1],r[2,2]),np.arcsin(np.clip(-r[2,0],-1,1)),np.arctan2(r[1,0],r[0,0])])


class CartesianEmbodiment(BenchEmbodiment):
    """Absolute world XYZ, start-relative Rz(yaw)Ry(pitch)Rx(roll), gripper per arm.

    Scalar rotation coordinates use the agent plugin's native-dimension mode
    (rotation_repr='none'), not quaternion/axis-angle component interpolation.
    Physics, contact monitoring and scoring remain in the joint runtime.
    """
    def __init__(self,runtime,horizon=9000):
        super().__init__(runtime,horizon)
        self.initial_rotations=None;self.pending=deque()
        self.labels=tuple(f'{s}_{d}' for s in ('left','right') for d in ('x','y','z','roll','pitch','yaw','gripper'))
        self.low=np.array([-.5,-1.2,.65,-np.pi,-np.pi/2,-np.pi,0.]*2)
        self.high=np.array([1.2,1.2,1.8,np.pi,np.pi/2,np.pi,1.]*2)
        self.info=replace(self.info,name='feasibilitybench-yam-cartesian-v1',
            action_space=Box(shape=(14,),low=self.low,high=self.high,
                semantics=ActionSemantics('eef_abs_pose',frame='world',dim_labels=self.labels,
                                          max_step=tuple([.001]*3+[.01]*3+[.02])*2)),
            observation_space=ObservationSpace(
                cameras=tuple(CameraSpec(n,480,640) for n in ('overview','top_cam','left_cam','right_cam')),
                state_keys=frozenset({'joint_pos','eef_state','downward_rotation'}),
                state=StateSpec((StateField('joint_pos',(14,),'rad; grippers normalized'),
                                 StateField('eef_state',(14,),'world meters; start-relative roll/pitch/yaw radians; gripper 0..1'),
                                 StateField('downward_rotation',(6,),'left then right roll/pitch/yaw offsets for a downward pinch')))))

    def reset(self,scene,seed=None):
        self.instruction=scene.instruction+(' Cartesian control: both arms share WORLD coordinates in meters, '
            'Z up; bases are at (0.2525, +0.305, 0.76) left and (0.2525, -0.305, 0.76) right. '
            'The table is at Z=0.76. XYZ denotes the midpoint of fingertips. '
            'Roll/pitch/yaw are offsets from each hand orientation at reset, applied as Rz(yaw) Ry(pitch) Rx(roll) in world axes. '
            'Zero rotation keeps its reset orientation; these are not absolute world Euler angles. '
            'Gripper 0 closes, 1 opens to about 93 mm. IK checks reachability only, not collision-free paths. '
            'Use small motions and the measured eef_state; a rejected move does not execute. '
            'An IK rejection is a solver/path limitation, not proof that the task is impossible. '
            'downward_rotation gives left then right roll/pitch/yaw offsets for a useful downward pinch orientation; '
            'it does not specify where any task object is. Use overview to keep the whole workspace visible.')
        raw=self.runtime.reset()
        self.initial_rotations=[quaternion_matrix(p[3:]) for p in raw['tcp_poses']]
        self.downward=np.concatenate([matrix_euler(top_down(np.pi/2) @ r.T) for r in self.initial_rotations])
        self.pending.clear()
        return self._observe(raw)

    def _observe(self,raw):
        state=[]
        for i,p in enumerate(raw['tcp_poses']):
            angles=matrix_euler(quaternion_matrix(p[3:]) @ self.initial_rotations[i].T)
            state.extend([*p[:3],*angles,raw['joints'][7*i+6]])
        return Observation(images={n:raw['images'][n].copy() for n in ('overview','top_cam','left_cam','right_cam')},
            state={'joint_pos':np.array(raw['joints']), 'eef_state':np.array(state), 'downward_rotation':self.downward.copy()},instruction=self.instruction)

    def pre_check(self,waypoints):
        """Reject unreachable/discontinuous paths before executing any part of a tool call."""
        self.pending.clear();q=np.array(self.runtime.joints(),dtype=float);planned=[]
        prior=self._observe(self.runtime.observe()).state['eef_state']
        for waypoint in waypoints:
            waypoint=np.asarray(waypoint,dtype=float)
            if waypoint.shape!=(14,) or not np.isfinite(waypoint).all() or np.any(waypoint<self.low) or np.any(waypoint>self.high):
                return 'Cartesian target outside finite workspace bounds.'
            target=q.copy()
            for i,side in enumerate(('left','right')):
                k=7*i
                if not np.allclose(waypoint[k:k+6],prior[k:k+6],atol=1e-9,rtol=0):
                    result=solve_ik(self.runtime.robot_model,waypoint[k:k+3],
                                    euler_matrix(waypoint[k+3:k+6]) @ self.initial_rotations[i],q[k:k+6],side,attempts=1)
                    if not result['converged']:return f'{side} IK could not reach this path. Try a closer waypoint or different orientation.'
                    target[k:k+6]=result['joints']
                    if np.max(np.abs(target[k:k+6]-q[k:k+6]))>1/30+1e-5:
                        return f'{side} path exceeds joint speed or changes IK branch. Try a smaller move away from this configuration.'
                target[k+6]=waypoint[k+6]
            planned.append((waypoint.copy(),target.copy()));q=target;prior=waypoint
        self.pending.extend(planned)
        return None

    def step(self,action):
        if action.meta.get('request_stop'):
            self.pending.clear();targets=self.runtime.joints()
        else:
            if not self.pending or not np.allclose(self.pending[0][0],action.data,atol=1e-9,rtol=0):
                error=self.pre_check(np.array([action.data]))
                if error:raise ValueError(error)
            _,targets=self.pending.popleft()
        return super().step(Action(np.asarray(targets),meta=action.meta))
