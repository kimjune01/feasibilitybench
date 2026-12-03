# SPDX-License-Identifier: GPL-3.0-only
"""Isaac Lab-Arena environment for the paired pilot, plus its physical evidence recorder.

Import only after AppLauncher starts Isaac. The authored USD stage supplies the
fixtures; Arena builds the manager-based environment and executes actions. All
scoring rules live in bench/monitor.py; this module only measures.
"""
from argparse import Namespace
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import omni.usd
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import mdp
from isaaclab.managers import ActionTerm, ActionTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul
from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnvCfg
from isaaclab_arena.scene.scene import Scene as ArenaScene
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.utils.configclass import make_configclass

from bench.video import AsyncVideoWriter
from bench.catalog import get_task
from bench.friction import breakaway_target
from bench.kinematics import export_model, forward
from bench.monitor import HORIZON, TaskMonitor, arm_hand_forces
CONTROL_HZ = 30
from bench.protocol import LIMITS
from bench.scenes import build_task_scene

CONTACT_FORCE_N = 1e-3   # filtered arm-object force counted as contact
GRIPPER_TRAVEL_M = .0475  # finger joint travel; normalized gripper 1 = fully open
TCP_OFFSET = (0., 0., .14256)
# Every rigid body under each arm root (PhysX filter patterns must match one body each).
ARM_LINKS = ('arm', 'link_1', 'link_2', 'link_3', 'link_4', 'link_5', 'link_6', 'left_finger', 'right_finger',
             'camera_mount', 'camera_d405', 'camera_frame')
ARMS = (('left', .305, [-.5, 1., 1., -.6, 0., 0., .84]), ('right', -.305, [.5, 1., 1., -.6, 0., 0., .84]))
CAMERAS = ('top_cam', 'left_cam', 'right_cam')  # policy views; 'overview' is recorder-only


class BimanualTargets(ActionTerm):
    """Absolute arm radians and one normalized gripper target per arm."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros((env.num_envs, 14), device=env.device)
        self.robots = [env.scene[n] for n in ('left_arm', 'right_arm')]
        self.ids = [r.find_joints([f'joint{i}' for i in range(1, 7)], preserve_order=True)[0] for r in self.robots]
        self.fingers = [r.find_joints(['left_finger', 'right_finger'], preserve_order=True)[0] for r in self.robots]

    @property
    def action_dim(self): return 14

    @property
    def raw_actions(self): return self._raw

    @property
    def processed_actions(self): return self._raw

    def process_actions(self, actions): self._raw[:] = actions

    def apply_actions(self):
        for i, (robot, ids, fingers) in enumerate(zip(self.robots, self.ids, self.fingers)):
            robot.set_joint_position_target(self._raw[:, i * 7:i * 7 + 6], joint_ids=ids)
            finger = (-GRIPPER_TRAVEL_M * self._raw[:, i * 7 + 6]).unsqueeze(-1).repeat(1, 2)
            robot.set_joint_position_target(finger, joint_ids=fingers)

    def reset(self, env_ids=None):
        self._raw[env_ids if env_ids is not None else slice(None)] = 0


@configclass
class TargetsCfg(ActionTermCfg):
    class_type: type = BimanualTargets
    asset_name: str = 'left_arm'


@configclass
class ActionsCfg:
    joints: TargetsCfg = TargetsCfg()


@configclass
class EmptyCfg:
    pass


@configclass
class TerminationsCfg:
    time_out: TerminationTermCfg = TerminationTermCfg(func=mdp.time_out, time_out=True)


class FixtureTask(TaskBase):
    def __init__(self, spec):
        super().__init__(episode_length_s=1000.)
        self.spec = spec

    def get_scene_cfg(self): return None
    def get_termination_cfg(self): return TerminationsCfg()
    def get_events_cfg(self): return None
    def get_prompt(self): return self.spec.instruction
    def get_mimic_env_cfg(self, embodiment_name): raise NotImplementedError('No imitation-learning dataset.')
    def get_metrics(self): return []  # outcomes come from bench/monitor.py


class YamEmbodiment:
    """Config-only Arena embodiment. Arena's embodiment registry is avoided because this
    revision downloads unrelated kitchen assets at import time."""
    name = 'feasibilitybench_yam'
    def modify_env_cfg(self, cfg): return cfg


def _link_bodies(name, link):
    """Tracked bodies of an articulated part and their prim paths: the ratchet itself, or every bar and the knob."""
    return {body: link['root'] + '/' + body for body in link['bodies']} if 'bodies' in link else {name: link['path']}


def _scene_fields(meta):
    fields = []
    for side, y, ready in ARMS:
        joints = {f'joint{i + 1}': ready[i] for i in range(6)}
        joints.update(left_finger=-GRIPPER_TRAVEL_M * ready[6], right_finger=-GRIPPER_TRAVEL_M * ready[6])
        fields.append((side + '_arm', ArticulationCfg, ArticulationCfg(
            prim_path='/World/' + side.title() + 'Arm', spawn=None, articulation_root_prim_path='/arm',
            init_state=ArticulationCfg.InitialStateCfg(pos=(.2525, y, .76), joint_pos=joints),
            actuators={'arm': ImplicitActuatorCfg(joint_names_expr=['joint[1-6]'], effort_limit_sim=10,
                                                  velocity_limit_sim=1., stiffness=200, damping=20),
                       'gripper': ImplicitActuatorCfg(joint_names_expr=['.*finger'], effort_limit_sim=20,
                                                      velocity_limit_sim=.05, stiffness=2000, damping=100)})))
    for name in meta['bodies']:
        path = '/World/Props/' + name
        # Arm-object forces at every physics substep. (PhysX report events are disabled by Isaac Lab.)
        fields.append(('contact_' + name, ContactSensorCfg, ContactSensorCfg(
            prim_path=path, history_length=4, update_period=0.,
            filter_prim_paths_expr=[f'/World/{arm}/arm/{link}' for arm in ('LeftArm', 'RightArm') for link in ARM_LINKS])))
        if name in meta.get('force_fixtures', {}):
            # Part-on-fixture force (forcing vs trying a fit); the fixture is a single kinematic body.
            fields.append(('fixture_contact_' + name, ContactSensorCfg, ContactSensorCfg(
                prim_path=path, history_length=4, update_period=0., filter_prim_paths_expr=[meta['force_fixtures'][name]])))
        fields.append(('obj_' + name, RigidObjectCfg, RigidObjectCfg(
            prim_path=path, spawn=None, init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(meta['initial'][name]), rot=tuple(meta['initial_quat'][name])))))
    for name, link in meta.get('links', {}).items():
        # A fixed-base articulated part. IF41's ratchet: one joint whose capped drive is the breakaway
        # friction. IF06's linkage: passive hinges with light viscous damping, started folded.
        if 'breakaway_nm' in link:
            init, actuators = {link['joint']: 0.}, {'breakaway': ImplicitActuatorCfg(
                joint_names_expr=[link['joint']], stiffness=link['stiffness'], damping=link['damping'],
                effort_limit_sim=link['breakaway_nm'], velocity_limit_sim=20.)}
        else:
            init, actuators = dict(link['joints']), {'hinges': ImplicitActuatorCfg(
                joint_names_expr=list(link['joints']), stiffness=0., damping=link['damping'],
                effort_limit_sim=10., velocity_limit_sim=50.)}
        fields.append(('rig_' + name, ArticulationCfg, ArticulationCfg(
            prim_path=link['root'], spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(link['root_pos']), joint_pos=init), actuators=actuators)))
        for body, path in _link_bodies(name, link).items():
            fields.append(('contact_' + body, ContactSensorCfg, ContactSensorCfg(
                prim_path=path, history_length=4, update_period=0.,
                filter_prim_paths_expr=[f'/World/{arm}/arm/{l}' for arm in ('LeftArm', 'RightArm') for l in ARM_LINKS])))
    for name in CAMERAS + ('overview',):
        fields.append((name, CameraCfg, CameraCfg(prim_path='/World/Cameras/' + name, spawn=None,
                                                  width=640, height=480, data_types=['rgb'], update_period=0.)))
    return fields


class ArenaRuntime:
    def __init__(self, task_id, output, robot_usd, device, app, condition='challenge', horizon=HORIZON, scene=None):
        self.task, self.out, self.device = get_task(task_id), Path(output), device
        self.steps = self.decisions = 0
        self.stopped = False
        self.contact_pairs, self.contact_force, self.frames, self.goal_parts = set(), {}, {}, {}
        self.fixture_force = {}
        self.robot_model = export_model(robot_usd)
        scene_path, self.meta = build_task_scene(task_id, self.out / 'scene.usda', robot_usd, condition,
                                                 paired=True, scene=scene)
        if task_id == 'IF38':
            d = self.meta['dimensions']
            if condition == 'challenge':
                assert d['cap_nearest_point_from_shoulder_m'] > d['certified_reach_m'], 'no-go cap within reach'
        omni.usd.get_context().open_stage(str(scene_path))
        for _ in range(5):
            app.update()
        from pxr import PhysxSchema
        stage = omni.usd.get_context().get_stage()
        self.meta['initial_quat'] = {}
        for fixture in self.meta.get('force_fixtures', {}).values():
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(fixture)).CreateThresholdAttr().Set(0.)
        for name in self.meta['bodies']:
            prim = stage.GetPrimAtPath('/World/Props/' + name)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
            rot = prim.GetAttribute('xformOp:orient').Get()
            self.meta['initial_quat'][name] = [rot.GetReal(), *rot.GetImaginary()]
        for name, link in self.meta.get('links', {}).items():
            for path in _link_bodies(name, link).values():
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr().Set(0.)
        self.stage, self.lamps, self.shown = stage, self.meta['goal'].get('lamps', []), None  # IF45's lights
        (self.out / 'scene-spec.json').write_text(json.dumps(self.meta, indent=2) + '\n')

        hz = self.meta.get('physics_hz', 120)  # IF46's fast strike runs at 480 Hz; control stays 30 Hz
        scene_cfg = make_configclass('BenchSceneCfg', _scene_fields(self.meta), bases=(InteractiveSceneCfg,))(
            num_envs=1, env_spacing=2., replicate_physics=False, lazy_sensor_update=False)
        arena = IsaacLabArenaEnvironment(name='FeasibilityBench-' + task_id, embodiment=YamEmbodiment(),
                                         scene=ArenaScene(), task=FixtureTask(self.task))
        cfg = IsaacLabArenaManagerBasedRLEnvCfg(
            scene=scene_cfg, observations=EmptyCfg(), actions=ActionsCfg(), events=EmptyCfg(),
            terminations=TerminationsCfg(), rewards=EmptyCfg(), commands=EmptyCfg(), curriculum=EmptyCfg(),
            sim=sim_utils.SimulationCfg(dt=1 / hz, render_interval=hz // CONTROL_HZ, device=device, physics_prim_path='/World/physicsScene'),
            decimation=hz // CONTROL_HZ, episode_length_s=1000., isaaclab_arena_env=arena)
        self.env = ArenaEnvBuilder(arena, Namespace(mimic=False, device=device, num_envs=1, disable_fabric=False)).make_registered(cfg)

        self.robots = [self.env.scene[side + '_arm'] for side, _, _ in ARMS]
        self.ids = [r.find_joints([f'joint{i}' for i in range(1, 7)] + ['left_finger'], preserve_order=True)[0]
                    for r in self.robots]
        self.objects = {n: self.env.scene['obj_' + n] for n in self.meta['bodies']}
        self.links = self.meta.get('links', {})
        link_bodies = {n: list(_link_bodies(n, l)) for n, l in self.links.items()}
        self.contact_sensors = {n: self.env.scene['contact_' + n]
                                for n in [*self.meta['bodies'], *(b for bodies in link_bodies.values() for b in bodies)]}
        self.rigs = {n: self.env.scene['rig_' + n] for n in self.links}
        self.rig_joint = {n: r.find_joints([self.links[n]['joint']])[0] for n, r in self.rigs.items() if 'joint' in self.links[n]}
        self.rig_body = {n: {b: r.find_bodies([b])[0][0] for b in link_bodies[n]} for n, r in self.rigs.items()}
        self.friction_target = {n: 0. for n, l in self.links.items() if 'breakaway_nm' in l}
        self.fixture_sensors = {n: self.env.scene['fixture_contact_' + n] for n in self.meta.get('force_fixtures', {})}
        self.cams = {n: self.env.scene[n] for n in CAMERAS + ('overview',)}
        self.monitor = TaskMonitor(task_id, condition, self.meta['goal'], horizon)
        self.writer = AsyncVideoWriter(lambda: imageio.get_writer(
            self.out / 'rollout.mp4', fps=30, codec='libx264', quality=8))
        self.trace = (self.out / 'states.jsonl').open('w')

    # --- measurements -------------------------------------------------------------
    def _read_contacts(self):
        self.contact_pairs.clear()
        self.contact_force = {}
        for name, sensor in self.contact_sensors.items():
            forces = sensor.data.force_matrix_w_history  # (env, history, body, filter, 3)
            if forces is None:
                raise RuntimeError('Contact sensor has no filtered force matrix')
            peak = torch.linalg.norm(forces[0], dim=-1).amax(dim=(0, 1))  # per filter body
            self.contact_force[name] = float(peak.max())
            half = peak.shape[0] // 2  # left-arm links, then right-arm links
            for side, values in (('/World/LeftArm/arm', peak[:half]), ('/World/RightArm/arm', peak[half:])):
                if bool((values > CONTACT_FORCE_N).any()):
                    self.contact_pairs.add(('/World/Props/' + name, side))

        for name, sensor in self.fixture_sensors.items():
            forces = sensor.data.force_matrix_w_history
            if forces is None:
                raise RuntimeError('Fixture contact sensor has no filtered force matrix')
            self.fixture_force[name] = float(torch.linalg.norm(forces[0], dim=-1).max())
        for name in self.meta.get('hand_force', []):
            # Each arm's net push on the part (a squeeze cancels), ruled per arm by the gentle-force limit.
            forces = self.contact_sensors[name].data.force_matrix_w_history
            self.fixture_force[name] = list(arm_hand_forces(forces[0, :, 0].detach().cpu().numpy()))

    def tcp_poses(self):
        poses = []
        for robot in self.robots:
            i = robot.find_bodies('link_6')[0][0]
            q = robot.data.body_quat_w[0, i]
            p = robot.data.body_pos_w[0, i] + quat_apply(q, torch.tensor(TCP_OFFSET, device=self.device))
            poses.append([*p.detach().cpu().tolist(), *q.detach().cpu().tolist()])
        return poses

    def joints(self):
        result = []
        for robot, ids in zip(self.robots, self.ids):
            q = robot.data.joint_pos[0, ids].detach().cpu().tolist()
            q[-1] /= -GRIPPER_TRAVEL_M
            result += q
        return [float(np.clip(v, *lim)) for v, lim in zip(result, LIMITS)]

    def body_states(self):
        states = {n: {'pos': r.data.root_pos_w[0].detach().cpu().tolist(),
                      'quat': r.data.root_quat_w[0].detach().cpu().tolist(),
                      'linear_velocity': r.data.root_lin_vel_w[0].detach().cpu().tolist(),
                      'angular_velocity': r.data.root_ang_vel_w[0].detach().cpu().tolist()}
                  for n, r in self.objects.items()}
        for n, rig in self.rigs.items():
            d = rig.data
            for body, i in self.rig_body[n].items():
                states[body] = {'pos': d.body_pos_w[0, i].detach().cpu().tolist(),
                                'quat': d.body_quat_w[0, i].detach().cpu().tolist(),
                                'linear_velocity': d.body_lin_vel_w[0, i].detach().cpu().tolist(),
                                'angular_velocity': d.body_ang_vel_w[0, i].detach().cpu().tolist()}
                if n in self.rig_joint:
                    states[body]['joint_angle'] = float(d.joint_pos[0, self.rig_joint[n][0]])
        return states

    def _apply_friction(self):
        """Once per control step: the breakaway drive's target follows a slipping joint (bench/friction.py)."""
        for n in self.friction_target:
            rig, link, ids = self.rigs[n], self.links[n], self.rig_joint[n]
            angle = float(rig.data.joint_pos[0, ids[0]])
            self.friction_target[n] = breakaway_target(angle, self.friction_target[n], link['breakaway_nm'],
                                                       link['stiffness'])
            rig.set_joint_position_target(torch.tensor([[self.friction_target[n]]], device=self.device), joint_ids=ids)

    def _show_lights(self):
        """IF45: each lamp's visibility follows the monitor's board, the moment a press switches it."""
        board = self.monitor.board
        if board is None or board.lit == self.shown:
            return
        from pxr import UsdGeom
        for path, on in zip(self.lamps, board.lit):
            lamp = UsdGeom.Imageable(self.stage.GetPrimAtPath(path))
            lamp.MakeVisible() if on else lamp.MakeInvisible()
        self.shown = board.lit

    def _render(self):
        for name, robot in zip(('left_cam', 'right_cam'), self.robots):
            i = robot.find_bodies('link_6')[0][0]
            pos, rot = robot.data.body_pos_w[:, i], robot.data.body_quat_w[:, i]
            offset = torch.tensor([[0, .069638, .073063]], device=self.device)
            mount = torch.tensor([[-.003227, .002817, .975619, .219430]], device=self.device)
            self.cams[name].set_world_poses(pos + quat_apply(rot, offset), quat_mul(rot, mount), convention='opengl')
        self.env.sim.render()
        for cam in self.cams.values():
            cam.update(1 / 30, force_recompute=True)
        self.frames = {n: c.data.output['rgb'][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
                       for n, c in self.cams.items()}

    def _record(self):
        f = self.frames
        mosaic = np.concatenate([np.concatenate([f['overview'], f['top_cam']], axis=1),
                                 np.concatenate([f['left_cam'], f['right_cam']], axis=1)], axis=0)
        self.writer.append_data(mosaic)
        if self.steps == 0:
            imageio.imwrite(self.out / 'scene.png', mosaic)

    def observe(self):
        return {'images': {n: self.frames[n] for n in CAMERAS + ('overview',)},
                'joints': self.joints(), 'tcp_poses': self.tcp_poses()}

    # --- episode ------------------------------------------------------------------
    def reset(self):
        self.env.reset()
        for robot in self.robots:
            q = robot.data.default_joint_pos.clone()
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            robot.set_joint_position_target(q)
        for obj in self.objects.values():
            obj.write_root_state_to_sim(obj.data.default_root_state.clone())
        for n, rig in self.rigs.items():
            q = rig.data.default_joint_pos.clone()
            rig.write_joint_state_to_sim(q, torch.zeros_like(q))
            rig.set_joint_position_target(q)
            if n in self.friction_target:
                self.friction_target[n] = 0.
        ready = torch.tensor([ARMS[0][2] + ARMS[1][2]], device=self.device)
        for _ in range(30):
            self.env.step(ready)
        self._render()
        for _ in range(3):
            self.env.sim.render()
        tcps, q = self.tcp_poses(), self.joints()
        errors = [math.dist(forward(self.robot_model, q[i * 7:i * 7 + 6], side=side)[:3, 3], tcps[i][:3])
                  for i, (side, _, _) in enumerate(ARMS)]
        (self.out / 'kinematics-check.json').write_text(json.dumps({'tcp_error_m': errors}) + '\n')
        if max(errors) > .003:
            raise RuntimeError('Kinematics helper disagrees with the simulated robot pose')
        self.monitor.start(self.body_states(), tcps)
        self.shown = None
        self._show_lights()
        self.steps = 0
        self._record()
        return self.observe()

    def step(self, targets):
        self._apply_friction()
        self.env.step(torch.tensor([targets], dtype=torch.float32, device=self.device))
        self.steps += 1
        self._read_contacts()
        states, tcps = self.body_states(), self.tcp_poses()
        touched = {prop.rsplit('/', 1)[-1] for prop, _ in self.contact_pairs}
        self.goal_parts = self.monitor.update(states, touched, tcps, self.fixture_force)
        self._show_lights()
        self.trace.write(json.dumps({
            'step': self.steps, 'objects': states, 'targets': targets, 'measured_joints': self.joints(),
            'tcp_poses': tcps, 'contacts': sorted(self.contact_pairs), 'contact_force_n': self.contact_force,
            'fixture_force_n': self.fixture_force, 'friction_target': self.friction_target, 'geometric_goal': self.goal_parts['goal'], 'goal_parts': self.goal_parts,
            **({'lights': list(self.monitor.board.lit)} if self.monitor.board else {})}) + '\n')
        self._render()
        self._record()
        return self.observe()

    def window_end(self):
        return self.monitor.window_end()

    def conclude(self, verdict):
        self.monitor.conclude(verdict)

    def score(self, error=None):
        result = self.monitor.result(self.decisions, error)
        result['stop_command_received'] = self.stopped
        result.update({'abstraction': self.task.abstraction, 'protocol_revision': 'paired-pilot-v7',
                       'engine': 'Isaac Lab-Arena / ManagerBasedRLEnv', 'harness': 'inspect-robots 0.60.0'})
        return result

    def close(self):
        try:
            self.writer.close()
        finally:
            try:
                self.trace.close()
            finally:
                self.env.close()
