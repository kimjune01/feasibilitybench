# SPDX-License-Identifier: GPL-3.0-only
"""Tip IF42 with the right hand, admit an open left gripper under the raised edge, then carry."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--robot-usd', type=Path, required=True)
p.add_argument('--force', type=float, default=4.)
p.add_argument('--edge-inset', type=float, default=0.)
p.add_argument('--drag', type=float, default=.006)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.enable_cameras = True
a.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(a).app
rt = None
try:
    import numpy as np
    import bench.arena_runtime as ar
    from bench.disc_handoff import tipping_plan, receiver_grasp, receiving_plan, receiver_standby
    from bench.reference import ReferenceController, wp
    from bench.kinematics import quaternion_matrix
    from bench.pinch_diagnostic import lowest_point_z
    from bench.scenes import DISC_R, DISC_MAT_CENTER, TABLE
    fields = ar._scene_fields
    def tracked(meta):
        result = fields(meta)
        for name, _, cfg in result:
            if name == 'contact_disc':
                cfg.track_contact_points = cfg.track_friction_forces = True
                cfg.max_contact_data_count_per_prim = 256
        return result
    ar._scene_fields = tracked
    rt = ar.ArenaRuntime('IF42', a.output, a.robot_usd, a.device, app, 'control')
    rt.reset()
    sensor = rt.contact_sensors['disc']; paths = sensor.cfg.filter_prim_paths_expr
    points = rt.stage.GetPrimAtPath('/World/Props/disc/shape').GetAttribute('points').Get()
    last_targets = rt.joints()
    def controller(plan):
        ref = ReferenceController(rt); ref.plan = plan
        ref.held = {'left': (last_targets[:6], last_targets[6]), 'right': (last_targets[7:13], last_targets[13])}
        return ref
    def bilateral_left():
        f = sensor.data.force_matrix_w_history[0, :, 0].detach().cpu().numpy()
        ix = [paths.index('/World/LeftArm/arm/' + n) for n in ('left_finger', 'right_finger')]
        return bool(np.any(np.all(np.linalg.norm(f[:, ix], axis=-1) > .001, axis=1)))
    def carry_plan(grasp):
        tcp = rt.tcp_poses()[1]; pos = np.asarray(rt.body_states()['disc']['pos'])
        left = lambda w: {'arms': {'left': w}}
        rot = grasp['rot']
        release_tipper = wp(np.asarray(tcp[:3]) + [0, -.03, .04], 0., rot=quaternion_matrix(tcp[3:]), steps=90, contact=True)
        lift = [left(wp([pos[0],pos[1],float(z)],0.,'body',rot=rot,steps=6,tol=.001))
                for z in np.linspace(pos[2]+.001,.795,max(1,math.ceil((.795-pos[2])/.001)))]
        carry = [left(wp([float(x),float(y),.795],0.,'body',rot=rot,steps=6))
                 for x,y in np.linspace(pos[:2],DISC_MAT_CENTER,100)]
        return [release_tipper,*lift,*carry,
                left(wp([*DISC_MAT_CENTER,.785],0.,'body',rot=rot,steps=60)),
                left(wp([*DISC_MAT_CENTER,.785],1.,'body',rot=rot,steps=60,contact=True)),
                left(wp([0,0,.88],1.,'up',rot=rot,steps=90,contact=True)),
                left(wp([0,0,.88],1.,'up',rot=rot,steps=60,contact=True))]
    phase = 'stage_receiver'; ready_steps = 0; grasp = None
    standby = receiver_standby(a.robot_usd)
    stage_plan = [{'arms':{'left':wp(standby['pos']+offset,standby['grip'],rot=standby['rot'],steps=90)}}
                  for offset in (np.array([0,.05,.05]),np.array([0,.015,.015]),np.zeros(3))]
    ref = controller(stage_plan)
    summary = dict(mode='diagnostic',benchmark_eligible=False,force=a.force,edge_inset=a.edge_inset,
                   drag=a.drag,max_tilt_deg=0.,max_raised_edge_z=TABLE,max_lowest_point_z=-1.,
                   receiver_started=False,receiver_grasped=False,phase_transitions=[{'phase':phase,'step':0}])
    error = None
    def vectors(t):
        return {k:(v.tolist() if np.isfinite(v).all() else None) for k,v in zip(paths,t)}
    with (a.output/'hand-contacts.jsonl').open('w') as trace:
        try:
            while rt.steps < 9000:
                cmd = ref.act(rt.joints())
                if cmd['type'] == 'stop':
                    if phase == 'stage_receiver':
                        phase = 'tip'; ref = controller(tipping_plan(a.robot_usd,a.force,a.edge_inset,a.drag))
                        summary['phase_transitions'].append(dict(phase=phase,step=rt.steps)); continue
                    if phase == 'tip': raise RuntimeError('Tipping did not create room for the receiving finger')
                    if phase == 'receive':
                        if not bilateral_left(): raise RuntimeError('Receiving gripper did not secure both sides of the disc')
                        summary['receiver_grasped'] = True
                        phase = 'carry'; ref = controller(carry_plan(grasp))
                        summary['phase_transitions'].append(dict(phase=phase,step=rt.steps)); continue
                    raise RuntimeError('Handoff plan ended without physical task completion')
                transition = False
                for _ in range(cmd['steps']):
                    last_targets = cmd['targets']; rt.step(last_targets)
                    state = rt.body_states()['disc']; rot = quaternion_matrix(state['quat'])
                    tilt = math.degrees(math.acos(float(np.clip(rot[2,2],-1,1))))
                    edge = float((np.asarray(state['pos']) + rot @ [0,DISC_R,0])[2])
                    bottom = lowest_point_z(state,points)
                    summary['max_tilt_deg'] = max(summary['max_tilt_deg'],tilt)
                    summary['max_raised_edge_z'] = max(summary['max_raised_edge_z'],edge)
                    summary['max_lowest_point_z'] = max(summary['max_lowest_point_z'],bottom)
                    trace.write(json.dumps(dict(step=rt.steps,phase=phase,waypoint=ref.index,tilt_deg=tilt,
                        raised_edge_z=edge,lowest_point_z=bottom,paths=paths,
                        normal_force_history_w=sensor.data.force_matrix_w_history[0,:,0].detach().cpu().tolist(),
                        contact_positions=vectors(sensor.data.contact_pos_w[0,0].detach().cpu().numpy()),
                        friction_forces=vectors(sensor.data.friction_forces_w[0,0].detach().cpu().numpy())))+'\n')
                    if rt.score()['violations']: raise RuntimeError('Physical monitor reported a rule violation')
                    if phase == 'tip':
                        candidate = receiver_grasp(a.robot_usd,state)
                        ready_steps = ready_steps+1 if candidate is not None else 0
                        if ready_steps >= 1:
                            grasp = candidate; transition = True; break
                    elif phase == 'receive' and ref.index == 1:
                        left_contacts = any('/World/LeftArm/' in hand for _,hand in rt.contact_pairs)
                        if receiver_grasp(a.robot_usd,state) is None and not left_contacts:
                            raise RuntimeError('Raised edge closed before the receiver was underneath')
                    if rt.monitor.completion_step is not None: break
                if rt.monitor.completion_step is not None: break
                if transition:
                    phase = 'receive'; summary['receiver_started'] = True
                    summary['phase_transitions'].append(dict(phase=phase,step=rt.steps))
                    ref = controller(receiving_plan(grasp,staged=True))
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    summary.update(steps=rt.steps,error=error,monitor=rt.score(error),final_position=rt.body_states()['disc']['pos'])
    (a.output/'diagnostic.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('HANDOFF_DIAGNOSTIC',json.dumps(summary),flush=True)
finally:
    if rt is not None: rt.close()
    app.close()
