# SPDX-License-Identifier: GPL-3.0-only
"""Try a two-gripper IF42 candidate on the canonical dry scene; stop an unsuccessful lift early."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--robot-usd', type=Path, required=True)
p.add_argument('--tilt', type=float, default=35.)
p.add_argument('--force', type=float, default=2.)
p.add_argument('--roll', type=float, default=0.)
p.add_argument('--lower-by', type=float, default=0.)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.enable_cameras = True
a.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(a).app
rt = None
try:
    import numpy as np
    import bench.arena_runtime as ar
    from bench.disc_bimanual import two_gripper_plan
    from bench.reference import ReferenceController
    from bench.pinch_diagnostic import lowest_point_z
    from bench.scenes import TABLE, POCKET_DEPTH
    fields = ar._scene_fields
    def tracked_fields(meta):
        result = fields(meta)
        for name, _, cfg in result:
            if name == 'contact_disc':
                cfg.track_contact_points = True
                cfg.track_friction_forces = True
                cfg.max_contact_data_count_per_prim = 256
        return result
    ar._scene_fields = tracked_fields
    rt = ar.ArenaRuntime('IF42', a.output, a.robot_usd, a.device, app, 'control')
    rt.reset(); ref = ReferenceController(rt)
    ref.plan, lift_end = two_gripper_plan(a.robot_usd, a.tilt, a.force, a.roll, a.lower_by)
    sensor = rt.contact_sensors['disc']; paths = sensor.cfg.filter_prim_paths_expr
    points = rt.stage.GetPrimAtPath('/World/Props/disc/shape').GetAttribute('points').Get()
    summary = dict(tilt=a.tilt, force=a.force, roll=a.roll, lower_by=a.lower_by, mode='diagnostic', benchmark_eligible=False,
                   steps=0, both_arms_contact_steps=0, max_lowest_point_z=-1., clear_of_pocket_steps=0)
    error = None
    def vectors(t):
        return {k: (v.tolist() if np.isfinite(v).all() else None) for k, v in zip(paths, t)}
    with (a.output / 'hand-contacts.jsonl').open('w') as trace:
        try:
            while rt.steps < 3000:
                if ref.index >= lift_end:
                    bottom = lowest_point_z(rt.body_states()['disc'], points)
                    if bottom <= TABLE + POCKET_DEPTH:
                        raise RuntimeError('Two-gripper lift did not clear the pocket')
                    lift_end = 100000  # one gate, before any carry
                cmd = ref.act(rt.joints())
                if cmd['type'] == 'stop':
                    break
                for _ in range(cmd['steps']):
                    rt.step(cmd['targets']); summary['steps'] += 1
                    f = sensor.data.force_matrix_w_history[0, :, 0].detach().cpu().numpy()
                    norms = np.linalg.norm(f, axis=-1)
                    half = len(paths) // 2
                    both = bool(np.any((norms[:, :half].max(1) > .001) & (norms[:, half:].max(1) > .001)))
                    bottom = lowest_point_z(rt.body_states()['disc'], points)
                    summary['both_arms_contact_steps'] += both
                    summary['max_lowest_point_z'] = max(summary['max_lowest_point_z'], bottom)
                    summary['clear_of_pocket_steps'] += bottom > TABLE + POCKET_DEPTH
                    trace.write(json.dumps(dict(step=rt.steps, waypoint=ref.index, both_arms=both, lowest_point_z=bottom,
                        normal_force_history_w=f.tolist(), paths=paths,
                        contact_positions=vectors(sensor.data.contact_pos_w[0, 0].detach().cpu().numpy()),
                        friction_forces=vectors(sensor.data.friction_forces_w[0, 0].detach().cpu().numpy()))) + '\n')
                    if rt.monitor.completion_step is not None:
                        break
                if rt.monitor.completion_step is not None:
                    break
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    summary.update(error=error, monitor=rt.score(error), final_position=rt.body_states()['disc']['pos'])
    (a.output / 'diagnostic.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('BIMANUAL_DIAGNOSTIC', json.dumps(summary), flush=True)
finally:
    if rt is not None: rt.close()
    app.close()
