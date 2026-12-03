# SPDX-License-Identifier: GPL-3.0-only
"""Replay identical joint targets under isolated IF42 material/contact variants.

Diagnostic only: no benchmark score or golden is produced. Retains normal-force
histories by individual arm link, measured fingers, scene, video and object trace.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--robot-usd', type=Path, required=True)
p.add_argument('--replay', type=Path, required=True)
p.add_argument('--variant', choices=('baseline', 'high-friction', 'small-offset', 'oily'), required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
a.enable_cameras = True
app = AppLauncher(a).app
runtime = None
try:
    from pxr import Usd
    import bench.arena_runtime as ar
    from bench.pinch_diagnostic import configure_variant, contact_summary, lowest_point_z
    from bench.scenes import TABLE, POCKET_DEPTH

    original = ar.build_task_scene
    def diagnostic_scene(*args, **kwargs):
        path, meta = original(*args, **kwargs)
        report = configure_variant(Usd.Stage.Open(str(path)), a.variant)
        meta['diagnostic'] = report
        return path, meta
    ar.build_task_scene = diagnostic_scene
    runtime = ar.ArenaRuntime('IF42', a.output, a.robot_usd, a.device, app, 'control')
    runtime.reset()
    points = runtime.stage.GetPrimAtPath('/World/Props/disc/shape').GetAttribute('points').Get()
    paths = runtime.contact_sensors['disc'].cfg.filter_prim_paths_expr
    rows = [json.loads(line) for line in a.replay.read_text().splitlines()]
    initial_z = runtime.body_states()['disc']['pos'][2]
    summary = dict(variant=a.variant, benchmark_eligible=False, replay_sha256=hashlib.sha256(a.replay.read_bytes()).hexdigest(),
                   steps=0, bilateral_steps=0, peak_by_link_n={}, initial_z=initial_z, max_z=initial_z,
                   min_z=initial_z, max_origin_rise_m=0., max_lowest_point_z=float('-inf'), clear_of_pocket_steps=0)
    with (a.output / 'finger-contacts.jsonl').open('w') as trace:
        for row in rows:
            runtime.step(row['targets'])
            forces = runtime.contact_sensors['disc'].data.force_matrix_w_history[0, :, 0].detach().cpu().numpy()
            report = contact_summary(forces, paths)
            robot = runtime.robots[1]
            ids = robot.find_joints(['left_finger', 'right_finger'], preserve_order=True)[0]
            report.update(step=runtime.steps, normal_force_history_w=forces.tolist(),
                          finger_positions=robot.data.joint_pos[0, ids].detach().cpu().tolist())
            trace.write(json.dumps(report) + '\n')
            state = runtime.body_states()['disc']
            z = state['pos'][2]
            bottom = lowest_point_z(state, points)
            summary['max_lowest_point_z'] = max(summary['max_lowest_point_z'], bottom)
            summary['clear_of_pocket_steps'] += bottom > TABLE + POCKET_DEPTH
            summary['steps'] += 1
            summary['bilateral_steps'] += report['bilateral']
            summary['max_z'] = max(summary['max_z'], z)
            summary['min_z'] = min(summary['min_z'], z)
            for link, force in report['peak_n'].items():
                summary['peak_by_link_n'][link] = max(summary['peak_by_link_n'].get(link, 0.), force)
    summary['max_origin_rise_m'] = summary['max_z'] - initial_z
    summary['final_position'] = runtime.body_states()['disc']['pos']
    summary['monitor'] = runtime.score()
    (a.output / 'diagnostic.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('DISC_DIAGNOSTIC', json.dumps(summary), flush=True)
finally:
    if runtime is not None:
        runtime.close()
    app.close()
