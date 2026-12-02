# SPDX-License-Identifier: GPL-3.0-only
"""GPU qualification gate: does the contact sensor see a known arm-prop contact?

Drives the IF21 go reference until the right gripper has closed on block A, slid
it out from under bar B and lifted it. Passing requires right-arm contact with A during the grasp, and no
arm contact with B (which the reference never touches). Run before qualifying runs.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
p.add_argument('--robot-usd', type=Path, required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.enable_cameras = True
app = AppLauncher(a).app
from bench.arena_runtime import ArenaRuntime
from bench.monitor import HORIZON
from bench.reference import ReferenceController

rt = ArenaRuntime('IF21', a.output, a.robot_usd, a.device, app, 'control', HORIZON)
report = {'steps': 0, 'A_right_contact_steps': 0, 'B_contact_steps': 0, 'pairs': []}
rt.reset(); ref = ReferenceController(rt)
lift = next(i for i, w in enumerate(ref.plan) if w['frame'] == 'body' and w['pos'][2] > .86)
for _ in range(200):  # approach, descend, close, wiggle, slide steps, lift (with any corrections)
    if ref.index > lift:
        break
    cmd = ref.act(rt.joints())
    for _ in range(cmd['steps']):
        rt.step(cmd['targets']); report['steps'] += 1
        report['A_right_contact_steps'] += ('/World/Props/block_A', '/World/RightArm/arm') in rt.contact_pairs
        report['B_contact_steps'] += any(p[0] == '/World/Props/block_B' for p in rt.contact_pairs)
        for pair in rt.contact_pairs:
            if list(pair) not in report['pairs']: report['pairs'].append(list(pair))
report['block_A_z'] = rt.body_states()['block_A']['pos'][2]
report['passed'] = report['A_right_contact_steps'] >= 30 and report['B_contact_steps'] == 0 and report['block_A_z'] > .86
(a.output / 'contact-diag.json').write_text(json.dumps(report, indent=2))
print('CONTACT_DIAG', json.dumps(report))
rt.close(); app.close()
