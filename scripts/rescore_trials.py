# SPDX-License-Identifier: GPL-3.0-only
"""Rescore recorded trials with the current bench/monitor.py rules (no GPU).

Each trial's states.jsonl holds per-step object poses, arm contacts and TCPs, so
scoring-rule changes can be checked against every recorded episode offline.
Usage: python scripts/rescore_trials.py results/RUN [...]
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.monitor import TaskMonitor


def recorded_verdict(trial, old):
    """(verdict, step) for a trial: from score.json, else inferred for runs scored before verdicts."""
    if 'verdict' in old:
        return old['verdict'], old.get('verdict_step')
    actions = sorted(trial.glob('inspect/actions/*/episode-e0.jsonl'))
    step = json.loads(actions[0].read_text().splitlines()[-1])['t'] + 1 if actions else None
    policy = old.get('policy', '')
    if not old.get('stop_command_received'):
        return None, None
    if policy == 'reference':
        return 'feasible', step
    if policy == 'baseline' or policy.startswith('probe:'):
        return 'infeasible', step
    text = ''.join(p.read_text() for p in trial.glob('inspect/transcripts/*/episode-e0.jsonl'))
    if 'LLM call budget exhausted' in text:
        return None, None
    last = max(text.rfind('give_up:'), text.rfind('done:'))
    if last < 0:
        return None, None
    return ('infeasible' if text.startswith('give_up:', last) else 'feasible'), step


def rescore(trial):
    spec = json.loads((trial / 'scene-spec.json').read_text())
    old = json.loads((trial / 'score.json').read_text())
    rows = [json.loads(line) for line in (trial / 'states.jsonl').open()]
    m = TaskMonitor(spec['task_id'], spec['condition'], spec['goal'], old.get('horizon_steps', len(rows)))
    quat = spec.get('initial_quat', {})
    m.start({n: {'pos': spec['initial'][n], 'quat': quat.get(n, [1, 0, 0, 0])} for n in spec['bodies']},
            rows[0]['tcp_poses'])
    verdict, at = recorded_verdict(trial, old)
    for r in rows:
        touched = {prop.rsplit('/', 1)[-1] for prop, _ in r['contacts']}
        m.update(r['objects'], touched, r['tcp_poses'], r.get('fixture_force_n'))
        if verdict and r['step'] >= (at or 0):
            m.conclude(verdict)
    new = m.result(old.get('policy_decisions', 0), old.get('error'))
    return old, new


if __name__ == '__main__':
    for root in map(Path, sys.argv[1:]):
        for score in sorted(root.rglob('score.json')):
            trial = score.parent
            if not (trial / 'states.jsonl').exists():
                continue
            old, new = rescore(trial)
            t = new['score']
            print(f"{str(trial.relative_to(root.parent)):58} {old['behavior']:34} -> {new['behavior']:24}"
                  f"{'' if t is None else f' score {t}'}")
