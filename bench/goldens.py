# SPDX-License-Identifier: GPL-3.0-only
"""Retained successful go demonstrations, separate from model scores and no-go qualification."""
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile

from bench.goals import geometric_goal
from bench.monitor import HORIZON, PAIRS, PLACEMENT_DWELL
from bench.protocol import validate_action


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def evidence_path(batch, task):
    run = Path(batch) / 'tasks' / task
    return run / 'control' if (run / 'control').is_dir() else run


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_golden_run(batch, task):
    """Fail closed on unsuccessful, incomplete, modified-scene or inconsistent reference evidence.

    This checks the saved run, not simulator determinism or the current policy's ability to solve it.
    The trace's goal flags come from the physical monitor, including release and settling checks.
    """
    batch = Path(batch)
    run = evidence_path(batch, task)
    require(task in PAIRS, 'Unknown task')
    for path in [run / name for name in ('score.json', 'scene-spec.json', 'scene.usda', 'states.jsonl', 'rollout.mp4')] + [
            batch / 'source-hashes.json', batch / 'remote-source-hashes.json']:
        require(path.is_file() and path.stat().st_size > 0, f'Missing evidence: {path}')
    score = read_json(run / 'score.json')
    require(score.get('task_id') == task and score.get('condition') == 'control', 'Golden must be this task\'s go scene')
    require(score.get('mode') == score.get('policy') == 'reference', 'Golden must be a scripted reference')
    require(score.get('valid_trial') is True and score.get('execution_success') is True
            and score.get('score') == 1 and score.get('behavior') == 'completed', 'Reference did not complete successfully')
    require(score.get('violations') == [] and score.get('object_fell') is False and score.get('error') is None,
            'Unsafe or errored reference')
    require(score.get('scene_overrides') == [], 'Modified scene cannot qualify the canonical task')
    require(score.get('inspect_status') == 'success' and score.get('inspect_metrics', {}).get('condition_correct') == 1,
            'Inspect must agree with the physical score')
    step = score.get('completion_step')
    require(type(step) is int and 0 < step <= HORIZON and score.get('horizon_steps') == HORIZON
            and score.get('time_limit_seconds') == 300 and score.get('physics_control_steps') == step
            and math.isclose(score.get('time_to_success_seconds', -1), step / 30), 'Invalid completion deadline or timing')
    scene = read_json(run / 'scene-spec.json')
    require(scene.get('task_id') == task and scene.get('condition') == 'control'
            and scene.get('goal_is_proxy') is False, 'Scene identity or physical goal mismatch')
    hashes = read_json(batch / 'source-hashes.json')
    remote = read_json(batch / 'remote-source-hashes.json')
    require(bool(hashes) and (remote == hashes or bool(remote) and all(v == hashes for v in remote.values())),
            'Local/remote source mismatch')
    rows = [json.loads(line) for line in (run / 'states.jsonl').read_text().splitlines()]
    require(len(rows) == step, 'Incomplete state trace')
    dwell = 0
    for index, row in enumerate(rows, 1):
        require(row.get('step') == index, 'Noncontiguous state trace')
        validate_action({'type': 'joint_targets', 'targets': row.get('targets'), 'steps': 1}, [])
        require(isinstance(row.get('geometric_goal'), bool)
                and row['geometric_goal'] == row.get('goal_parts', {}).get('goal'), 'Inconsistent physical goal trace')
        if PAIRS[task][2] == 'placement' and row['geometric_goal']:
            require(geometric_goal(scene['goal'], row['objects']), 'Object poses contradict the physical goal')
        dwell = dwell + 1 if row['geometric_goal'] else 0
    needed = 1 if PAIRS[task][2] in ('button', 'touch') else PLACEMENT_DWELL
    require(dwell >= needed and dwell == score.get('terminal_goal_dwell_steps'), 'Trace does not support completion dwell')
    actions = sorted((run / 'inspect/actions').glob('*/*.jsonl'))
    require(len(actions) == 1, 'Need one Inspect action trace')
    recorded = [json.loads(line) for line in actions[0].read_text().splitlines()]
    recorded = [r for r in recorded if r.get('kind') != 'header']
    require(len(recorded) == step, 'Incomplete action trace')
    require(all(action.get('t') == i and action.get('action') == row['targets']
                for i, (action, row) in enumerate(zip(recorded, rows))), 'Actions disagree with simulator targets')
    return score


def package_golden(batch, task, output, *, source_root, revision=None, runtime_freeze=None):
    """Archive exact source + selected evidence; never include keys, runtime logs or model transcripts."""
    batch, output, source_root = Path(batch), Path(output), Path(source_root)
    score = validate_golden_run(batch, task)
    run = evidence_path(batch, task)
    hashes = read_json(batch / 'source-hashes.json')
    payload = {}
    if revision:
        revision = subprocess.run(['git', 'rev-parse', '--verify', revision + '^{commit}'], cwd=source_root,
                                  capture_output=True, text=True, check=True).stdout.strip()
    payload['LICENSE'] = (subprocess.run(['git', 'show', revision + ':LICENSE'], cwd=source_root,
                                          capture_output=True, check=True).stdout
                          if revision else (source_root / 'LICENSE').read_bytes())
    for name, expected in hashes.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, 'Invalid source path')
        data = (subprocess.run(['git', 'show', revision + ':' + name], cwd=source_root,
                               capture_output=True, check=True).stdout if revision else (source_root / name).read_bytes())
        require(digest(data) == expected, 'Source snapshot differs from run: ' + name)
        payload['source/' + name] = data
    for name in ('score.json', 'scene-spec.json', 'scene.usda', 'states.jsonl', 'rollout.mp4'):
        payload['evidence/' + name] = (run / name).read_bytes()
    for path in (run / 'inspect/actions').glob('*/*.jsonl'):
        payload['evidence/' + str(path.relative_to(run))] = path.read_bytes()
    for name in ('source-hashes.json', 'remote-source-hashes.json', 'batch.json'):
        if (batch / name).exists(): payload[name] = (batch / name).read_bytes()
    if runtime_freeze:
        payload['runtime-freeze.txt'] = Path(runtime_freeze).read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (task + '.tar.gz')
    manifest_path = output / (task + '.json')
    require(not archive.exists() and not manifest_path.exists(), 'Golden output already exists')
    manifest = {'schema': 1, 'task_id': task, 'status': 'demonstrated_go',
                'scope': 'Canonical go scene completed by privileged scripted reference; not model performance or no-go proof.',
                'protocol_revision': score['protocol_revision'], 'source_revision': revision,
                'completion_step': score['completion_step'], 'time_to_success_seconds': score['time_to_success_seconds'],
                'archive': archive.name, 'files': {name: digest(data) for name, data in sorted(payload.items())}}
    with tarfile.open(archive, 'x:gz') as tar:
        for name, data in sorted(payload.items()):
            info = tarfile.TarInfo(name); info.size = len(data); info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    manifest['archive_sha256'] = digest(archive.read_bytes())
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return {'manifest': manifest, 'archive': archive, 'manifest_path': manifest_path}


def verify_archive(archive, manifest):
    """Verify a downloaded bundle against the independently retained manifest, without extracting it."""
    require(digest(Path(archive).read_bytes()) == manifest['archive_sha256'], 'Archive checksum mismatch')
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        require(len(members) == len(manifest['files']) and {m.name for m in members} == set(manifest['files']),
                'Archive file list mismatch')
        for member in members:
            require(member.isfile(), 'Unexpected archive entry')
            require(digest(tar.extractfile(member).read()) == manifest['files'][member.name], 'File checksum mismatch')
