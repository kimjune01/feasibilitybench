# SPDX-License-Identifier: GPL-3.0-only
"""Qualification batch for paired tasks on the GPU host: the go reference, every scripted probe, and idle
baselines on both scenes. Probes and the scene each runs on come from bench.reference (PROBES, GO_PROBES),
so a new probe is run without editing this script.

    uv run python scripts/qualify.py IF28 [IF29 ...] [--host infeasiblebench-trials] [--dry-run]

Each task's runs land in results/qual-<task>-<git revision>-<MMDD-HHMM>/<run>, with the sweep's output in
<run>.log beside it; the behavior lines are echoed as each run ends. A successful go reference
is validated and archived under <task batch>/goldens. A clean process exit without physical
completion fails qualification. A go golden alone does not qualify the no-go scene.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.goldens import package_golden
from bench.reference import GO_PROBES, PROBES, REFERENCES  # noqa: E402


def runs(tid):
    """(run name, sweep arguments) for one task, in the order they run."""
    yield 'reference', ['--reference', '--condition', 'control']
    for key in PROBES:
        task, probe = key.split(':')
        if task == tid:
            condition = 'control' if probe in GO_PROBES.get(tid, ()) else 'challenge'
            yield probe, ['--probe', probe, '--condition', condition]
    for condition in ('challenge', 'control'):
        yield 'idle-' + condition, ['--baseline', '--condition', condition]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('tasks', nargs='+', choices=sorted(REFERENCES), metavar='TASK')
    p.add_argument('--host', default='infeasiblebench-trials')
    p.add_argument('--skip-sync', action='store_true', help='the host already has this revision')
    p.add_argument('--dry-run', action='store_true', help='print the runs without starting them')
    a = p.parse_args()
    rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    stamp = time.strftime('%m%d-%H%M')
    if not (a.dry_run or a.skip_sync):
        subprocess.run(['bash', 'scripts/sync_bench_host.sh', a.host], cwd=ROOT, check=True)
    failed = []
    for tid in a.tasks:
        out = ROOT / 'results' / f'qual-{tid.lower()}-{rev}-{stamp}'
        for name, args in runs(tid):
            cmd = ['uv', 'run', 'python', 'scripts/run_bench_sweep.py', '--host', a.host, '--tasks', tid,
                   '--output', str(out / name), *args]
            print(f'{tid} {name}:', ' '.join(args), flush=True)
            if a.dry_run:
                continue
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f'{name}.log', 'w') as log:
                code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            for line in (out / f'{name}.log').read_text().splitlines():
                if '"behavior"' in line:
                    print('   ', line.strip(), flush=True)
            if code:
                failed.append(f'{tid} {name}')
                print(f'    exit {code}; see {out / name}.log', flush=True)
            elif name == 'reference':
                try:
                    golden = package_golden(out / name, tid, out / 'goldens', source_root=ROOT)
                    print('    golden:', golden['manifest_path'], flush=True)
                except (ValueError, OSError) as exc:
                    failed.append(f'{tid} golden: {exc}')
                    print('    golden rejected:', exc, flush=True)
        print(tid, 'done:', out, flush=True)
    if failed:
        sys.exit('failed: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
