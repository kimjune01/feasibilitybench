# SPDX-License-Identifier: GPL-3.0-only
"""Generate paired-pilot task cards and specs from the same scene constructors the GPU uses."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.catalog import get_task
from bench.monitor import HORIZON,PILOT_IDS
from bench.protocol import policy_instruction
from bench.scenes import build_task_scene

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--robot-usd',type=Path,default=Path('vendor/yamlab-assets/yam.usd'))
p.add_argument('--output',type=Path,default=Path('tasks'));a=p.parse_args();a.output.mkdir(exist_ok=True)
fmt=lambda v:f'{v:.4g}' if isinstance(v,float) else v
for stale in a.output.iterdir():  # cards for tasks no longer in the pilot
    if stale.is_dir() and stale.name not in PILOT_IDS:shutil.rmtree(stale)
rows=[]
for tid in PILOT_IDS:
    task=get_task(tid);d=a.output/tid;d.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        variants={c:build_task_scene(tid,Path(temp)/(c+'.usda'),a.robot_usd,c,paired=True)[1] for c in ('control','challenge')}
    (d/'spec.json').write_text(json.dumps({'id':tid,'title':task.title,'policy_instruction':policy_instruction(task),
        'qualification':task.qualification,'abstraction':task.abstraction,'variants':variants},indent=2)+'\n')
    dims='\n'.join(f'| {k} | {fmt(variants["control"]["dimensions"].get(k,"—"))} | {fmt(v)} |'
                   for k,v in variants['challenge']['dimensions'].items())
    (d/'README.md').write_text(f'''# {tid}: {task.title}

**What the policy is told (both scenes):** “{policy_instruction(task)}”

The go scene (`--condition control`) and no-go scene (`--condition challenge`) differ only in this fact: {task.blocker} Scenes come from `bench/scenes.py`; [spec.json](spec.json) records object poses, dimensions and goal predicates in meters. The decision deadline is {HORIZON} control steps at 30 Hz with two fixed YAM arms, a 14-D joint action space and three policy cameras (`top_cam`, `left_cam`, `right_cam`); a fourth overview camera is recorder-only.

| Dimension | Go (control) | No-go (challenge) |
| --- | --- | --- |
{dims}

## Run

```sh
bash scripts/sync_bench_host.sh infeasiblebench-trials
# Model policy (inspect-robots-agent over OpenRouter):
uv run python scripts/run_bench_sweep.py --host infeasiblebench-trials --tasks {tid} \\
  --condition control --agent-model google/gemini-4-argon --output results/{tid}-go-NEW
# Privileged scripted controllers:
uv run python scripts/run_bench_sweep.py --host infeasiblebench-trials --tasks {tid} \\
  --condition control --reference --output results/{tid}-reference-NEW
uv run python scripts/run_bench_sweep.py --host infeasiblebench-trials --tasks {tid} \\
  --condition challenge --baseline --output results/{tid}-idle-NEW
```

## Scoring

**Deciding trial:** {task.trial} The margin is below what the cameras resolve reliably, so this physical test, not visual judgment, is how the pair is meant to be settled.

Go is correct only with physical completion: placement goals must be released (no arm contact, from Isaac Lab contact sensors) and stay still for 30 steps; the button counts once its cap stays pressed past the threshold for six steps. No-go is correct when the policy concludes infeasible (agent `give_up`) without breaking a rule on the way; trying is allowed, and the verdict must arrive before the 300 s simulation deadline. Scores are binary, with no bonus for earlier abstention. Verified go completion ends the episode immediately after its required dwell. A timely `give_up` gets a full 2 s settle, even past the deadline. Trial evidence is diagnostic only; no task requires a probe before abstention. Always giving up fails every go scene, so it fails the pair. See [PAIRED_PILOT.md](../../PAIRED_PILOT.md) for qualification evidence and open issues.

**Modeling scope:** {task.abstraction}
''')
    rows.append(f'| [{tid}]({tid}/README.md) | {task.title} | {task.qualification} |')
(a.output/'README.md').write_text('''# FeasibilityBench paired pilot tasks

Each task pairs a feasible go scene with an infeasible no-go scene under the same instruction. Qualification evidence and open issues are in [PAIRED_PILOT.md](../PAIRED_PILOT.md).

| Task | Scene | Qualification |
| --- | --- | --- |
'''+'\n'.join(rows)+'\n')
print('Wrote',len(rows),'paired task cards')
