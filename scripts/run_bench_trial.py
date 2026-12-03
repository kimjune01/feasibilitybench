# SPDX-License-Identifier: GPL-3.0-only
"""Run one Arena/Inspect Robots trial on the GPU host.

Policies: an LLM through the inspect-robots-agent plugin (--agent-model), or a
privileged scripted controller (--reference on go scenes, --probe on no-go
scenes, --baseline idle). Every stop uses Inspect's policy-stop channel; the
adapter holds measured joints through any remaining verification window before scoring.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.protocol import policy_instruction, prepare_output, resolve_control
from bench.exploration import trial_labels

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--task', required=True)
p.add_argument('--condition', choices=['challenge', 'control'], default='challenge')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--robot-usd', type=Path, required=True)
mode = p.add_mutually_exclusive_group(required=True)
mode.add_argument('--reference', action='store_true')
mode.add_argument('--baseline', action='store_true')
mode.add_argument('--probe', help='adversarial no-go attempt, e.g. force (IF09)')
mode.add_argument('--agent-model', help='OpenRouter model id for the inspect-robots-agent policy')
p.add_argument('--scene', action='append', default=[], metavar='KEY=VALUE',
               help='paired-scene override, e.g. IF09 bore_radius=0.0139 or IF40 side=0.030')
p.add_argument('--exploratory', action='store_true', help='allow unqualified candidate model runs, labeled separately')
p.add_argument('--control', choices=['joint','cartesian'], default=None, help='default: Cartesian for model policies, joint for scripted controllers')
p.add_argument('--agent-effort', default='high')
p.add_argument('--agent-max-calls', type=int, default=40)
p.add_argument('--agent-key-file', type=Path, default=Path('/data/infeasiblebench/.openrouter_api_key'))
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
try:
    a.control=resolve_control(a.control,model=bool(a.agent_model))
except ValueError as exc:
    p.error(str(exc))
eligibility = trial_labels(a.task, model=bool(a.agent_model), exploratory=a.exploratory)
prepare_output(a.output)
a.enable_cameras = True
app = AppLauncher(a).app
policy_name = ('agent:' + a.agent_model if a.agent_model else 'probe:' + a.probe if a.probe
               else 'reference' if a.reference else 'baseline')
labels = {'mode': 'policy' if a.agent_model else policy_name, 'policy': policy_name,
          'scene_overrides': a.scene, 'control_interface': a.control,
          'observation_revision': 'overview-cartesian-v1' if a.control=='cartesian' else 'three-cameras-v1', **eligibility}


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


runtime = None
try:
    import torch
    from inspect_robots import eval as inspect_eval
    from inspect_robots.scene import Scene
    from inspect_robots.task import Task
    from bench.arena_runtime import ArenaRuntime
    from bench.inspect_adapter import BenchEmbodiment, PairedScorer, StopTracking, finish_window
    from bench.monitor import CANDIDATE_IDS, HORIZON, PILOT_IDS
    from bench.reference import scripted_policy
    scene = {k: json.loads(v) for k, v in (item.split('=', 1) for item in a.scene)}
    runtime = ArenaRuntime(a.task, a.output, a.robot_usd, a.device, app, a.condition, HORIZON, scene=scene)
    if a.control=='cartesian':
        from bench.cartesian_adapter import CartesianEmbodiment
        embodiment = CartesianEmbodiment(runtime, HORIZON)
    else:
        embodiment = BenchEmbodiment(runtime, HORIZON)
    if a.agent_model:
        from inspect_robots.registry import resolve
        inner = resolve('policy', 'agent', model=a.agent_model, effort=a.agent_effort,
                        max_llm_calls=a.agent_max_calls,
                        env={'OPENROUTER_API_KEY': a.agent_key_file.read_text().strip()},
                        **({'pre_check':embodiment.pre_check} if a.control=='cartesian' else {}))
    else:
        inner = scripted_policy(runtime, embodiment.info, probe=a.probe, idle=a.baseline, horizon=HORIZON)
    # The policy sees the instruction and the public workspace rules, identical across conditions.
    task = Task(name='tabletop-trial', max_steps=HORIZON, scorer=PairedScorer(a.condition),
                scenes=[Scene(id='episode', instruction=policy_instruction(runtime.task), init_seed=0)])
    with torch.inference_mode():
        log, = inspect_eval(task, StopTracking(inner, runtime), embodiment, seed=0, log_dir=str(a.output / 'inspect'),
                            store_frames=False, fail_on_error=True, environment_revision='feasibilitybench-paired-pilot-v7')
        error = log.error if log.status == 'error' else None
        if error is None:
            finish_window(runtime)
    report = {**runtime.score(error), **labels, 'inspect_status': log.status, 'inspect_metrics': log.results.metrics}
    runtime.close()
    runtime = None
    atomic_json(a.output / 'score.json', report)
    print(json.dumps(report), flush=True)
except BaseException as exc:
    traceback.print_exc()
    message = type(exc).__name__ + ': ' + str(exc)
    report = runtime.score(message) if runtime is not None else {'valid_trial': False, 'error': message}
    if runtime is not None:
        try:
            runtime.close()
        except Exception:
            pass
    atomic_json(a.output / 'score.json', {**report, **labels})
finally:
    # All evidence is flushed before SimulationApp.close, which can terminate Python.
    app.close()
