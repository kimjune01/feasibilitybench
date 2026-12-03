# SPDX-License-Identifier: GPL-3.0-only
"""Exploratory file-bridge policy using the normal Cartesian adapter and physical scorer."""
import argparse,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.protocol import prepare_output,policy_instruction
from bench.exploration import trial_labels
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--task',required=True);p.add_argument('--condition',choices=['control','challenge'],required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--public',type=Path,required=True)
p.add_argument('--robot-usd',type=Path,required=True);p.add_argument('--policy-name',required=True)
p.add_argument('--max-decisions',type=int,default=80);p.add_argument('--idle-timeout',type=float,default=600)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();a.enable_cameras=True
prepare_output(a.output);prepare_output(a.public);(a.public/'requests').mkdir()
labels={**trial_labels(a.task,model=True,exploratory=True),'mode':'policy','policy':a.policy_name,
        'benchmark_eligible':False,'control_interface':'cartesian','observation_revision':'overview-cartesian-v1',
        'policy_transport':'external-files-v2','isolation':'instruction-only; policy tools are not sandboxed'}
app=AppLauncher(a).app;rt=None;adapter=None;sequence=0;error=None
def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
try:
    import imageio.v2 as imageio
    import numpy as np
    from inspect_robots.scene import Scene
    from inspect_robots.types import Action
    from bench.arena_runtime import ArenaRuntime
    from bench.cartesian_adapter import CartesianEmbodiment
    from bench.inspect_adapter import finish_window
    from bench.external_policy import command_plan,public_observation
    rt=ArenaRuntime(a.task,a.output,a.robot_usd,a.device,app,a.condition)
    adapter=CartesianEmbodiment(rt)
    adapter.reset(Scene(id='episode',instruction=policy_instruction(rt.task)))
    gripper_targets=rt.joints()[6::7]
    def publish(action_error=None,terminal=False):
        obs=adapter._observe(rt.observe());folder=a.public/f'observation-{sequence:04d}';folder.mkdir()
        report=public_observation(obs,sequence=sequence,steps=rt.steps,error=action_error,terminal=terminal)
        report['images']={}
        for name,img in obs.images.items():
            file=folder/(name+'.png');imageio.imwrite(file,img);report['images'][name]=str(file.relative_to(a.public))
        atomic(folder/'observation.json',report);atomic(a.public/'observation.json',report)
        print('OBSERVATION',sequence,rt.steps,flush=True)
    publish()
    with (a.output/'policy-commands.jsonl').open('w') as journal:
        while rt.steps<rt.window_end():
            if rt.decisions>=a.max_decisions:raise RuntimeError('External policy decision budget exhausted; no abstention verdict')
            request=a.public/'requests'/f'{sequence:04d}.json';deadline=time.monotonic()+a.idle_timeout
            while not request.exists():
                if time.monotonic()>deadline:raise TimeoutError('External policy transport timed out; no abstention verdict')
                time.sleep(.2)
            command=json.loads(request.read_text());rt.decisions+=1
            journal.write(json.dumps({'sequence':sequence,'step':rt.steps,'command':command})+'\n');journal.flush()
            action_error=None
            plan=None;accepted=False
            try:
                if command.get('sequence')!=sequence:raise ValueError('Stale observation sequence')
                current=adapter._observe(rt.observe()).state['eef_state']
                plan=command_plan(command,current,gripper_targets=gripper_targets)
                if plan is not None and command['type']=='move':action_error=adapter.pre_check(plan)
                accepted=action_error is None
            except (ValueError,TypeError,KeyError) as exc:
                action_error=str(exc)
            if accepted:
                if plan is None:
                    rt.stopped=True;rt.conclude('infeasible' if command['type']=='give_up' else 'feasible')
                    finish_window(rt)
                elif command['type']=='hold':
                    joints=rt.joints()
                    joints[6],joints[13]=gripper_targets
                    for _ in plan:
                        if rt.steps>=rt.window_end():break
                        rt.step(joints)
                else:
                    for target in plan:
                        if rt.steps>=rt.window_end():break
                        adapter.step(Action(target))
                        gripper_targets=[float(target[6]),float(target[13])]
            sequence+=1;publish(action_error,terminal=rt.steps>=rt.window_end())
    report={**rt.score(),**labels}
    rt.close();rt=None
    atomic(a.output/'score.json',report)
except BaseException as exc:
    traceback.print_exc();error=f'{type(exc).__name__}: {exc}'
    atomic(a.output/'score.json',{**(rt.score(error) if rt else {'valid_trial':False,'error':error}),**labels})
    if adapter is not None:
        try:sequence+=1;publish(error,terminal=True)
        except Exception:pass
finally:
    if rt is not None:rt.close()
    app.close()
