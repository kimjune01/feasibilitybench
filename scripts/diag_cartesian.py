# SPDX-License-Identifier: GPL-3.0-only
"""Known-fixture reach/grasp/lift diagnostic through the Cartesian adapter; not a model evaluation."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--robot-usd',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();a.enable_cameras=True;app=AppLauncher(a).app
rt=None;report={'passed':False,'stages':[]}
try:
 import numpy as np
 from inspect_robots.types import Action
 from inspect_robots.scene import Scene
 from bench.arena_runtime import ArenaRuntime
 from bench.cartesian_adapter import CartesianEmbodiment,matrix_euler
 from bench.kinematics import top_down
 rt=ArenaRuntime('IF09',a.output,a.robot_usd,a.device,app,'control')
 adapter=CartesianEmbodiment(rt);obs=adapter.reset(Scene(id='diagnostic',instruction='Known-fixture calibration'))
 rotation=matrix_euler(top_down(np.pi/2) @ adapter.initial_rotations[1].T)
 initial_z=rt.body_states()['pin']['pos'][2]
 for name,pos,grip in [('approach',[.42,-.12,.90],1),('descend',[.42,-.12,.811],1),('grasp',[.42,-.12,.811],.30),('lift',[.42,-.12,.91],.30)]:
  current=adapter._observe(rt.observe()).state['eef_state'];goal=current.copy();goal[7:10]=pos;goal[10:13]=rotation;goal[13]=grip
  limits=np.array(([.0005]*3+[.005]*3+[.01])*2)
  n=max(1,int(np.ceil(np.max(np.abs(goal-current)/limits))))
  path=np.linspace(current,goal,n+1)[1:]
  for start in range(0,n,200):
   chunk=path[start:start+200];error=adapter.pre_check(chunk)
   if error:raise RuntimeError(name+': '+error)
   for target in chunk:adapter.step(Action(target))
  for _ in range(30):adapter.step(Action(goal))
  report['stages'].append({'stage':name,'eef_state':adapter._observe(rt.observe()).state['eef_state'].tolist(),'pin_z':rt.body_states()['pin']['pos'][2]})
  print(name,report['stages'][-1],flush=True)
 report.update(task_contact=rt.monitor.touched,pin_lift_m=rt.body_states()['pin']['pos'][2]-initial_z)
 report['passed']=bool(report['task_contact'] and report['pin_lift_m']>.04)
except Exception as e:
 import traceback;traceback.print_exc();report['error']=str(e)
finally:
 if rt is not None:rt.close()
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'cartesian-diag.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report),flush=True);app.close()
