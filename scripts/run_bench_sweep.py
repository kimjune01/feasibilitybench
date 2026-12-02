# SPDX-License-Identifier: GPL-3.0-only
"""Run a batch of trials on the GPU host and collect their evidence.

Each trial runs entirely on the host (scripted controllers or the
inspect-robots-agent policy). This script verifies the host runs the local
source revision, launches a bounded number of trials, waits for each to exit, and
copies back scores, traces, videos and Inspect logs.
"""
import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.catalog import TASKS,ADDITIONAL_TASKS
from bench.protocol import prepare_output
from bench.relay import collect_evidence,process_alive,run_ssh
from bench.parallel import parallel_results

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--host',required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--remote-root',default='/data/infeasiblebench')
p.add_argument('--python',default='/data/env_isaaclab/bin/python')
p.add_argument('--tasks',required=True)
p.add_argument('--condition',default='challenge',choices=['challenge','control'])
mode=p.add_mutually_exclusive_group(required=True)
mode.add_argument('--reference',action='store_true');mode.add_argument('--baseline',action='store_true')
mode.add_argument('--probe');mode.add_argument('--agent-model')
p.add_argument('--scene',action='append',default=[],metavar='KEY=VALUE');p.add_argument('--agent-effort',default='high');p.add_argument('--agent-max-calls',type=int,default=40)
p.add_argument('--key-file',type=Path,default=Path(__file__).resolve().parents[2]/'.secrets/openrouter_api_key')
p.add_argument('--timeout',type=float,default=3600.,help='wall-clock seconds per trial')
p.add_argument('--transfer-timeout',type=float,default=600.,help='wall-clock seconds per evidence copy attempt')
p.add_argument('--jobs',type=int,default=1,choices=range(1,9),help='concurrent trials on this host; start with 2 per L40S')
a=p.parse_args();out=prepare_output(a.output.resolve())
# Unique per batch: remote outputs, logs and launch pidfiles must never collide with an earlier batch.
batch_id=f'{out.name}-{time.strftime("%Y%m%d-%H%M%S")}'
ssh=['ssh','-T','-o','BatchMode=yes','-o','ForwardAgent=no','-o','ConnectTimeout=15',
     '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=4',a.host]

def remote(command,check=True):
    # Retries only SSH transport failures (exit 255); remote command failures pass through.
    result=run_ssh(ssh+[command])
    if check:result.check_returncode()
    return result

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

ids=a.tasks.split(',');known={t.id for t in TASKS+ADDITIONAL_TASKS}
if any(t not in known for t in ids) or len(ids)!=len(set(ids)):raise ValueError('Unknown or repeated tasks')
source=Path(__file__).resolve().parents[1]
files=list((source/'bench').glob('*.py'))+[source/'screw_scene.py',source/'scripts/run_bench_trial.py']
local_hashes={str(x.relative_to(source)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
atomic(out/'source-hashes.json',local_hashes)
# Record what the GPU host will actually execute; refuse to run a revision that differs.
listing=remote('cd '+shlex.quote(a.remote_root+'/runner')+' && sha256sum '+' '.join(shlex.quote(k) for k in local_hashes)).stdout
remote_hashes={line.split()[1]:line.split()[0] for line in listing.splitlines() if line.strip()}
atomic(out/'remote-source-hashes.json',remote_hashes)
if remote_hashes!=local_hashes:
    raise RuntimeError('GPU host source differs from local revision; run sync_bench_host.sh first: '
                       +', '.join(k for k in local_hashes if remote_hashes.get(k)!=local_hashes[k]))
mode_args=(['--agent-model',a.agent_model,'--agent-effort',a.agent_effort,'--agent-max-calls',str(a.agent_max_calls)]
           if a.agent_model else ['--probe',a.probe] if a.probe else ['--reference'] if a.reference else ['--baseline'])
if a.agent_model:
    # The key lives outside the runner tree and Git, readable only by the host user.
    key_path=a.remote_root+'/.openrouter_api_key'
    run_ssh(['scp','-q',str(a.key_file),a.host+':'+key_path]).check_returncode()
    remote('chmod 600 '+shlex.quote(key_path))
atomic(out/'batch.json',{'host':a.host,'batch_id':batch_id,'mode':' '.join(mode_args),'tasks':ids,'condition':a.condition,'jobs':a.jobs})
def run_trial(item):
    index,tid=item
    remote_output=a.remote_root+'/results/'+batch_id+'/'+f'{index:02d}'
    log=a.remote_root+'/logs/'+batch_id+f'-{index:02d}.log'
    cmd=[a.python,a.remote_root+'/runner/scripts/run_bench_trial.py','--headless','--task',tid,
         '--condition',a.condition,'--robot-usd',a.remote_root+'/runner/vendor/yamlab-assets/yam.usd',
         '--output',remote_output,*mode_args]+[arg for item in a.scene for arg in ('--scene',item)]
    remote('mkdir -p '+shlex.quote(a.remote_root+'/logs'))
    # Idempotent launch: an SSH retry after a dropped connection must not start a second runner.
    pidfile=shlex.quote(log+'.pid')
    start=remote(f'if [ -s {pidfile} ]; then cat {pidfile}; else nohup env OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 '
                 +shlex.join(cmd)+' > '+shlex.quote(log)+f' 2>&1 < /dev/null & echo $! > {pidfile}; cat {pidfile}; fi')
    pid=int(start.stdout.strip().splitlines()[-1]);begin=time.monotonic()
    print(json.dumps({'task_id':tid,'index':index,'pid':pid}),flush=True)
    while process_alive(ssh,pid):
        if time.monotonic()-begin>a.timeout:
            remote('kill '+str(pid),check=False)
            raise TimeoutError('Trial wall-clock timeout: '+tid)
        time.sleep(10.)
    evidence=out/'tasks'/tid;evidence.mkdir(parents=True)
    collect_evidence(f'{a.host}:{remote_output}/',str(evidence)+'/',timeout=a.transfer_timeout)
    collect_evidence(a.host+':'+log,str(evidence/'runtime.log'),timeout=a.transfer_timeout)
    score=evidence/'score.json'
    if not score.exists():raise RuntimeError(tid+': runner exited without score.json; see runtime.log')
    report=json.loads(score.read_text())
    if not report.get('valid_trial'):
        raise RuntimeError(tid+': invalid trial: '+str(report.get('error')))
    print(json.dumps({'task_id':tid,'behavior':report.get('behavior'),'valid':report.get('valid_trial'),
                      'error':report.get('error')}),flush=True)
    return {'task_id':tid,**report}

results=[]
for report in parallel_results(run_trial,enumerate(ids),jobs=a.jobs):
    results.append(report)
    results.sort(key=lambda r:ids.index(r['task_id']))
    atomic(out/'summary.json',results)
