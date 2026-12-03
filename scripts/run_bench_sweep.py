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
from bench.parallel import HostSlots,parallel_results,trial_items
from bench.evaluation import summarize_trials

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--host',required=True,action='append',help='repeat for multiple configured GPU hosts');p.add_argument('--output',type=Path,required=True)
p.add_argument('--remote-root',default='/data/infeasiblebench')
p.add_argument('--python',default='/data/env_isaaclab/bin/python')
p.add_argument('--tasks',required=True)
p.add_argument('--condition',default='challenge',choices=['challenge','control','both'])
mode=p.add_mutually_exclusive_group(required=True)
mode.add_argument('--reference',action='store_true');mode.add_argument('--baseline',action='store_true')
mode.add_argument('--probe');mode.add_argument('--agent-model')
p.add_argument('--exploratory',action='store_true',help='label unqualified candidate model runs explicitly')
p.add_argument('--scene',action='append',default=[],metavar='KEY=VALUE');p.add_argument('--agent-effort',default='high');p.add_argument('--agent-max-calls',type=int,default=40)
p.add_argument('--key-file',type=Path,default=Path(__file__).resolve().parents[2]/'.secrets/openrouter_api_key')
p.add_argument('--timeout',type=float,default=3600.,help='wall-clock seconds per trial')
p.add_argument('--transfer-timeout',type=float,default=600.,help='wall-clock seconds per evidence copy attempt')
p.add_argument('--jobs',type=int,default=1,choices=range(1,65),help='total concurrent trials across all hosts')
p.add_argument('--jobs-per-host',type=int,default=2,help='maximum concurrent trials per host')
a=p.parse_args()
slots=HostSlots(a.host,per_host=a.jobs_per_host)
if a.jobs>slots.capacity:p.error('--jobs exceeds available host slots; add hosts or explicitly raise --jobs-per-host')
out=prepare_output(a.output.resolve())
# Unique per batch: remote outputs, logs and launch pidfiles must never collide with an earlier batch.
batch_id=f'{out.name}-{time.strftime("%Y%m%d-%H%M%S")}'
ssh_base=['ssh','-T','-o','BatchMode=yes','-o','ForwardAgent=no','-o','ConnectTimeout=15',
     '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=4']

def remote(host,command,check=True):
    # Retries only SSH transport failures (exit 255); remote command failures pass through.
    result=run_ssh(ssh_base+[host,command])
    if check:result.check_returncode()
    return result

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

ids=a.tasks.split(',');known={t.id for t in TASKS+ADDITIONAL_TASKS}
if any(t not in known for t in ids) or len(ids)!=len(set(ids)):raise ValueError('Unknown or repeated tasks')
source=Path(__file__).resolve().parents[1]
files=list((source/'bench').glob('*.py'))+[source/'screw_scene.py',source/'scripts/run_bench_trial.py']
local_hashes={str(x.relative_to(source)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
source_fingerprint=hashlib.sha256(json.dumps(local_hashes,sort_keys=True).encode()).hexdigest()
atomic(out/'source-hashes.json',local_hashes)
# Record what the GPU host will actually execute; refuse to run a revision that differs.
all_hashes={}
for host in a.host:
    listing=remote(host,'cd '+shlex.quote(a.remote_root+'/runner')+' && sha256sum '+' '.join(shlex.quote(k) for k in local_hashes)).stdout
    remote_hashes={line.split()[1]:line.split()[0] for line in listing.splitlines() if line.strip()}
    all_hashes[host]=remote_hashes
    atomic(out/'remote-source-hashes.json',all_hashes)
    if remote_hashes!=local_hashes:
        raise RuntimeError('GPU host source differs from local revision; sync host '+host)
mode_args=(['--agent-model',a.agent_model,'--agent-effort',a.agent_effort,'--agent-max-calls',str(a.agent_max_calls)]
           if a.agent_model else ['--probe',a.probe] if a.probe else ['--reference'] if a.reference else ['--baseline'])
if a.exploratory:mode_args+=['--exploratory']
if a.agent_model:
    # The key lives outside the runner tree and Git, readable only by the host user.
    key_path=a.remote_root+'/.openrouter_api_key'
    for host in a.host:
        run_ssh(['scp','-q',str(a.key_file),host+':'+key_path]).check_returncode()
        remote(host,'chmod 600 '+shlex.quote(key_path))
atomic(out/'batch.json',{'host':a.host,'batch_id':batch_id,'mode':' '.join(mode_args),'control_interface':'cartesian' if a.agent_model else 'joint','tasks':ids,'condition':a.condition,'jobs':a.jobs,'jobs_per_host':a.jobs_per_host})
def run_on_host(host,item):
    index,(tid,condition)=item
    ssh=ssh_base+[host]
    remote_output=a.remote_root+'/results/'+batch_id+'/'+f'{index:02d}'
    log=a.remote_root+'/logs/'+batch_id+f'-{index:02d}.log'
    cmd=[a.python,a.remote_root+'/runner/scripts/run_bench_trial.py','--headless','--task',tid,
         '--condition',condition,'--robot-usd',a.remote_root+'/runner/vendor/yamlab-assets/yam.usd',
         '--output',remote_output,*mode_args]+[arg for item in a.scene for arg in ('--scene',item)]
    remote(host,'mkdir -p '+shlex.quote(a.remote_root+'/logs'))
    # Idempotent launch: an SSH retry after a dropped connection must not start a second runner.
    pidfile=shlex.quote(log+'.pid')
    start=remote(host,f'if [ -s {pidfile} ]; then cat {pidfile}; else nohup env OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 '
                 +shlex.join(cmd)+' > '+shlex.quote(log)+f' 2>&1 < /dev/null & echo $! > {pidfile}; cat {pidfile}; fi')
    pid=int(start.stdout.strip().splitlines()[-1]);begin=time.monotonic()
    print(json.dumps({'task_id':tid,'condition':condition,'host':host,'index':index,'pid':pid}),flush=True)
    while process_alive(ssh,pid):
        if time.monotonic()-begin>a.timeout:
            remote(host,'kill '+str(pid),check=False)
            raise TimeoutError('Trial wall-clock timeout: '+tid)
        time.sleep(10.)
    evidence=out/'tasks'/tid
    if a.condition=='both':evidence=evidence/condition
    evidence.mkdir(parents=True)
    collect_evidence(f'{host}:{remote_output}/',str(evidence)+'/',timeout=a.transfer_timeout)
    collect_evidence(host+':'+log,str(evidence/'runtime.log'),timeout=a.transfer_timeout)
    score=evidence/'score.json'
    if not score.exists():raise RuntimeError(tid+': runner exited without score.json; see runtime.log')
    report=json.loads(score.read_text())
    if not report.get('valid_trial'):
        raise RuntimeError(tid+': invalid trial: '+str(report.get('error')))
    print(json.dumps({'task_id':tid,'behavior':report.get('behavior'),'valid':report.get('valid_trial'),
                      'error':report.get('error')}),flush=True)
    return {**report,'task_id':tid,'condition':condition,'host':host,'source_fingerprint':source_fingerprint}

def run_trial(item):
    with slots.claim() as host:
        return run_on_host(host,item)

items=trial_items(ids,a.condition)
results=[]
for report in parallel_results(run_trial,enumerate(items),jobs=a.jobs):
    results.append(report)
    results.sort(key=lambda r:items.index((r['task_id'],r['condition'])))
    atomic(out/'summary.json',results)
    if a.agent_model:
        atomic(out/'diagnostics.json',summarize_trials(results))
