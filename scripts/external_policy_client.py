# SPDX-License-Identifier: GPL-3.0-only
"""Copy public observations and submit one sequenced policy command over SSH."""
import argparse,json,shlex,subprocess,tempfile,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--host',required=True);p.add_argument('--public',required=True);p.add_argument('--local',type=Path,required=True)
p.add_argument('command',choices=['status','act']);p.add_argument('action',nargs='?')
a=p.parse_args();a.local.mkdir(parents=True,exist_ok=True)
def ssh(command):
    return subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',a.host,command],check=True,capture_output=True,text=True,timeout=20).stdout
def fetch():
    subprocess.run(['rsync','-az','--exclude','requests','-e','ssh -T -o BatchMode=yes',a.host+':'+a.public+'/',str(a.local)+'/'],check=True,capture_output=True,timeout=45)
    return json.loads((a.local/'observation.json').read_text())
if a.command=='status':report=fetch()
else:
    report=json.loads((a.local/'observation.json').read_text())
    if report['terminal']:raise SystemExit('Episode already ended')
    seq=report['sequence'];command=json.loads(a.action);command['sequence']=seq
    remote=a.public+f'/requests/{seq:04d}.json'
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'request.json';file.write_text(json.dumps(command))
        subprocess.run(['scp','-q',str(file),a.host+':'+remote+'.tmp'],check=True,timeout=20)
    ssh('mv '+shlex.quote(remote+'.tmp')+' '+shlex.quote(remote))
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        candidate=json.loads(ssh('cat '+shlex.quote(a.public+'/observation.json')))
        if candidate['sequence']>seq:break
        time.sleep(1)
    else:raise SystemExit('Action still processing; use status, do not resubmit')
    report=fetch()
report['images']={k:str((a.local/v).resolve()) for k,v in report['images'].items()}
print(json.dumps(report,indent=2))
