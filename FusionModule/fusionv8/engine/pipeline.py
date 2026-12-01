"""Verify fixed recipe, then fresh A40000 -> B40000; never runs new research."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time,traceback
from train_v8 import ROOT,identity
import training_lib as lib
from runtime_lock import acquire_lock

def status(stage,**kw):
    lib.dump(ROOT/'reports/pipeline_status.json',dict(stage=stage,pid=os.getpid(),time=time.time(),**kw))
def main(resume=False):
    lock=acquire_lock(ROOT/'reports/pipeline.lock')
    identity()
    assert json.loads((ROOT/'MODEL_SELECTION.json').read_text())['formal_training_authorized']
    if (ROOT/'pause.request').exists():status('user_paused');return
    pre=ROOT/'reports/PRODUCTION_PRECHECK.json'
    if not pre.exists():
        status('production_precheck')
        with (ROOT/'reports/precheck.log').open('a') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'precheck_v8.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads(pre.read_text())['status']=='passed'
    for route in ['A','B']:
        folder=ROOT/'runs'/route;folder.mkdir(parents=True,exist_ok=True)
        if (ROOT/'pause.request').exists() or (folder/'pause.request').exists():status('user_paused',route=route);return
        previous=folder/'status.json'
        if previous.exists():
            row=json.loads(previous.read_text())
            if row['status']=='complete':
                assert row['global_update']==40000;continue
            if row['status']=='paused' and not resume:status('user_paused',route=route);return
        args=[sys.executable,'-u',str(ROOT/'train_v8.py'),'--route',route]
        if (folder/'resume.pt').exists():assert resume,'Existing progress needs deliberate diagnosis and --resume';args.append('--resume')
        status('formal_training',route=route)
        with (folder/'train.log').open('a') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        row=json.loads(previous.read_text())
        if row['status']=='paused':status('user_paused',route=route);return
        assert row['status']=='complete' and row['global_update']==40000
    status('final_training_audit')
    with (ROOT/'reports/final_audit.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'final_training_audit.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads((ROOT/'reports/FINAL_TRAINING_AUDIT.json').read_text())['status']=='passed'
    status('complete',updates_per_route=40000,final_audit_passed=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args()
    try:main(a.resume)
    except BaseException as e:status('failed',error=repr(e),traceback=traceback.format_exc());raise
