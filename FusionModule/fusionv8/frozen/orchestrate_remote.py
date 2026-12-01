"""Freeze the authorized revision, precheck, then fresh A40000 -> B40000 -> audit."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
PYTHON=PROJECT/'.venv/bin/python'
PRIOR=ROOT.parent/'v8_production_4sensor_20261106_inventoryfix'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(p,data):
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(p)

def status(state,**kw):
    dump(ROOT/'reports/ORCHESTRATION_STATUS.json',dict(state=state,time=time.time(),pid=os.getpid(),**kw))

def main():
    assert ROOT.resolve().is_relative_to(Path('/home/zihancao/Projects/FGRF_texture_v7').resolve(strict=True))
    lock=(ROOT/'reports/orchestration.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path(sys.executable).resolve()==PYTHON.resolve()
    assert not (ROOT/'reports/FROZEN_IDENTITY.json').exists(),'Existing frozen root requires deliberate diagnosis'
    if (ROOT/'pause.request').exists():status('user_paused');return
    manifest=json.loads((ROOT/'DEPLOYMENT_MANIFEST.json').read_text())
    for name,digest in manifest['files'].items():
        p=(ROOT/name).resolve(strict=True);assert p.is_relative_to(ROOT) and sha(p)==digest,name
    assert json.loads((PRIOR/'reports/FINAL_TRAINING_AUDIT.json').read_text())['status']=='passed'
    cfg=json.loads((ROOT/'config.json').read_text())
    assert cfg['successful_updates_per_route']==40000
    assert all(sum(p['updates'] for p in cfg['strategy_phases'][r])==40000 for r in ['A','B'])
    assert shutil.disk_usage(ROOT).free>4*1024**3
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and
           p.relative_to(ROOT).parts[0] not in ['reports','runs','_checks','__pycache__']}
    dump(ROOT/'reports/FROZEN_IDENTITY.json',dict(version=1,experiment=ROOT.name,files=files,
        external_library_files={},external_scope_note='No claim of external-library inventory revalidation.'))
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
    status('production_precheck',updates_per_route=40000)
    with (ROOT/'reports/precheck.log').open('a') as log:
        subprocess.run([str(PYTHON),'-u',str(ROOT/'precheck_v8.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    pre=json.loads((ROOT/'reports/PRODUCTION_PRECHECK.json').read_text())
    assert pre['status']=='passed' and pre['engineering_precheck_passed'] and pre['hdf5_count']==204
    if (ROOT/'pause.request').exists():status('user_paused');return
    assert not any((ROOT/'runs'/r/'resume.pt').exists() for r in ['A','B'])
    status('formal_training',updates_per_route=40000)
    with (ROOT/'reports/pipeline.log').open('a') as log:
        subprocess.run([str(PYTHON),'-u',str(ROOT/'pipeline.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    pipeline=json.loads((ROOT/'reports/pipeline_status.json').read_text())
    if pipeline['stage']=='user_paused':status('user_paused');return
    final=json.loads((ROOT/'reports/FINAL_TRAINING_AUDIT.json').read_text())
    assert final['status']=='passed' and all(final['strategies'][r]['updates']==40000 for r in ['A','B'])
    pointer=ROOT.parent/'V8_CURRENT_FORMAL_RESULT.json'
    if pointer.exists():
        backup=ROOT/'reports/PREVIOUS_CURRENT_FORMAL_RESULT.json'
        assert not backup.exists();shutil.copy2(pointer,backup)
    current=dict(status='complete_final_audit_passed',root=str(ROOT),previous_root=str(PRIOR),
        successful_updates_per_route=40000,final_audit_sha256=sha(ROOT/'reports/FINAL_TRAINING_AUDIT.json'),
        final_weight_sha256={r:sha(ROOT/'runs'/r/'final.pt') for r in ['A','B']},
        previous_results_preserved_as_history=True,time=time.time())
    dump(pointer,current)
    assert json.loads(pointer.read_text())==current
    status('complete',updates_per_route=40000,final_audit_passed=True,current_formal_result=str(pointer))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        status('failed',error=repr(e),traceback=traceback.format_exc());raise
