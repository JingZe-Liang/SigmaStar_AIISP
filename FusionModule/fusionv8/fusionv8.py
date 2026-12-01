"""Public CLI for the packaged FGRFv8 40000 recipe. No job starts on import."""
from pathlib import Path
import argparse,os,subprocess,sys,json
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'tools'))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 sub=p.add_subparsers(dest='command',required=True)
 d=sub.add_parser('doctor',help='Check dependencies, GPU and bundled checkpoint integrity')
 d.add_argument('--cpu',action='store_true',help='Do not require CUDA; training still requires CUDA')
 v=sub.add_parser('verify',help='Verify package SHA256 without importing PyTorch')
 prep=sub.add_parser('prepare',help='Create a NEW independent training workspace; never starts training')
 prep.add_argument('--work-dir',required=True,type=Path)
 prep.add_argument('--real-root',required=True,type=Path)
 prep.add_argument('--h5-root',required=True,type=Path,action='append',help='Repeat for original and added-sensor packages')
 for name in ['precheck','train','audit']:
  q=sub.add_parser(name)
  q.add_argument('--work-dir',required=True,type=Path)
  if name=='train':
   q.add_argument('--route',choices=['A','B','AB'],default='AB')
   q.add_argument('--resume',action='store_true')
 inf=sub.add_parser('infer',help='Native-resolution five-view MP4 export using packaged or newly trained checkpoints')
 inf.add_argument('--route',choices=['A','B','both'],default='both')
 inf.add_argument('--output',required=True,type=Path,help='New output directory; existing MP4 are never overwritten')
 inf.add_argument('--work-dir',type=Path,help='Use this prepared/trained workspace instead of bundled finals')
 inf.add_argument('--real-root',type=Path)
 inf.add_argument('--h5-root',type=Path,action='append')
 inf.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 inf.add_argument('--scene',action='append',help='Exact scene key; repeat to select a subset of TEST')
 inf.add_argument('--max-frames',type=int,help='Optional preview only; default exports ALL frames')
 a=p.parse_args()
 from common import verify_package
 if a.command=='verify':print(json.dumps(verify_package(ROOT),indent=2));return
 if a.command=='doctor':
  from doctor import doctor
  print(json.dumps(doctor(ROOT,require_cuda=not a.cpu),indent=2));return
 if a.command=='prepare':
  from prepare import prepare
  print(json.dumps(prepare(ROOT,a),indent=2));return
 if a.command=='infer':
  from render import render
  render(ROOT,a);return
 work=a.work_dir.resolve(strict=True)
 spec=json.loads((work/'package_paths.json').read_text(encoding='utf-8'))
 assert Path(spec['package_root']).resolve()==ROOT.resolve(),'Package moved: prepare a new workspace or restore its original path'
 if (work/'pause.request').exists():raise RuntimeError('pause.request retained; inspect before deliberately removing it')
 env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',FUSIONV8_H5_ROOTS=os.pathsep.join(spec['h5_roots']),PYTHONDONTWRITEBYTECODE='1')
 from common import lock_file
 with lock_file(work/'runner.lock'):
  if a.command=='train':
   if a.route=='AB':cmd=[sys.executable,'-u',str(work/'pipeline.py')]
   else:
    ready=work/'reports/PRODUCTION_PRECHECK.json'
    assert ready.exists() and json.loads(ready.read_text())['status']=='passed','Run precheck first'
    cmd=[sys.executable,'-u',str(work/'train_v8.py'),'--route',a.route]
   if a.resume:cmd.append('--resume')
  else:cmd=[sys.executable,'-u',str(work/('precheck_v8.py' if a.command=='precheck' else 'final_training_audit.py'))]
  subprocess.run(cmd,cwd=work,env=env,check=True)

if __name__=='__main__':main()
