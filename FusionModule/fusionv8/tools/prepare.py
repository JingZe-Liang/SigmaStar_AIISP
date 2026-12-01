from pathlib import Path
import shutil,json,time
from common import remap_config,verify_package,sha,save

def prepare(root,args):
 verify_package(root)
 work=args.work_dir.resolve()
 assert not work.exists(),'Use a NEW workspace; existing progress is never overwritten'
 assert not work.is_relative_to(root/'frozen') and not work.is_relative_to(root/'engine')
 cfg,h5_roots=remap_config(root,args.real_root,args.h5_root)
 work.mkdir(parents=True)
 for p in (root/'engine').iterdir():
  if p.is_file():shutil.copy2(p,work/p.name)
 for name in ['splits.json','calibration.json','MODEL_SELECTION.json']:
  shutil.copy2(root/'frozen'/name,work/name)
 cfg['experiment']=work.name
 save(work/'config.json',cfg)
 spec=dict(package_root=str(root),h5_roots=h5_roots,real_root=cfg['real_root'],created_unix=time.time(),scope='Independent relocated run; original model/objective/curriculum unchanged')
 save(work/'package_paths.json',spec)
 (work/'reports').mkdir()
 files={p.name:sha(p) for p in sorted(work.iterdir()) if p.is_file()}
 save(work/'reports/FROZEN_IDENTITY.json',dict(version=1,experiment=work.name,files=files,external_library_files={},external_scope_note='Portable execution identity; not original server deployment identity or external-library recertification'))
 return dict(status='prepared',work_dir=str(work),training_started=False,successful_updates_per_route=40000,phases_A=[p['updates'] for p in cfg['strategy_phases']['A']],phases_B=[p['updates'] for p in cfg['strategy_phases']['B']],next_step='precheck')
