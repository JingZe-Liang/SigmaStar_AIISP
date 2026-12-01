"""Relocation-aware data checks. Historical mtimes are not portable identities."""
from pathlib import Path
import json,hashlib,os
import h5py,numpy as np

def data_check(cfg,split,frozen):
 from train_v8 import ROOT,identity
 from data import discover
 from split_audit import audit
 import training_lib as lib
 from precheck_v8 import progress,sha
 package=Path(json.loads((ROOT/'package_paths.json').read_text())['package_root'])
 reference=json.loads((package/'frozen/config.json').read_text())
 # Only the storage locations and experiment label may change.
 def normalized(c):
  import copy
  c=copy.deepcopy(c)
  for k in ['real_root','synthetic_root','experiment']:c.pop(k,None)
  for group in ['static_scenes','motion_scenes']:
   for e in c[group]:e['h5']=Path(e['h5']).name
  for group in ['synthetic_sources','motion_sources']:
   for e in c[group]:e['root']='<relocated>'
  return c
 assert normalized(cfg)==normalized(reference),'Only storage remapping is supported'
 assert (ROOT/'splits.json').read_bytes()==(package/'frozen/splits.json').read_bytes()
 report=audit(cfg,split);lib.dump(ROOT/'reports/SPLIT_AUDIT.json',report)
 prior=json.loads((package/'frozen/reports/DATA_INVENTORY.json').read_text())
 known={Path(p).name:v for p,v in prior.items() if p.endswith('.h5')}
 entries=cfg['static_scenes']+cfg['motion_scenes'];assert len(entries)==204
 allowed=[Path(p).resolve(strict=True) for p in os.environ['FUSIONV8_H5_ROOTS'].split(os.pathsep)]
 inventory={};rows=[]
 for index,e in enumerate(entries):
  p=Path(e['h5']).resolve(strict=True);assert any(p.is_relative_to(r) for r in allowed)
  digest=sha(p);assert digest==known[p.name]['sha256'],p.name
  with h5py.File(p,'r') as h:
   assert set(h.keys())=={'clean','noisy','2dnr','3dnr'}
   meta=json.loads(h.attrs['metadata']);assert meta['sensor']==e['sensor'] and meta['calibration']==e['calibration'] and meta['shape']==e['shape']
   for field in h:assert h[field].shape==tuple(e['shape']) and h[field].dtype==np.dtype('<u2')
  st=p.stat();inventory[str(p)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=digest)
  rows.append(dict(path=str(p),sha256=digest))
  if (index+1)%20==0:progress('hashing_hdf5',checked=index+1,total=204)
 real=Path(cfg['real_root']).resolve(strict=True);scenes={s.name:s for s in discover(real)}
 assert set(scenes)==set(sum((split['real'][k] for k in ['train','validation','test']),[]))
 baseline=json.loads((package/'frozen/evidence/PRIOR_REAL_ROOT_BASELINE.json').read_text())['files']
 oldroot=Path(reference['real_root'])
 baseline={Path(n).relative_to(oldroot).as_posix():v for n,v in baseline.items()}
 raw_count=0
 for s in scenes.values():
  meta=s.path/'scene.json';key=meta.relative_to(real).as_posix()
  assert sha(meta)==baseline[key]['sha256'],key
  for p in [meta]+[p for role in ['noisy','base','temporal'] for p in getattr(s,role)]:
   p=p.resolve(strict=True);assert p.is_relative_to(real)
   st=p.stat();inventory[str(p)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns)
   if p.suffix=='.raw':raw_count+=1
 lib.dump(ROOT/'reports/DATA_INVENTORY.json',inventory)
 lib.dump(ROOT/'reports/PACKAGE_SHA_VERIFICATION.json',dict(status='passed',hdf5=204,rows=rows,all_HDF5_SHA_equal_packaged_formal_inventory=True,real_metadata_SHA_equal_original=True,real_RAW_count=raw_count,real_RAW_full_SHA_compared_to_original=False,relocated_mtimes_captured_for_this_run=True))
 return inventory
