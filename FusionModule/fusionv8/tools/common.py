from pathlib import Path
from contextlib import contextmanager
import hashlib,json,os,copy

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def save(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=True,indent=2)+'\n',encoding='utf-8');tmp.replace(p)

def verify_package(root):
 manifest=json.loads((root/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
 for name,want in manifest['files'].items():
  p=(root/name).resolve(strict=True);assert p.is_relative_to(root.resolve()) and sha(p)==want,name
 return dict(status='passed',files=len(manifest['files']),model_version=8)

@contextmanager
def lock_file(path):
 f=Path(path).open('a+b');f.write(b'0');f.flush();f.seek(0)
 try:
  if os.name=='nt':
   import msvcrt
   msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
  else:
   import fcntl
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  yield f
 finally:f.close()

def remap_config(root,real_root,h5_roots,test_only=False):
 cfg=json.loads((root/'frozen/config.json').read_text(encoding='utf-8'))
 real_root=Path(real_root).resolve(strict=True)
 h5_roots=[Path(p).resolve(strict=True) for p in h5_roots]
 paths={}
 for allowed in h5_roots:
  for p in allowed.rglob('*.h5'):
   p=p.resolve(strict=True);assert p.is_relative_to(allowed)
   if p.name in paths:assert paths[p.name]==p,('Duplicate HDF5 basename',p.name)
   paths[p.name]=p
 cfg['real_root']=str(real_root)
 cfg['synthetic_root']=str(h5_roots[0])
 split=json.loads((root/'frozen/splits.json').read_text(encoding='utf-8'))
 for key in ['static_scenes','motion_scenes']:
  for e in cfg[key]:
   basename=Path(e['h5']).name
   if test_only and e['id'] not in split['synthetic' if key=='static_scenes' else 'synthetic_motion']['test']:continue
   if basename not in paths:raise FileNotFoundError('Missing required HDF5: '+basename)
   e['h5']=str(paths[basename])
 for group in ['synthetic_sources','motion_sources']:
  for e in cfg[group]:e['root']=str(h5_roots[0])
 return cfg,[str(p) for p in h5_roots]
