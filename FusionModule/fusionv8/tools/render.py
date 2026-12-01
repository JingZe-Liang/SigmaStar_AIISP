"""Exact frozen inference/ISP, configurable paths, native-resolution five-view MP4."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib
import numpy as np,torch,cv2,imageio_ffmpeg
from common import remap_config,save,sha,verify_package,lock_file

def scenes(cfg,split):
 from data import discover,RawCalibration
 from h5_scene import static_scene
 from preview_isp import Scene
 result=[]
 for domain,key in [('synthetic','static_scenes'),('synthetic_motion','motion_scenes')]:
  entries={(e['id'],e['sensor']):e for e in cfg[key]}
  for name in split[domain]['test']:
   for sensor in sorted(s for n,s in entries if n==name):
    source=static_scene(entries[name,sensor]);cal=source.role_calibration
    scene=Scene(domain+'/'+sensor+'/'+name,source.path,source.width,source.height,RawCalibration(**cal['noisy']),RawCalibration(**cal['base']),RawCalibration(**cal['temporal']),source.paths['noisy'],source.paths['base'],source.paths['temporal'])
    result.append((scene,domain,sensor,Path(domain)/sensor/name))
 real={s.name:s for s in discover(Path(cfg['real_root']))}
 for n in split['real']['test']:result.append((real[n],'real',n.split('/')[0],Path('real')/n))
 return result

class Encoder:
 def __init__(self,path,w,h,fps,reports):
  assert not path.exists(),path
  self.path=path;self.size=(w,h);self.fps=fps;self.count=0
  token=hashlib.sha256(str(path).encode()).hexdigest();self.partial=reports/(token+'.partial.mp4')
  assert not self.partial.exists(),self.partial
  self.log=(reports/(token+'.log')).open('wb')
  kw={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
  self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s:v',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(self.partial)],stdin=subprocess.PIPE,stderr=self.log,**kw)
 def write(self,frame):
  assert frame.dtype==np.uint8 and frame.shape==(self.size[1],self.size[0],3)
  self.proc.stdin.write(np.ascontiguousarray(frame).tobytes());self.count+=1
 def finish(self):
  self.proc.stdin.close();assert self.proc.wait()==0,self.path;self.log.close()
  cap=cv2.VideoCapture(str(self.partial));assert cap.isOpened()
  assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))==self.size[0] and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==self.size[1]
  assert abs(cap.get(cv2.CAP_PROP_FPS)-self.fps)<.01
  count=0
  while cap.read()[0]:count+=1
  cap.release();assert count==self.count,(self.path,count,self.count)
  self.partial.replace(self.path)
  return dict(path=str(self.path),sha256=sha(self.path),bytes=self.path.stat().st_size,frames=count,width=self.size[0],height=self.size[1],fps=self.fps,full_decode_verified=True)
 def abort(self):
  if self.proc.poll() is None:
   self.proc.terminate()
   try:self.proc.wait(timeout=20)
   except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
  if self.proc.stdin:self.proc.stdin.close()
  self.log.close()

def label(view,text):
 view=view.copy();h=max(36,view.shape[0]//24)
 cv2.rectangle(view,(0,0),(min(view.shape[1],int(len(text)*h*.6+30)),h+12),(0,0,0),-1)
 cv2.putText(view,text,(12,h),cv2.FONT_HERSHEY_SIMPLEX,h/36,(255,255,255),max(1,h//24),cv2.LINE_AA)
 return view

def render(root,args):
 verify_package(root)
 torch.set_num_threads(4);cv2.setNumThreads(2)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
 if args.device=='cuda':assert torch.cuda.is_available(),'CUDA unavailable; explicitly use --device cpu for slow CPU inference'
 source=args.work_dir.resolve(strict=True) if args.work_dir else root/'engine'
 sys.path.insert(0,str(source))
 if args.work_dir:
  cfg=json.loads((source/'config.json').read_text());split=json.loads((source/'splits.json').read_text())
  spec=json.loads((source/'package_paths.json').read_text());roots=spec['h5_roots']
  assert args.real_root is None and args.h5_root is None,'Prepared workspace already binds data paths'
 else:
  assert args.real_root and args.h5_root,'Provide --real-root and --h5-root, or --work-dir'
  cfg,roots=remap_config(root,args.real_root,args.h5_root,test_only=True)
  split=json.loads((root/'frozen/splits.json').read_text())
 os.environ['FUSIONV8_H5_ROOTS']=os.pathsep.join(roots)
 from model import FGRFv8
 from inference import EvidenceLoader,infer_packed
 from preview_isp import isp,packed_to_mosaic,wb_gains,fixed_scale
 from calibration_profile import validate_checkpoint_calibration
 routes=['A','B'] if args.route=='both' else [args.route]
 models={};weights={}
 audit=json.loads((root/'frozen/reports/FINAL_TRAINING_AUDIT.json').read_text())
 for route in routes:
  path=(source/'runs'/route/'final.pt') if args.work_dir else root/'weights'/route/'final.pt'
  weightsha=sha(path);state=torch.load(path,map_location='cpu',weights_only=False)
  validate_checkpoint_calibration(state)
  assert state['model_class']=='FGRFv8' and state['route']==route and state['completed'] and state['step']==40000
  assert state['model_config']==cfg['model_config']
  if not args.work_dir:assert weightsha==audit['strategies'][route]['weights']['final.pt']
  else:
   from train_v8 import identity
   assert state['identity']==identity()
  model=FGRFv8(**state['model_config']).to(args.device);model.load_state_dict(state['model'],strict=True);model.eval()
  assert all(torch.isfinite(v).all() for v in model.state_dict().values())
  models[route]=model;weights[route]=dict(path=str(path),sha256=weightsha)
 jobs=scenes(cfg,split)
 if args.scene:
  assert set(args.scene)<={s.name for s,*_ in jobs},'Unknown TEST scene key'
  jobs=[j for j in jobs if j[0].name in args.scene]
 if args.max_frames is not None:assert args.max_frames>0
 out=args.output.resolve();reports=out.parent/(out.name+'_reports')
 assert not out.exists(),'Use a NEW output directory; completed files are never overwritten'
 assert not reports.exists(),'Use a NEW output name; prior reports/partials exist'
 out.mkdir(parents=True);reports.mkdir()
 manifest=dict(status='running',weights=weights,device=args.device,scene_count=len(jobs),preview_only=args.max_frames is not None,full_native_resolution=True,fps_policy=dict(real=30,synthetic=10),comparison_layout=[['RAW','2DNR'],['3DNR','fusion']],scenes=[])
 with lock_file(reports/'render.lock'):
  try:
   for scene,domain,sensor,rel in jobs:
    if (reports/'pause.request').exists() or (args.work_dir and (source/'pause.request').exists()):raise RuntimeError('User pause retained')
    count=scene.count if args.max_frames is None else min(args.max_frames,scene.count)
    fps=30 if domain=='real' else 10;scale=fixed_scale(scene,min(scene.count,32));gains=wb_gains(scene)
    profile=cfg['noise_profiles']['real' if domain=='real' else 'synthetic'][sensor]
    loader=EvidenceLoader(scene,cfg['radius'],profile,sensor)
    enc={};modes={r:{} for r in routes}
    for route in routes:
     folder=out/route/rel;folder.mkdir(parents=True)
     for key in ['originalRAW','2DNR','3DNR','fusion','compare_4panel']:
      w,h=(scene.width*2,scene.height*2) if key=='compare_4panel' else (scene.width,scene.height)
      enc[route,key]=Encoder(folder/(key+'.mp4'),w,h,fps,reports)
    try:
     for center in range(count):
      if (reports/'pause.request').exists():raise RuntimeError('User pause retained')
      current,available=loader.frame(center)
      views={k:isp(packed_to_mosaic(current[v]),gains,scale) for k,v in [('originalRAW','noisy'),('2DNR','base'),('3DNR','temporal')]}
      upper=np.concatenate([label(views['originalRAW'],'Original RAW'),label(views['2DNR'],'2DNR')],axis=1)
      for route,model in models.items():
       prediction,mode=infer_packed(model,current,available,device=args.device)
       fused=isp(packed_to_mosaic(prediction),gains,scale)
       modes[route][mode['mode']]=modes[route].get(mode['mode'],0)+1
       for key,view in views.items():enc[route,key].write(view)
       enc[route,'fusion'].write(fused)
       lower=np.concatenate([label(views['3DNR'],'3DNR'),label(fused,'FGRFv8 '+route)],axis=1)
       enc[route,'compare_4panel'].write(np.concatenate([upper,lower],axis=0))
      if center==0 or (center+1)%10==0 or center+1==count:
       status=dict(status='running',scene=scene.name,frame=center+1,frames=count,time=time.time());save(reports/'status.json',status);print(json.dumps(status),flush=True)
     files={k:e.finish() for k,e in enc.items()}
    except BaseException:
     for e in enc.values():e.abort()
     raise
    for route in routes:
     manifest['scenes'].append(dict(route=route,scene=scene.name,frames=count,scale=scale,wb_gains=gains.tolist(),inference_modes=modes[route],files=[files[route,k] for k in ['originalRAW','2DNR','3DNR','fusion','compare_4panel']]))
    save(reports/'manifest.json',manifest)
   manifest['status']='complete';save(reports/'manifest.json',manifest)
   save(reports/'status.json',dict(status='complete',mp4_count=len(manifest['scenes'])*5,time=time.time()))
  except BaseException as e:
   import traceback
   save(reports/'status.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc()));raise
 print(json.dumps(dict(status='complete',output=str(out),reports=str(reports),mp4_count=len(manifest['scenes'])*5)))
