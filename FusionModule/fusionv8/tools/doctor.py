import sys,importlib,importlib.metadata,json
from common import verify_package

def doctor(root,require_cuda=True):
 result=verify_package(root)
 assert sys.version_info>=(3,10),'Python 3.10 or newer is required'
 versions={}
 for name in ['torch','numpy','cv2','h5py','imageio_ffmpeg']:
  mod=importlib.import_module(name);versions[name]=mod.__version__
 import torch,imageio_ffmpeg,subprocess
 assert tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))>=(2,4),'PyTorch>=2.4 is required; use the recorded 2.11 CUDA12.8 environment for reproduction'
 if require_cuda:assert torch.cuda.is_available(),'CUDA PyTorch/GPU required for training; use --cpu only for CPU inference'
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-version'],capture_output=True,check=True)
 result.update(python=sys.version,versions=versions,cuda_available=torch.cuda.is_available(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
 # Load both supplied finals on CPU and match every tensor strictly to the model.
 sys.path.insert(0,str(root/'engine'))
 from model import FGRFv8
 from calibration_profile import validate_checkpoint_calibration
 for route in ['A','B']:
  checkpoint=torch.load(root/'weights'/route/'final.pt',map_location='cpu',weights_only=False)
  validate_checkpoint_calibration(checkpoint)
  assert checkpoint['step']==40000 and checkpoint['route']==route and checkpoint['completed']
  model=FGRFv8(**checkpoint['model_config']);model.load_state_dict(checkpoint['model'],strict=True)
  assert all(torch.isfinite(t).all() for t in model.state_dict().values())
 result['both_final40000_loaded_strict_finite']=True
 return result
