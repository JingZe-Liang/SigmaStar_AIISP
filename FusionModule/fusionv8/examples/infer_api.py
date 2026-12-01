"""Low-level API example: caller supplies correctly calibrated packed RAW arrays.

Run from package root. This example only loads a model; it does not run inference
without actual calibrated inputs. The CLI handles scene loading and MP4 export.
"""
from pathlib import Path
import sys,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import torch
from model import FGRFv8
from inference import infer_packed
from calibration_profile import validate_checkpoint_calibration

def load_model(route='A',device='cuda'):
 state=torch.load(ROOT/'weights'/route/'final.pt',map_location='cpu',weights_only=False)
 validate_checkpoint_calibration(state)
 model=FGRFv8(**state['model_config']).to(device)
 model.load_state_dict(state['model'],strict=True)
 return model.eval()

def fuse(model,current,available,device='cuda'):
 """All spatial entries are NumPy arrays, packed RGGB channels, float32.

 current:
   noisy/base/temporal: (4,H/2,W/2), normalized/clipped using per-role calibration
   neighbors_noisy/neighbors_base: (6,4,H/2,W/2), offsets -3,-2,-1,+1,+2,+3
   neighbors_linear_noisy: same shape, signed normalized RAW before clipping
   neighbors_linear_valid: same shape, ADC-validity mask from read_packed_target
   noise_rho: (4,), calibrated per-CFA noise correlation from frozen config
   sensor_id: scalar int64: mis20s1=0,sc450ai=1,sc465sl=2,sc635hai=3
 available: (6,) float32. Boundary neighbors are clamped but marked unavailable.

 Returns (normalized_packed_output, inference_mode_metadata). Output is not RGB;
 use preview_isp.packed_to_mosaic and preview_isp.isp for the fixed display ISP.
 EvidenceLoader(scene,radius=3,noise_profile=...,sensor=...).frame(center)
 constructs these arrays from a validated Scene with per-role RawCalibration.
 """
 return infer_packed(model,current,available,device=device)

if __name__=='__main__':
 print('Use load_model() and fuse() with real calibrated arrays, or fusionv8.py infer --help.')
