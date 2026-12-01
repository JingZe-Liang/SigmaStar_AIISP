"""Metadata-aware signed RAW inference; full frame first, OOM-only tiling."""
import numpy as np
import torch
from preview_isp import Loader
from raw_target_v8 import read_packed_target
from temporal_data_v8 import SENSOR_IDS

class EvidenceLoader(Loader):
    def __init__(self,scene,radius,noise_profile,sensor):
        super().__init__(scene,radius)
        if sensor not in SENSOR_IDS:raise ValueError('Explicit supported sensor required')
        self.sensor=sensor; self.noise_profile=np.asarray(noise_profile,dtype=np.float32)
        if self.noise_profile.shape!=(4,):raise ValueError('Per-CFA rho required')
    def frame(self,center):
        current,available=super().frame(center)
        indices=[min(max(center+i,0),self.scene.count-1) for i in range(-self.radius,self.radius+1) if i]
        raw=[read_packed_target(self.scene.noisy[i],self.scene.width,self.scene.height,self.scene.noisy_calibration) for i in indices]
        current.update(neighbors_linear_noisy=np.stack([x for x,_ in raw]),
            neighbors_linear_valid=np.stack([v for _,v in raw]),noise_rho=self.noise_profile.copy(),
            sensor_id=np.asarray(SENSOR_IDS[self.sensor],dtype=np.int64))
        return current,available

def infer_packed(model,current,available,device='cuda',tile_size=256,overlap=64,halo=96,force_tiles=False):
    device=torch.device(device);h,w=current['base'].shape[-2:];n=len(available)
    required={'sensor_id','noise_rho','neighbors_linear_noisy','neighbors_linear_valid'}
    if not required<=current.keys():raise ValueError('v8 requires sensor/rho/signed RAW/ADC metadata')
    if np.asarray(current['sensor_id']).shape!=() or np.asarray(current['noise_rho']).shape!=(4,):raise ValueError('Invalid metadata shape')
    support=np.stack((available*(np.arange(n)%2==0),available*(np.arange(n)%2==1)))[None]
    spatial={k for k,v in current.items() if np.asarray(v).ndim>=3 and np.asarray(v).shape[-2:]==(h,w)}
    def region(top,left,bottom,right):
        batch={k:torch.from_numpy(np.array(v[...,top:bottom,left:right] if k in spatial else v,copy=True,order='C'))[None].to(device) for k,v in current.items()}
        batch['neighbor_available']=torch.from_numpy(available[None]).to(device)
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            result=model(batch,support=torch.from_numpy(support).to(device))['output'][0].float()
        if not torch.isfinite(result).all():raise FloatingPointError('Nonfinite inference')
        return result.cpu().numpy()
    if not force_tiles:
        try:return region(0,0,h,w),dict(mode='fullframe',tiles=0)
        except torch.cuda.OutOfMemoryError:pass
        torch.cuda.empty_cache()
    stride=tile_size-overlap
    if stride<=0:raise ValueError('Invalid overlap')
    def starts(length):return sorted(set(list(range(0,max(1,length-tile_size+1),stride))+[max(0,length-tile_size)]))
    result=np.zeros_like(current['base'],dtype=np.float32);weights=np.zeros((h,w),dtype=np.float32);count=0
    for top in starts(h):
        for left in starts(w):
            bottom,right=min(top+tile_size,h),min(left+tile_size,w)
            t,l,b,r=max(0,top-halo),max(0,left-halo),min(h,bottom+halo),min(w,right+halo)
            prediction=region(t,l,b,r)[:,top-t:bottom-t,left-l:right-l]
            weight=np.maximum(np.hanning(bottom-top+2)[1:-1,None]*np.hanning(right-left+2)[None,1:-1],1e-4).astype(np.float32)
            result[:,top:bottom,left:right]+=prediction*weight;weights[top:bottom,left:right]+=weight;count+=1
    assert np.all(weights>0)
    return result/weights[None],dict(mode='forced_check_tiles' if force_tiles else 'oom_overlap_blend',tiles=count,tile_size=tile_size,overlap=overlap,halo=halo)
