"""Adjacent clean TRAIN pairs for same-weight A confirmation, no future targets.

Sampler owns scene/center/crop/flips; every role and signed ADC evidence uses
that single selection. Validation is deliberately left on the original reader.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from data import RawCalibration,read_packed
from raw_target_v8 import read_packed_target
from temporal_data_v8 import NoiseConditionedDataset,SENSOR_IDS
from texture_data import build_data as original_build_data

class PairedSyntheticDataset(Dataset):
    def __init__(self,conditioned):
        assert isinstance(conditioned,NoiseConditionedDataset)
        self.original=conditioned.original
        self.scenes=self.original.scenes
        self.noise_profiles=conditioned.noise_profiles
        candidates={s.name:list(s.valid_centers) if hasattr(s,'valid_centers') else list(range(self.original.radius,s.count-self.original.radius)) for s in self.scenes}
        self.valid_pairs={s.name:[c for c in candidates[s.name] if c+1 in set(candidates[s.name])] for s in self.scenes}
        assert all(self.valid_pairs.values())
    def __len__(self):return len(self.original)
    def set_epoch(self,epoch):self.original.set_epoch(epoch)
    def scene_for_item(self,item):return self.original.scene_for_item(item)
    def item_and_metadata(self,item):
        ds=self.original;s=ds.scene_for_item(item)
        rng=np.random.default_rng(ds.seed+(ds.epoch if ds.training else 0)*ds.samples+item)
        center=int(rng.choice(self.valid_pairs[s.name]))
        size=ds.crop_size+2*ds.halo
        top,left=int(rng.integers(s.height//2-size+1)),int(rng.integers(s.width//2-size+1))
        crop=(top,left,size)
        flips=(ds.training and rng.random()<.5,ds.training and rng.random()<.5)
        offsets=[o for o in range(-ds.radius,ds.radius+1) if o]
        def frame(c):
            def read(role,i):return read_packed(s.paths[role][i],s.width,s.height,RawCalibration(**s.role_calibration[role]),crop)
            result={role:read(role,c) for role in ['noisy','base','temporal']}
            result['neighbors_noisy']=np.stack([read('noisy',c+o) for o in offsets])
            result['neighbors_base']=np.stack([read('base',c+o) for o in offsets])
            linear=[read_packed_target(s.paths['noisy'][c+o],s.width,s.height,RawCalibration(**s.role_calibration['noisy']),crop) for o in offsets]
            result.update(neighbors_linear_noisy=np.stack([x for x,_ in linear]),neighbors_linear_valid=np.stack([v for _,v in linear]))
            raw=s.clean[c,2*top:2*(top+size),2*left:2*(left+size)]
            packed=np.stack([raw[0::2,0::2],raw[0::2,1::2],raw[1::2,0::2],raw[1::2,1::2]]).astype(np.float32)
            cal=s.role_calibration['clean'];assert cal['shift']==0
            result['clean']=np.clip((packed-cal['black'])/(cal['white']-cal['black']),0,1)
            assert np.array_equal(np.clip(result['neighbors_linear_noisy'],0,1),result['neighbors_noisy'])
            for axis,flip in zip([-1,-2],flips):
                if flip:result={k:np.flip(v,axis).copy() for k,v in result.items()}
            result={k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in result.items()}
            result['sensor_id']=torch.tensor(SENSOR_IDS[s.sensor],dtype=torch.long)
            result['noise_rho']=torch.tensor(self.noise_profiles[s.sensor],dtype=torch.float32)
            return result
        a,b=frame(center),frame(center+1)
        assert not any(k.startswith('target') for k in a)
        return {**a,**{'pair_'+k:v for k,v in b.items()}},dict(scene=s,center=center,crop=crop,flips=flips)
    def __getitem__(self,item):return self.item_and_metadata(item)[0]

def build_data(cfg,split,route):
    train,val=original_build_data(cfg,split,route)
    assert route=='sim_then_real'
    assert not cfg['future_targets']
    train['synthetic_static']=PairedSyntheticDataset(train['synthetic_static'])
    return train,val
