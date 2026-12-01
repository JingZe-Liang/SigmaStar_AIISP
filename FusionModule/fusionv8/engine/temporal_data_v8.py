"""Target-only future observations outside the unchanged seven-frame input.

The target validity guide excludes the target RAW itself. Remaining statistical
dependence must be measured; disjoint frame indices alone are not a proof.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from data import read_packed,RawCalibration
from raw_target_v8 import read_packed_target

SENSOR_IDS={'mis20s1':0,'sc450ai':1,'sc465sl':2,'sc635hai':3}

class FutureTargetDataset(Dataset):
    def __init__(self,original,offsets=(24,28,32,36),noise_profiles=None,target_normalization='signed',linear_evidence=False):
        self.original=original
        self.offsets=tuple(offsets)
        self.noise_profiles=noise_profiles or {}
        self.scenes=original.scenes
        self.training=original.training
        self.epoch=0
        self.use_separated_target=True
        assert target_normalization in ('signed','clipped')
        self.target_normalization=target_normalization
        self.linear_evidence=linear_evidence
        assert min(self.offsets)>original.radius+1
        assert len(set(self.offsets))==len(self.offsets)
        for s in self.scenes:
            if s.count<=max(self.offsets)+original.radius+1:
                raise ValueError('Scene too short for target separation: '+s.name)

    def __len__(self):return len(self.original)
    def set_epoch(self,epoch):self.epoch=epoch;self.original.set_epoch(epoch)

    def __getitem__(self,item):
        ds=self.original
        rng=np.random.default_rng(ds.seed+(self.epoch if self.training else 0)*ds.samples+item)
        scene=self.scenes[item%len(self.scenes)]
        center=int(rng.integers(ds.radius,scene.count-max(self.offsets)-1))
        size=ds.crop_size+2*ds.halo
        top=int(rng.integers(0,scene.height//2-size+1));left=int(rng.integers(0,scene.width//2-size+1))
        crop=(top,left,size)
        def read(group,i,cal):return read_packed(group[i],scene.width,scene.height,cal,crop)
        offsets=[o for o in range(-ds.radius,ds.radius+1) if o]
        targets=[read_packed_target(scene.noisy[center+o],scene.width,scene.height,scene.noisy_calibration,crop) for o in self.offsets]
        target_values=np.stack([a for a,_ in targets])
        if self.target_normalization=='clipped':target_values=np.clip(target_values,0,1)
        result=dict(noisy=read(scene.noisy,center,scene.noisy_calibration),
            base=read(scene.base,center,scene.base_calibration),
            temporal=read(scene.temporal,center,scene.temporal_calibration),
            neighbors_noisy=np.stack([read(scene.noisy,center+o,scene.noisy_calibration) for o in offsets]),
            neighbors_base=np.stack([read(scene.base,center+o,scene.base_calibration) for o in offsets]),
            target_noisy=target_values,
            target_valid=np.stack([v for _,v in targets]),
            target_guide=np.stack([.5*(read(scene.base,center+o-1,scene.base_calibration)+read(scene.base,center+o+1,scene.base_calibration)) for o in self.offsets]))
        if self.linear_evidence:
            linear=[read_packed_target(scene.noisy[center+o],scene.width,scene.height,scene.noisy_calibration,crop) for o in offsets]
            result['neighbors_linear_noisy']=np.stack([a for a,_ in linear])
            result['neighbors_linear_valid']=np.stack([v for _,v in linear])
        if self.training and rng.random()<.5:result={k:np.flip(v,-1).copy() for k,v in result.items()}
        if self.training and rng.random()<.5:result={k:np.flip(v,-2).copy() for k,v in result.items()}
        sensor=scene.name.split('/')[0]
        result['noise_rho']=np.array(self.noise_profiles.get(sensor,[0.,0.,0.,0.]),dtype=np.float32)
        result={k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in result.items()}
        result['sensor_id']=torch.tensor(SENSOR_IDS[sensor],dtype=torch.long)
        result['use_separated_target']=torch.tensor(self.use_separated_target)
        return result


class NoiseConditionedDataset(Dataset):
    def __init__(self,original,noise_profiles=None,linear_evidence=False):
        self.original=original;self.scenes=original.scenes
        self.noise_profiles=noise_profiles or {}
        self.linear_evidence=linear_evidence
    def __len__(self):return len(self.original)
    def scene_for_item(self,item):
        return self.original.scene_for_item(item) if hasattr(self.original,"scene_for_item") else self.scenes[item%len(self.scenes)]
    def set_epoch(self,epoch):self.original.set_epoch(epoch)
    def __getitem__(self,item):
        result=self.original[item]
        if hasattr(self.original,'scene_for_item'):scene=self.original.scene_for_item(item)
        else:scene=self.scenes[item%len(self.scenes)]
        if self.linear_evidence:
            ds=self.original
            assert hasattr(ds,'scene_for_item'),'Linear synthetic evidence requires the authoritative SynthDataset sampler'
            rng=np.random.default_rng(ds.seed+(ds.epoch if ds.training else 0)*ds.samples+item)
            center=int(rng.choice(scene.valid_centers)) if hasattr(scene,'valid_centers') else int(rng.integers(ds.radius,scene.count-ds.radius))
            size=ds.crop_size+2*ds.halo
            top,left=int(rng.integers(scene.height//2-size+1)),int(rng.integers(scene.width//2-size+1))
            cal=RawCalibration(**scene.role_calibration['noisy'])
            linear=[read_packed_target(scene.paths['noisy'][center+o],scene.width,scene.height,cal,(top,left,size)) for o in range(-ds.radius,ds.radius+1) if o]
            extra={'neighbors_linear_noisy':np.stack([a for a,_ in linear]),'neighbors_linear_valid':np.stack([v for _,v in linear])}
            if ds.training and rng.random()<.5:extra={k:np.flip(v,-1).copy() for k,v in extra.items()}
            if ds.training and rng.random()<.5:extra={k:np.flip(v,-2).copy() for k,v in extra.items()}
            # Same scene/center/crop/flips as the existing input, not new frames.
            assert np.array_equal(np.clip(extra['neighbors_linear_noisy'],0,1),result['neighbors_noisy'].numpy())
            result.update({k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in extra.items()})
        sensor=getattr(scene,'sensor',scene.name.split('/')[0])
        result['noise_rho']=torch.tensor(self.noise_profiles.get(sensor,[0.,0.,0.,0.]),dtype=torch.float32)
        result['sensor_id']=torch.tensor(SENSOR_IDS[sensor],dtype=torch.long)
        return result


def condition_datasets(train,val,cfg):
    profiles=cfg.get('noise_profiles',{})
    for collection in [train,val]:
        for domain,ds in list(collection.items()):
            if domain=='real' and cfg.get('future_targets',False):
                collection[domain]=FutureTargetDataset(ds,tuple(cfg.get('future_target_offsets',[24,28,32,36])),profiles.get('real',{}),cfg.get('target_normalization','signed'),cfg.get('linear_evidence',False))
                collection[domain].use_separated_target=(cfg.get('supervision_policy','separated')=='separated')
            else:
                collection[domain]=NoiseConditionedDataset(ds,profiles.get('real' if domain=='real' else 'synthetic',{}),cfg.get('linear_evidence',False))
    return train,val
