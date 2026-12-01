"""Matched adjacent real TRAIN pairs and low-band output variance regularizer.

Uses static/photometric input masks; no clean data or future target as input.
"""
import numpy as np
import torch
import torch.nn.functional as F
from temporal_data_v8 import FutureTargetDataset,SENSOR_IDS
from data import read_packed
from raw_target_v8 import read_packed_target
from texture_data import build_data as original_build_data
from texture_losses import objective as original_objective

class PairedFutureTargetDataset(FutureTargetDataset):
    def item_and_metadata(self,item):
        ds=self.original
        rng=np.random.default_rng(ds.seed+(self.epoch if self.training else 0)*ds.samples+item)
        scene=self.scenes[item%len(self.scenes)]
        # Both centers and all future +/-1 guides remain inside the sequence.
        center=int(rng.integers(ds.radius,scene.count-max(self.offsets)-2))
        size=ds.crop_size+2*ds.halo
        top=int(rng.integers(0,scene.height//2-size+1));left=int(rng.integers(0,scene.width//2-size+1));crop=(top,left,size)
        flips=(self.training and rng.random()<.5,self.training and rng.random()<.5)
        offsets=[o for o in range(-ds.radius,ds.radius+1) if o]
        def frame(c):
            def read(paths,i,cal):return read_packed(paths[i],scene.width,scene.height,cal,crop)
            targets=[read_packed_target(scene.noisy[c+o],scene.width,scene.height,scene.noisy_calibration,crop) for o in self.offsets]
            linear=[read_packed_target(scene.noisy[c+o],scene.width,scene.height,scene.noisy_calibration,crop) for o in offsets]
            result=dict(noisy=read(scene.noisy,c,scene.noisy_calibration),base=read(scene.base,c,scene.base_calibration),temporal=read(scene.temporal,c,scene.temporal_calibration),
                neighbors_noisy=np.stack([read(scene.noisy,c+o,scene.noisy_calibration) for o in offsets]),neighbors_base=np.stack([read(scene.base,c+o,scene.base_calibration) for o in offsets]),
                neighbors_linear_noisy=np.stack([a for a,_ in linear]),neighbors_linear_valid=np.stack([v for _,v in linear]),
                target_noisy=np.stack([a for a,_ in targets]),target_valid=np.stack([v for _,v in targets]),
                target_guide=np.stack([.5*(read(scene.base,c+o-1,scene.base_calibration)+read(scene.base,c+o+1,scene.base_calibration)) for o in self.offsets]))
            assert np.array_equal(np.clip(result['neighbors_linear_noisy'],0,1),result['neighbors_noisy'])
            for axis,flip in zip([-1,-2],flips):
                if flip:result={k:np.flip(v,axis).copy() for k,v in result.items()}
            sensor=scene.name.split('/')[0]
            result={k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in result.items()}
            result['noise_rho']=torch.tensor(self.noise_profiles[sensor],dtype=torch.float32)
            result['sensor_id']=torch.tensor(SENSOR_IDS[sensor],dtype=torch.long)
            result['use_separated_target']=torch.tensor(True)
            return result
        primary,adjacent=frame(center),frame(center+1)
        return {**primary,**{'pair_'+k:v for k,v in adjacent.items()}},dict(scene=scene,center=center,crop=crop,flips=flips)
    def __getitem__(self,item):return self.item_and_metadata(item)[0]

def build_data(cfg,split,route):
    train,val=original_build_data(cfg,split,route)
    if route=='real_only':
        assert set(train)=={'real'} and cfg['future_targets'] and cfg['target_normalization']=='signed'
        old=train['real'];assert isinstance(old,FutureTargetDataset)
        train['real']=PairedFutureTargetDataset(old.original,old.offsets,old.noise_profiles,'signed',True)
    return train,val

def objective(model,batch,branch,halo,deterministic=False):
    if not any(k.startswith('pair_') for k in batch):return original_objective(model,batch,branch,halo,deterministic)
    assert branch=='detail' and 'clean' not in batch and 'pair_clean' not in batch
    primary={k:v for k,v in batch.items() if not k.startswith('pair_')}
    adjacent={k[5:]:v for k,v in batch.items() if k.startswith('pair_')}
    assert primary.keys()==adjacent.keys() and 'target_noisy' in primary
    predictions=[]
    handle=model.register_forward_hook(lambda mod,args,out:predictions.append(out))
    try:
        # Same support partition at both centers; no partition randomness in
        # the temporal difference. Both experimental models use this rule.
        loss0,stats0=original_objective(model,primary,branch,halo,True)
        loss1,stats1=original_objective(model,adjacent,branch,halo,True)
    finally:handle.remove()
    assert len(predictions)==2
    a,b=predictions
    agreement=F.avg_pool2d((primary['base'].float()-adjacent['base'].float()).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)<=.003
    mask=(a['static_mask'].float()*b['static_mask'].float()*(agreement.float())).detach()
    eroded=1-F.max_pool2d((mask<=.99).float(),15,1,7)
    safe=(mask*eroded)[...,halo:-halo,halo:-halo]
    # For a static scene, .5 E[(y_t-y_t+1)^2] estimates a lag-one noise
    # component, not total variance or independent observations. It is an
    # auxiliary objective; validation must reject blur/bias/colour regression.
    difference=F.avg_pool2d(a['output'].float()-b['output'].float(),15,1,7,count_include_pad=False)[...,halo:-halo,halo:-halo]
    expanded=torch.broadcast_to(safe,difference.shape)
    consistency=.5*((difference*(3795./32.))**2*expanded).sum()/expanded.sum().clamp_min(1)
    loss=.5*(loss0+loss1)+256.0*consistency
    stats={k:.5*(stats0[k]+stats1[k]) for k in stats0}
    stats.update(temporal_consistency=float(consistency.detach()),temporal_pair_coverage=float((safe>0).float().mean()),paired_training=True,temporal_weight=256.0,temporal_weighted_consistency=float((256.0*consistency).detach()))
    return loss,stats
