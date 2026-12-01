"""Unchanged selected data/objective/optimizer primitives; production orchestration is train_v8.py."""
from pathlib import Path
import argparse, copy, hashlib, json, math, os, random, sys, time, traceback
import numpy as np
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model import FGRFv8
from texture_data import build_data as original_build_data
from disjoint_rawguide_v13 import build_data as real_build_data
from paired_synthetic_v11 import PairedSyntheticDataset
from texture_losses import objective as single_objective
from multiband_temporal_v14 import components, objective as real_objective

PARTS = ('matcher','reconstruction','detail_net','temporal_corrector')
SEED = 2026110415
A_PHASES = [('matcher_warmup','warmup','synthetic_static',300,1e-4),
            ('static_fusion','alpha','synthetic_static',375,2e-4),
            ('static_detail','detail','synthetic_static',375,1e-4),
            ('motion_fusion','alpha','synthetic_motion',375,2e-4),
            ('motion_detail','detail','synthetic_motion',375,1e-4),
            ('real_fusion','alpha','real',750,2e-5),
            ('real_detail','detail','real',750,2e-5)]
B_PHASES = [('matcher_warmup','warmup','real',300,1e-4),
            ('initial_fusion','alpha','real',750,2e-4),
            ('initial_detail','detail','real',750,1e-4),
            ('real_fusion','alpha','real',750,2e-5),
            ('real_detail','detail','real',750,2e-5)]


def dump(path, obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)


def digest(module):
    if module is None:return None
    h=hashlib.sha256()
    for k,v in sorted(module.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sources():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}


def active_parts(model, phase, branch):
    active=({'matcher'} if branch=='warmup' else {'reconstruction'} if branch=='alpha'
            else {'reconstruction','temporal_corrector'} if phase=='real_detail'
            else {'reconstruction','detail_net'})
    return {n for n in active if getattr(model,n) is not None}


def objective(model,batch,branch,halo):
    if branch=='detail' and 'clean' not in batch:
        return real_objective(model,batch,branch,halo,True)
    a={k:v for k,v in batch.items() if not k.startswith('pair_')}
    b={k[5:]:v for k,v in batch.items() if k.startswith('pair_')}
    assert a.keys()==b.keys()
    predictions=[]
    handle=model.register_forward_hook(lambda mod,args,out:predictions.append(out))
    try:
        l0,s0=single_objective(model,a,branch,halo,True)
        l1,s1=single_objective(model,b,branch,halo,True)
    finally:handle.remove()
    loss=.5*(l0+l1);stats={k:.5*(s0[k]+s1[k]) for k in s0}
    if branch=='detail':
        assert len(predictions)==2 and 'clean' in batch
        low,high,coverage=components(*predictions,batch,halo)
        loss=loss+256.*low+8.*high
        stats.update(temporal_consistency=float(low.detach()),temporal_hf_consistency=float(high.detach()),
                     temporal_pair_coverage=coverage,paired_training=True,temporal_weight=256.,temporal_hf_weight=8.)
    return loss,stats


def datasets(cfg,split,route):
    real_cfg=copy.deepcopy(cfg);real_cfg.update(future_targets=True,target_normalization='signed',supervision_policy='separated')
    real,_=real_build_data(real_cfg,split,'real_only')
    if route=='B':return real
    synthetic_cfg=copy.deepcopy(cfg);synthetic_cfg['future_targets']=False
    synthetic,_=original_build_data(synthetic_cfg,split,'sim_then_real')
    return {**real,**{k:PairedSyntheticDataset(synthetic[k]) for k in ['synthetic_static','synthetic_motion']}}


def make_model(cfg,variant):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    return FGRFv8(**{**cfg['model_config'],'temporal_variant':variant}).cuda()


def precision_hooks(model, record):
    handles=[]
    for name,module in model.named_modules():
        if not isinstance(module,torch.nn.Conv2d):continue
        category=('matcher' if name.startswith('matcher.') else 'fusion' if name.startswith('reconstruction.fusion_head.')
                  else 'encode' if name.startswith('reconstruction.') else 'detail' if name.startswith('detail_net.') else 'corrector')
        def observe(module,args,out,category=category):
            expected=torch.float32 if category in ['matcher','encode'] else torch.float16
            enabled=bool(torch.is_autocast_enabled('cuda'))
            assert out.dtype==expected and enabled==(expected==torch.float16),(category,str(out.dtype),enabled)
            r=record.setdefault(category,dict(calls=0,dtype=str(expected),autocast_enabled=enabled));r['calls']+=1
        handles.append(module.register_forward_hook(observe))
    return handles


def get_batch(ds,cursor):
    samples=[];metadata=[]
    for j in range(2):
        epoch,item=divmod(cursor+j,len(ds));ds.set_epoch(epoch)
        batch,meta=ds.item_and_metadata(item);samples.append(batch)
        metadata.append(dict(scene=meta['scene'].name,item=item,epoch=epoch,center=meta['center'],crop=list(meta['crop']),flips=[bool(x) for x in meta['flips']]))
    return {k:v.cuda() for k,v in default_collate(samples).items()},metadata


def optimize(model,batch,branch,halo,opt,scaler,active):
    params=[p for p in model.parameters() if p.requires_grad]
    for attempt in range(12):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss,stats=objective(model,batch,branch,halo)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        gs={}
        for n in PARTS:
            mod=getattr(model,n)
            terms=[] if mod is None else [p.grad.float().square().sum() for p in mod.parameters() if p.grad is not None]
            gs[n]=float(torch.stack(terms).sum().sqrt()) if terms else 0.
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if torch.isfinite(norm) and float(norm)==0:
            scaler.update()
            return None,dict(reason='zero_gradient',loss=float(loss.detach()),stats=stats)
        old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()>=old_scale:break
    else:raise FloatingPointError('12 AMP retries failed')
    assert all(math.isfinite(x) for x in gs.values()) and torch.isfinite(norm) and float(norm)>0
    assert all(gs[n]==0 for n in PARTS if n not in active)
    return dict(loss=float(loss.detach()),stats=stats,gradients=gs,retries=attempt,scale=float(scaler.get_scale())),None


def validation_datasets(cfg,split,route):
    """Use held-out scenes through the same paired objectives, with no augmentation."""
    held=copy.deepcopy(split)
    for domain in ['real','synthetic','synthetic_motion']:
        held[domain]['train']=list(split[domain]['validation'])
        held[domain]['validation']=list(split[domain]['train'])
    options=copy.deepcopy(cfg);options['samples_per_epoch']=cfg['validation_samples']
    result=datasets(options,held,route)
    for ds in result.values():
        current=ds
        while current is not None:
            if hasattr(current,'training'):current.training=False
            if hasattr(current,'epoch'):current.epoch=0
            if hasattr(current,'seed'):current.seed=cfg['seed']+303
            current=getattr(current,'original',None)
    return result

def validate(model,ds,branch,halo,allowed,samples=None):
    """No optimizer, no test scenes, no checkpoint selection, no training RNG change."""
    from train_v8 import rng,restore
    saved=rng();before=digest(model);was_training=model.training
    losses=[];seen=set()
    count=len(ds) if samples is None else samples
    assert count>0 and count%2==0
    try:
        model.eval()
        with torch.no_grad():
            for cursor in range(0,count,2):
                batch,meta=get_batch(ds,cursor)
                names={m['scene'] for m in meta}
                assert names<=set(allowed),names-set(allowed)
                assert not any(any(m['flips']) for m in meta)
                seen|=names
                with torch.autocast('cuda',dtype=torch.float16):loss,stats=objective(model,batch,branch,halo)
                value=float(loss.detach());assert math.isfinite(value)
                losses.append(value)
        assert digest(model)==before,'Validation mutated model'
    finally:
        restore(saved);model.train(was_training)
    return dict(samples=count,mean_objective=sum(losses)/len(losses),scenes=sorted(seen),
                weights_unchanged=True,training_rng_restored=True,test_used=False,
                metric_kind='heldout clean objective' if 'clean' in batch else 'heldout real future-proxy objective')
