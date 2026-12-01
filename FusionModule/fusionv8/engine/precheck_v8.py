"""Data expansion checks for the fixed v8 recipe; no effect evaluation or tuning."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import copy,hashlib,importlib.util,json,math,os,random,shutil,subprocess,sys,time
import h5py
import numpy as np
import torch
import training_lib as lib
from train_v8 import ROOT,identity
from h5_scene import static_scene
from temporal_data_v8 import SENSOR_IDS

BASE=Path(json.loads((ROOT/'package_paths.json').read_text())['package_root'])/'frozen'
FIELDS=('clean','noisy','2dnr','3dnr')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load(p):return torch.load(p,map_location='cpu',weights_only=False)

def equal(a,b,path=''):
    assert type(a)==type(b),(path,type(a),type(b))
    if isinstance(a,torch.Tensor):assert torch.equal(a,b),path
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:equal(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(i))
    else:assert a==b,path

def run(*args):
    with (ROOT/'reports/precheck_commands.log').open('a') as f:
        subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def progress(stage,**extra):
    lib.dump(ROOT/'reports/PRECHECK_PROGRESS.json',dict(stage=stage,time=time.time(),**extra))
    print(json.dumps(dict(stage=stage,**extra)),flush=True)

from portable_precheck_data import data_check


def engineering(cfg,split,frozen):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    report={'checks':{},'identity':frozen}
    # Verify exactly preserved old two-sensor sampling and complete four-sensor coverage.
    spec=importlib.util.spec_from_file_location('previous_texture_data',BASE/'texture_data.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    from texture_data import SynthDataset
    scenes=[SimpleNamespace(sensor=s,name=s+'/'+str(i)) for i in range(32) for s in ['sc465sl','sc450ai']]
    a=object.__new__(old.SynthDataset);a.scenes=scenes
    b=object.__new__(SynthDataset);b.scenes=scenes
    assert all(a.scene_for_item(i).name==b.scene_for_item(i).name for i in range(1000))
    train=lib.datasets(cfg,split,'A');real=lib.datasets(cfg,split,'B')
    assert set(real)=={'real'} and set(train)=={'real','synthetic_static','synthetic_motion'}
    domain_keys={'real':'real','synthetic_static':'synthetic','synthetic_motion':'synthetic_motion'}
    validation=lib.validation_datasets(cfg,split,'A')
    loader_audit={}
    for domain,key in domain_keys.items():
        for part,collection in [('train',train),('validation',validation)]:
            ds0=collection[domain]
            names={s.name for s in ds0.scenes}
            if domain=='real':expected=set(split[key][part])
            else:
                ek='static_scenes' if domain=='synthetic_static' else 'motion_scenes'
                expected={e['sensor']+'/'+e['id'] for e in cfg[ek] if e['id'] in set(split[key][part])}
            assert names==expected,(domain,part,names^expected)
            loader_audit[domain+'/'+part]={'scene_count':len(names),'names':sorted(names)}
    ds=train['synthetic_motion']
    assert len(ds.scenes)==132
    names=[ds.scene_for_item(i).name for i in range(len(ds))]
    assert set(names)=={s.name for s in ds.scenes}
    counts=Counter(ds.scene_for_item(i).sensor for i in range(len(ds)))
    assert counts==Counter({s:250 for s in cfg['motion_sensor_order']})
    report['checks']['sampler']={'all_132_motion_train_packages_covered':True,'samples_per_1000':dict(counts),'B_domains':list(real)}
    report['checks']['actual_train_validation_reader']=loader_audit
    fixtures={};sample_rows=[]
    wanted={(s,scene) for s in ['mis20s1','sc635hai'] for scene in ['HoneyBee_001_030','RaceNight_001_030']}
    visited=set()
    for item in range(len(ds)):
        scene=ds.scene_for_item(item)
        if (scene.sensor,scene.source_scene) not in wanted or scene.name in visited:continue
        visited.add(scene.name)
        batch,meta=ds.item_and_metadata(item)
        assert int(batch['sensor_id'])==SENSOR_IDS[scene.sensor] and int(batch['pair_sensor_id'])==SENSOR_IDS[scene.sensor]
        assert torch.equal(batch['noise_rho'],torch.tensor(cfg['noise_profiles']['synthetic'][scene.sensor],dtype=torch.float32))
        assert torch.equal(batch['neighbors_linear_noisy'].clamp(0,1),batch['neighbors_noisy'])
        assert all(torch.isfinite(v).all() for v in batch.values())
        assert tuple(batch['clean'].shape)==(4,304,304) and 'target_noisy' not in batch
        # Compare actual paired loader normalization with direct source field reads and flips.
        top,left,size=meta['crop'];center=meta['center']
        with h5py.File(scene.path,'r') as h:
            for key,field in [('clean','clean'),('base','2dnr'),('temporal','3dnr')]:
                for prefix,c in [('',center),('pair_',center+1)]:
                    raw=h[field][c,2*top:2*(top+size),2*left:2*(left+size)]
                    packed=np.stack([raw[0::2,0::2],raw[0::2,1::2],raw[1::2,0::2],raw[1::2,1::2]]).astype(np.float32)
                    cal=scene.role_calibration[key];packed=np.clip((packed-cal['black'])/(cal['white']-cal['black']),0,1)
                    for axis,flip in zip([-1,-2],meta['flips']):
                        if flip:packed=np.flip(packed,axis).copy()
                    assert np.array_equal(packed,batch[prefix+key].numpy()),(scene.name,key,prefix)
        fixtures[scene.name]={k:(v[...,24:72,24:72] if v.ndim>=3 else v)[None].cpu() for k,v in batch.items() if not k.startswith('pair_') and k!='clean'}
        sample_rows.append({'item':item,'scene':scene.name,'sensor_id':int(batch['sensor_id']),'rho':batch['noise_rho'].tolist(),'center':center,'crop':list(meta['crop']),'black':scene.role_calibration['base']['black']})
        if len(sample_rows)==4:break
    assert len(sample_rows)==4
    report['checks']['new_sensor_actual_reader_normalization']=sample_rows
    # Four new sensor/scene batches run through a real AMP optimization update.
    optimization=[]
    for row in sample_rows:
        model=lib.make_model(cfg,'v8_sensor')
        from train_v8 import configure,runtime
        active=lib.active_parts(model,'motion_detail','detail');configure(model,active);runtime('detail')
        before={n:lib.digest(getattr(model,n)) for n in lib.PARTS};precision={};hooks=lib.precision_hooks(model,precision)
        # Repeating one item to form batch2 is a bounded engineering fixture, never formal data sampling.
        batch,_=ds.item_and_metadata(row['item'])
        batch={k:torch.stack([v,v]).cuda() for k,v in batch.items()}
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=cfg['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',init_scale=512.)
        event,skip=lib.optimize(model,batch,'detail',cfg['halo'],opt,scaler,active)
        assert skip is None and all(math.isfinite(g) for g in event['gradients'].values())
        after={n:lib.digest(getattr(model,n)) for n in lib.PARTS}
        assert all((before[n]!=after[n])==(n in active) for n in lib.PARTS)
        assert all(event['gradients'][n]>0 for n in active)
        optimization.append({'scene':row['scene'],'active':sorted(active),'event':event,'precision':precision})
        for h in hooks:h.remove()
        del model,batch,opt,scaler;torch.cuda.empty_cache()
    report['checks']['new_sensor_AMP_optimization']=optimization
    progress('new_sensor_reader_sampler_optimization_passed')
    fixture=ROOT/'_checks/added_fixture.pt';fixture.parent.mkdir(exist_ok=True);torch.save(fixtures,fixture)
    for tag,root in [('previous',BASE),('current',ROOT)]:
        run(ROOT/'golden_capture.py','--root',root,'--class-name','FGRFv8','--state',BASE/'runs/A/final.pt','--fixture',fixture,'--output',ROOT/'_checks'/('golden_'+tag+'.pt'))
    equal(load(ROOT/'_checks/golden_previous.pt'),load(ROOT/'_checks/golden_current.pt'))
    report['checks']['packaged_frozen_vs_portable_all_outputs_FP32_AMP_exact']=True
    progress('new_sensor_golden_passed')
    # The real trainer entry point: warmup saved once; strict postwarmup restarts.
    resume={}
    for route in ['A','B']:
        run(ROOT/'train_v8.py','--route',route,'--check','--run-name',route+'_seed','--stop-at',2)
        for tag in ['continuous','split']:
            dest=ROOT/'_checks'/(route+'_'+tag);dest.mkdir()
            for n in ['resume.pt','manifest.json']:shutil.copy2(ROOT/'_checks'/(route+'_seed')/n,dest/n)
        run(ROOT/'train_v8.py','--route',route,'--check','--run-name',route+'_continuous','--resume')
        total=2*len(cfg['strategy_phases'][route])
        for stop in range(3,total+1):run(ROOT/'train_v8.py','--route',route,'--check','--run-name',route+'_split','--resume','--stop-at',stop)
        run(ROOT/'train_v8.py','--route',route,'--check','--run-name',route+'_split','--resume')
        c=load(ROOT/'_checks'/(route+'_continuous')/'resume.pt');s=load(ROOT/'_checks'/(route+'_split')/'resume.pt')
        equal(c,s);assert s['completed'] and s['step']==total
        resume[route]={'updates':total,'all_state_bit_exact':True,'phases':s['completed_phases']}
        pause=ROOT/'_checks'/(route+'_split')/'pause.request';pause.write_text('implementation pause control')
        r=subprocess.run([sys.executable,str(ROOT/'train_v8.py'),'--route',route,'--check','--run-name',route+'_split','--resume'],capture_output=True)
        assert r.returncode!=0 and pause.exists()
    report['checks']['actual_CLI_postwarmup_resume']=resume
    report['status']='passed';report['smoke_weights_used_for_production']=False
    report['limitations']=['Engineering fixtures only, not efficacy evaluation or independent statistical tests.',
        'CUDA matcher warmup nondeterminism retained; no bitwise warmup or OS-crash recovery certification.',
        'MIS20S1/SC635HAI source/operator proxy limitations retained; no native sensor-operator equivalence claimed.',
        'CityAlley quasi-static only; source-video-level statistical independence is not claimed.']
    lib.dump(ROOT/'reports/PRODUCTION_PRECHECK_ENGINEERING.json',report)
    return report

def main():
    assert not (ROOT/'pause.request').exists(),'User pause retained'
    cfg=json.loads((ROOT/'config.json').read_text());split=json.loads((ROOT/'splits.json').read_text());frozen=identity()
    assert not (ROOT/'runs/A/resume.pt').exists() and not (ROOT/'runs/B/resume.pt').exists()
    progress('data_precheck')
    inventory=data_check(cfg,split,frozen)
    progress('engineering_precheck')
    report=engineering(cfg,split,frozen)
    model=lib.make_model(cfg,'v8_sensor');initial=lib.digest(model)
    assert initial=='845cfb3d42654cf5b737f50a1badc866318f01eff415889bec32c231b071641e'
    assert identity()==frozen
    assert shutil.disk_usage(ROOT).free>1024**3
    result={'status':'passed','identity':frozen,'initial_sha256':initial,'hdf5_count':204,'static_h5_count':40,'motion_h5_count':164,'static_semantics':'user_authorized_quasi_static',
        'added_hdf5_count':62,'real_metadata_matches_packaged_baseline':True,'portable_relocation_precheck':True,'engineering_precheck_passed':True,
        'checks':{'data_inventory':{'path':str(ROOT/'reports/DATA_INVENTORY.json'),'sha256':sha(ROOT/'reports/DATA_INVENTORY.json')},
            'engineering':{'path':str(ROOT/'reports/PRODUCTION_PRECHECK_ENGINEERING.json'),'sha256':sha(ROOT/'reports/PRODUCTION_PRECHECK_ENGINEERING.json')}},
        'smoke_weights_used_for_production':False,'time':time.time()}
    lib.dump(ROOT/'reports/PRODUCTION_PRECHECK.json',result);progress('passed',initial_sha256=initial)

if __name__=='__main__':main()
