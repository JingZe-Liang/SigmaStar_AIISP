"""Fixed, selected v16-joint curriculum scaled to A/B 40000 successful updates.

--check uses the same entry point and optimizer with two updates per phase.
It is an implementation/resume check; its weights never seed production.
"""
from pathlib import Path
import argparse, copy, hashlib, json, math, os, random, sys, time
import numpy as np
import torch
import training_lib as lib
from calibration_profile import calibration_profile

ROOT = Path(__file__).resolve().parent
PARTS = lib.PARTS

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def runtime(branch):
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    torch.use_deterministic_algorithms(branch != 'warmup')

def rng():
    return dict(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                python_rng=random.getstate(), numpy_rng=np.random.get_state())

def restore(s):
    torch.set_rng_state(s['torch_rng']); torch.cuda.set_rng_state_all(s['cuda_rng'])
    random.setstate(s['python_rng']); np.random.set_state(s['numpy_rng'])

def cpu(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().clone()
    if isinstance(x, dict): return {k:cpu(v) for k,v in x.items()}
    if isinstance(x, list): return [cpu(v) for v in x]
    if isinstance(x, tuple): return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)

def configure(model, active):
    for n in PARTS:
        for p in getattr(model,n).parameters():
            p.requires_grad_(n in active); p.grad=None

def identity():
    frozen=json.loads((ROOT/'reports/FROZEN_IDENTITY.json').read_text())
    for n,h in frozen['files'].items(): assert sha(ROOT/n)==h, ('Frozen file changed',n)
    for n,h in frozen.get('external_library_files',{}).items():assert sha(Path(n))==h,('Library changed',n)
    return dict(files=frozen['files'], selection_sha256=sha(ROOT/'MODEL_SELECTION.json'))

def save(folder, state):
    temp=folder/'resume.tmp'; torch.save(cpu(state),temp)
    with temp.open('rb') as f: os.fsync(f.fileno())
    if (folder/'resume.pt').exists(): (folder/'resume.pt').replace(folder/'previous.pt')
    temp.replace(folder/'resume.pt')
    if os.name!='nt':
        fd=os.open(folder,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)

def run(args):
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'config.json').read_text()); split=json.loads((ROOT/'splits.json').read_text())
    # Both formal routes must start from the same fresh initialization for this
    # dataset revision; checkpoint restoration still takes precedence below.
    seed=int(cfg.get('initialization_seed', cfg.get('seed', 0)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    phases=cfg['strategy_phases'][args.route]
    assert sum(p['updates'] for p in phases)==40000
    if args.check: phases=[{**p,'updates':2} for p in phases]
    target=sum(p['updates'] for p in phases)
    if not args.check:
        ready=json.loads((ROOT/'reports/PRODUCTION_PRECHECK.json').read_text())
        assert ready['status']=='passed' and ready['identity']==identity()
        inventory=ROOT/'reports/DATA_INVENTORY.json'
        assert sha(inventory)==ready['checks']['data_inventory']['sha256']
        for name,st in json.loads(inventory.read_text()).items():
            actual=Path(name).stat();assert (actual.st_size,actual.st_mtime_ns)==(st['size'],st['mtime_ns']),name
        assert args.run_name is None
    folder=ROOT/('_checks' if args.check else 'runs')/(args.run_name or args.route)
    folder.mkdir(parents=True,exist_ok=True)
    assert not (ROOT/'pause.request').exists() and not (folder/'pause.request').exists(), 'User pause retained'
    model=lib.make_model(cfg,'v8_sensor'); initial=lib.digest(model)
    state=dict(model_class='FGRFv8', format_version=8, calibration_version=8,
        calibration_profile=calibration_profile(), model_config=cfg['model_config'],
        identity=identity(), initial_sha256=initial, route=args.route, production=not args.check,
        phases=phases, step=0, next_phase_index=0, phase_step=0, cursors={'synthetic_static':0,'synthetic_motion':0,'real':0},
        completed_phases=[], validation_records=[], precision={}, skipped=[], sample_sequence=[], train_scenes_seen=[], completed=False, **rng())
    if (folder/'resume.pt').exists():
        assert args.resume, 'Existing progress requires explicit --resume'
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
        assert state['identity']==identity() and state['initial_sha256']==initial
        assert state['route']==args.route and state['phases']==phases and state['production']==(not args.check)
        model.load_state_dict(state['model'],strict=True)
    else:
        assert not args.resume, 'No checkpoint to resume'
        lib.dump(folder/'manifest.json',dict(model_class='FGRFv8',format_version=8,calibration_version=8,
            initial_sha256=initial,route=args.route,phases=phases,identity=identity(),
            initialization='fresh random; no historical/development weights',
            parameter_count=sum(p.numel() for p in model.parameters()), precision_policy=cfg['execution_precision']))
    train=lib.datasets(cfg,split,args.route)
    assert set(train)==({'real'} if args.route=='B' else {'real','synthetic_static','synthetic_motion'})
    validation=lib.validation_datasets(cfg,split,args.route)
    restore(state); hooks=lib.precision_hooks(model,state['precision'])
    def snapshot(opt=None,scaler=None):
        state.update(model=cpu(model.state_dict()),optimizer=None if opt is None else cpu(opt.state_dict()),
                     scaler=None if scaler is None else scaler.state_dict(),**rng())
        save(folder,state)
    def status(kind,**extra):
        lib.dump(folder/'status.json',dict(status=kind,route=args.route,global_update=state['step'],expected_updates=target,
            next_phase_index=state['next_phase_index'],phase_step=state['phase_step'],pid=os.getpid(),time=time.time(),**extra))
    try:
        for index,p in enumerate(phases):
            if index<state['next_phase_index']: continue
            phase,branch,domain,updates,lr=[p[k] for k in ['name','branch','domain','updates','lr']]
            runtime(branch); active=lib.active_parts(model,phase,branch); configure(model,active)
            before={n:lib.digest(getattr(model,n)) for n in PARTS}
            opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=lr,weight_decay=cfg['weight_decay'])
            scaler=torch.amp.GradScaler('cuda',init_scale=512.)
            phase_step=state['phase_step']; maximum={n:0. for n in PARTS}
            if phase_step:
                opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
                before=state['phase_before'];maximum=state['phase_max_gradient']
            while phase_step<updates:
                if (ROOT/'pause.request').exists() or (folder/'pause.request').exists():
                    snapshot(opt,scaler);status('paused');return
                batch,meta=lib.get_batch(train[domain],state['cursors'][domain]);state['cursors'][domain]+=2
                assert ('clean' in batch)==(domain!='real') and ('target_noisy' in batch)==(domain=='real')
                assert args.route!='B' or (domain=='real' and 'clean' not in batch and 'pair_clean' not in batch)
                state['sample_sequence'].append(dict(phase=phase,domain=domain,metadata=meta))
                torch.manual_seed(5100000+state['step']);model.train()
                row,skip=lib.optimize(model,batch,branch,cfg['halo'],opt,scaler,active)
                if skip is not None:
                    state['skipped'].append(dict(phase=phase,metadata=meta,**skip))
                    assert len(state['skipped'])<640, 'Excess zero-gradient batches; preserve and diagnose'
                    continue
                phase_step+=1;state['step']+=1;state['phase_step']=phase_step
                state['train_scenes_seen']=sorted(set(state['train_scenes_seen'])|{m['scene'] for m in meta})
                for n,g in row['gradients'].items():maximum[n]=max(maximum[n],g)
                state.update(phase_before=before,phase_max_gradient=maximum)
                if args.check or phase_step%25==0 or phase_step==updates:
                    event=dict(event='train_step',phase=phase,branch=branch,domain=domain,phase_step=phase_step,
                        step=state['step'],active=sorted(active),metadata=meta,strict_deterministic=branch!='warmup',**row)
                    print(json.dumps(event,allow_nan=False),flush=True)
                    with (folder/'steps.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
                    status('running',phase=phase,domain=domain,phase_total=updates,latest=row)
                boundary=phase_step==updates
                if not boundary and (args.check or phase_step%100==0 or state['step']==args.stop_at): snapshot(opt,scaler)
                if not boundary and state['step']==args.stop_at:status('implementation_check_stopped');return
            after={n:lib.digest(getattr(model,n)) for n in PARTS}
            assert all(before[n]==after[n] for n in PARTS if n not in active)
            assert all(before[n]!=after[n] and math.isfinite(maximum[n]) and maximum[n]>0 for n in active)
            split_key={'real':'real','synthetic_static':'synthetic','synthetic_motion':'synthetic_motion'}[domain]
            allowed=split[split_key]['validation']
            if domain!='real':allowed=[s.name for s in validation[domain].scenes]
            val=lib.validate(model,validation[domain],branch,cfg['halo'],allowed,samples=2 if args.check else None)
            validation_row=dict(phase=phase,domain=domain,step=state['step'],**val)
            state['validation_records'].append(validation_row)
            with (folder/'validation.jsonl').open('a') as f:f.write(json.dumps(validation_row,allow_nan=False)+'\n')
            state['completed_phases'].append(dict(**p,active=sorted(active),before=before,after=after,max_gradient=maximum,
                strict_deterministic=branch!='warmup'))
            state.update(next_phase_index=index+1,phase_step=0)
            snapshot();status('phase_complete',phase=phase)
            del opt,scaler
            if state['step']==args.stop_at:status('implementation_check_stopped');return
        assert state['step']==target and len(state['completed_phases'])==len(phases)
        state['completed']=True;snapshot()
        if not args.check:
            final={k:v for k,v in state.items() if k not in ['optimizer','scaler','sample_sequence','torch_rng','cuda_rng','python_rng','numpy_rng']}
            final['selection']='fixed final schedule; no validation checkpoint search'
            torch.save(final,folder/'final.pt')
        lib.dump(folder/'TRAINING_COMPLETE.json',dict(route=args.route,successful_updates=state['step'],initial_sha256=initial,
            final_sha256=lib.digest(model),completed_phases=state['completed_phases'],precision=state['precision'],
            skipped=state['skipped'],train_scenes_seen=state['train_scenes_seen'],validation_records=state['validation_records'],identity=identity(),
            sample_sequence_sha256=hashlib.sha256(json.dumps(state['sample_sequence'],sort_keys=True).encode()).hexdigest()))
        status('complete')
    except BaseException as e:
        status('failed',error=repr(e));raise
    finally:
        for h in hooks:h.remove()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--route',choices=['A','B'],required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--run-name');p.add_argument('--stop-at',type=int,default=-1)
    a=p.parse_args(); assert a.check or (a.stop_at==-1 and a.run_name is None)
    run(a)
