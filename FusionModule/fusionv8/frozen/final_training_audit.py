"""Audit both actual fixed-schedule training runs and immutable identities."""
import hashlib,json,math
from pathlib import Path
import torch
import training_lib as lib
from train_v8 import ROOT,identity

def main():
    frozen=identity();cfg=json.loads((ROOT/'config.json').read_text());pre=json.loads((ROOT/'reports/PRODUCTION_PRECHECK.json').read_text())
    assert pre['identity']==frozen and pre['status']=='passed'
    inventory=ROOT/'reports/DATA_INVENTORY.json'
    assert hashlib.sha256(inventory.read_bytes()).hexdigest()==pre['checks']['data_inventory']['sha256']
    for name,st in json.loads(inventory.read_text()).items():
        actual=Path(name).stat();assert (actual.st_size,actual.st_mtime_ns)==(st['size'],st['mtime_ns']),name
    split=json.loads((ROOT/'splits.json').read_text())
    from split_audit import audit
    split_report=audit(cfg,split)
    reports={}
    for route in ['A','B']:
        folder=ROOT/'runs'/route;row=json.loads((folder/'status.json').read_text());m=json.loads((folder/'manifest.json').read_text())
        assert row['status']=='complete' and row['global_update']==40000
        assert m['initial_sha256']==pre['initial_sha256'] and m['identity']==frozen
        records=json.loads((folder/'TRAINING_COMPLETE.json').read_text())
        assert records['successful_updates']==40000 and records['identity']==frozen
        assert len(records['completed_phases'])==len(cfg['strategy_phases'][route])
        for phase,expected in zip(records['completed_phases'],cfg['strategy_phases'][route]):
            assert all(phase[k]==v for k,v in expected.items())
            for part in lib.PARTS:
                active=part in phase['active']
                assert (phase['before'][part]!=phase['after'][part])==active
                assert math.isfinite(phase['max_gradient'][part]) and (phase['max_gradient'][part]>0)==active
        if route=='B':assert all(p['domain']=='real' for p in records['completed_phases'])
        validation=records['validation_records']
        assert len(validation)==len(cfg['strategy_phases'][route])
        for val,phase in zip(validation,cfg['strategy_phases'][route]):
            assert val['phase']==phase['name'] and val['domain']==phase['domain']
            assert val['samples']==cfg['validation_samples'] and math.isfinite(val['mean_objective'])
            assert val['weights_unchanged'] and val['training_rng_restored'] and not val['test_used']
            domain=phase['domain'];key={'real':'real','synthetic_static':'synthetic','synthetic_motion':'synthetic_motion'}[domain]
            allowed=set(split[key]['validation'])
            if domain!='real':
                ek='static_scenes' if domain=='synthetic_static' else 'motion_scenes'
                allowed={e['sensor']+'/'+e['id'] for e in cfg[ek] if e['id'] in allowed}
            assert set(val['scenes'])<=allowed

        for category in ['matcher','encode','fusion','detail','corrector']:
            prec=records['precision'][category];expected='torch.float32' if category in ['matcher','encode'] else 'torch.float16'
            assert prec['calls']>0 and prec['dtype']==expected and prec['autocast_enabled']==(expected=='torch.float16')
        logs=[json.loads(x) for x in (folder/'steps.jsonl').read_text().splitlines()]
        assert logs and all(math.isfinite(x['loss']) and any(g>0 for g in x['gradients'].values()) and all(math.isfinite(g) for g in x['gradients'].values()) for x in logs)
        if route=='A':
            seen={m['scene'].split('/')[0] for x in logs if x['domain']=='synthetic_motion' for m in x['metadata']}
            assert seen==set(cfg['motion_sensor_order']),('Motion sensor omitted',seen)
        else:
            assert all(x['domain']=='real' for x in logs)
        weights={}
        for name in ['resume.pt','final.pt']:
            path=folder/name;s=torch.load(path,map_location='cpu',weights_only=False)
            assert s['completed'] and s['step']==40000 and s['identity']==frozen
            assert s['format_version']==s['calibration_version']==8 and s['model_class']=='FGRFv8'
            assert s['initial_sha256']==pre['initial_sha256'] and all(torch.isfinite(v).all() for v in s['model'].values())
            if name=='resume.pt':
                for event in s['sample_sequence']:
                    domain=event['domain'];key={'real':'real','synthetic_static':'synthetic','synthetic_motion':'synthetic_motion'}[domain]
                    allowed=set(split[key]['train'])
                    if domain!='real':
                        ek='static_scenes' if domain=='synthetic_static' else 'motion_scenes'
                        allowed={e['sensor']+'/'+e['id'] for e in cfg[ek] if e['id'] in allowed}
                    assert all(meta['scene'] in allowed for meta in event['metadata'])
            weights[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        reports[route]=dict(updates=40000,initial_sha256=m['initial_sha256'],weights=weights,all_real=route=='B',logged_updates=len(logs))
    assert reports['A']['initial_sha256']==reports['B']['initial_sha256']
    result=dict(status='passed',model_class='FGRFv8',format_version=8,calibration_version=8,strategies=reports,
        frozen_identity=frozen,same_fresh_initialization=True,same_actual_execution_precision=True,split_audit=split_report,heldout_validation_no_optimizer=True,test_used_for_training_or_selection=False,
        scientific_limitations=json.loads((ROOT/'MODEL_SELECTION.json').read_text())['limitations'])
    lib.dump(ROOT/'reports/FINAL_TRAINING_AUDIT.json',result);print(json.dumps(dict(status='passed',updates_per_route=40000)))
if __name__=='__main__':main()
