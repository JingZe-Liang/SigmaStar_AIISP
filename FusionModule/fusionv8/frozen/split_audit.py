"""Scene keys, package groups, and exact source-frame holdout isolation."""
from collections import Counter
import re
def audit(cfg,split):
    report={'status':'passed','domains':{},'source_video_statistical_independence_claimed':False}
    for key,entries_key in [('synthetic','static_scenes'),('synthetic_motion','motion_scenes')]:
        entries=cfg[entries_key];all_ids={e['id'] for e in entries};used=set();seen_frames={};out={}
        for part in ['train','validation','test']:
            names=split[key][part];assert names and len(names)==len(set(names))
            assert not used&set(names);used|=set(names)
            packages=[e for e in entries if e['id'] in set(names)]
            for name in names:
                m=re.fullmatch(r'(.+)_(\d+)_(\d+)',name);assert m
                for frame in range(int(m[2]),int(m[3])+1):
                    item=(m[1],frame);assert item not in seen_frames
                    seen_frames[item]=part
            out[part]={'segments':len(names),'packages':len(packages),'sensors':dict(Counter(e['sensor'] for e in packages))}
        assert used==all_ids
        report['domains'][key]=out
    assert [report['domains']['synthetic'][p]['packages'] for p in ['train','validation','test']]==[32,4,4]
    assert [report['domains']['synthetic_motion'][p]['packages'] for p in ['train','validation','test']]==[132,16,16]
    used=set()
    for part,n in [('train',14),('validation',1),('test',2)]:
        names=split['real'][part];assert len(names)==len(set(names))==n
        assert not used&set(names);used|=set(names)
    assert len(used)==17
    report.update(real_counts={k:len(v) for k,v in split['real'].items()},
                  whole_source_segments_and_all_sensor_versions_together=True,
                  source_frame_indices_disjoint=True,quasi_static_is_not_strictly_static=True)
    return report
