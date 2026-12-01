"""Separate-process selected development vs production computation capture."""
from pathlib import Path
import argparse,json,sys
import torch
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--class-name',required=True)
p.add_argument('--state',required=True);p.add_argument('--fixture',required=True);p.add_argument('--output',required=True);a=p.parse_args()
sys.path.insert(0,a.root)
from model import __dict__ as models
torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
cfg=json.loads((Path(a.root)/'config.json').read_text())
m=models[a.class_name](**{**cfg['model_config'],'temporal_variant':'v8_sensor'}).cuda().eval()
s=torch.load(a.state,map_location='cpu',weights_only=False);m.load_state_dict(s['model'],strict=True)
rows=torch.load(a.fixture,map_location='cpu',weights_only=False);out={}
for name,batch in rows.items():
 b={k:v.cuda() for k,v in batch.items()};support=b['base'].new_tensor([[[1,0,1,0,1,0],[0,1,0,1,0,1]]]).expand(b['base'].shape[0],-1,-1)
 for amp in [False,True]:
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=amp):r=m(b,support=support)
  out[name+('_amp' if amp else '_fp32')]={k:v.cpu() for k,v in r.items() if isinstance(v,torch.Tensor)}
torch.save(out,a.output)
print(json.dumps(dict(status='captured',cases=len(out))))
