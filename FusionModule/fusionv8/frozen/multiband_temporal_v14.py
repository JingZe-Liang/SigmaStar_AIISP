"""Static paired output consistency in low and complementary high bands."""
import torch
import torch.nn.functional as F
from temporal_consistency_v11 import objective as old_objective

HF_TEMPORAL_WEIGHT=8.0

def components(a,b,batch,halo):
 agreement=F.avg_pool2d((batch['base'].float()-batch['pair_base'].float()).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)<=.003
 mask=(a['static_mask'].float()*b['static_mask'].float()*agreement.float()).detach()
 eroded=1-F.max_pool2d((mask<=.99).float(),15,1,7)
 safe=(mask*eroded)[...,halo:-halo,halo:-halo]
 difference=a['output'].float()-b['output'].float()
 def energy(x):
  x=x[...,halo:-halo,halo:-halo];expanded=torch.broadcast_to(safe,x.shape)
  return .5*((x*(3795./32.))**2*expanded).sum()/expanded.sum().clamp_min(1)
 low=energy(F.avg_pool2d(difference,15,1,7,count_include_pad=False))
 high=sum(energy(difference-F.avg_pool2d(difference,s,1,s//2,count_include_pad=False)) for s in [3,7])/2
 return low,high,float((safe>0).float().mean())

def objective(model,batch,branch,halo,deterministic=False):
 if not any(k.startswith('pair_') for k in batch):return old_objective(model,batch,branch,halo,deterministic)
 predictions=[];handle=model.register_forward_hook(lambda mod,args,out:predictions.append(out))
 try:loss,stats=old_objective(model,batch,branch,halo,deterministic)
 finally:handle.remove()
 assert len(predictions)==2
 low,high,coverage=components(*predictions,batch,halo)
 loss=loss+HF_TEMPORAL_WEIGHT*high
 stats.update(temporal_hf_consistency=float(high.detach()),temporal_hf_weight=HF_TEMPORAL_WEIGHT,temporal_hf_weighted_consistency=float((HF_TEMPORAL_WEIGHT*high).detach()))
 return loss,stats
