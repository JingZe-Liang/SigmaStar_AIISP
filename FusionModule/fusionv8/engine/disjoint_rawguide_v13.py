"""Direct RAW supervision guides disjoint from both centers' input/target union.

This repairs an explicit guide provenance concern only. Physical target ADC
masking and naturally correlated observations can still bias supervision.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from temporal_consistency_v11 import build_data as original_build_data
from raw_target_v8 import read_packed_target

GUIDE_PAIRS=((22,26),(26,30),(30,34),(34,35))

class DisjointRawGuideDataset(Dataset):
 def __init__(self,paired):self.original=paired;self.scenes=paired.scenes
 def __len__(self):return len(self.original)
 def set_epoch(self,epoch):self.original.set_epoch(epoch)
 def item_and_metadata(self,item):
  batch,meta=self.original.item_and_metadata(item);scene=meta['scene'];c=meta['center']
  input_ids=set(range(c-3,c+5));target_ids={center+o for center in [c,c+1] for o in self.original.offsets}
  indices={c+o for pair in GUIDE_PAIRS for o in pair}
  assert not indices&(input_ids|target_ids) and max(indices)<scene.count
  frames={}
  for i in sorted(indices):
   raw,_=read_packed_target(scene.noisy[i],scene.width,scene.height,scene.noisy_calibration,meta['crop'])
   frames[i]=F.avg_pool2d(torch.from_numpy(raw)[None],5,1,2,count_include_pad=False)[0]
  guide=torch.stack([.5*(frames[c+a]+frames[c+b]) for a,b in GUIDE_PAIRS])
  for axis,flip in zip([-1,-2],meta['flips']):
   if flip:guide=guide.flip(axis)
  batch['target_guide']=guide.contiguous();batch['pair_target_guide']=guide.clone().contiguous()
  return batch,{**meta,'raw_guide_indices':sorted(indices),'joint_target_indices':sorted(target_ids),'joint_input_indices':sorted(input_ids)}
 def __getitem__(self,item):return self.item_and_metadata(item)[0]

def build_data(cfg,split,route):
 train,val=original_build_data(cfg,split,route)
 if route=='real_only' and cfg.get('supervision_guide_policy','original_2DNR')=='disjoint_RAW':
  train['real']=DisjointRawGuideDataset(train['real'])
 return train,val
