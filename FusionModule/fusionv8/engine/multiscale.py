"""Shared current-frame features and support-isolated multiscale RAW reconstruction."""
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(incoming,outgoing,3,padding=1),nn.SiLU(),nn.Conv2d(outgoing,outgoing,3,padding=1),nn.SiLU())
    def forward(self,x):return self.layers(x)

class ResidualBlock(nn.Module):
    def __init__(self,c):super().__init__();self.block=Block(c,c)
    def forward(self,x):return x+.1*self.block(x)

def resize(x,reference):return F.interpolate(x,size=reference.shape[-2:],mode='bilinear',align_corners=False)

def bounded_features(x):
    # Cap hidden feature RMS across channels at each pixel. No spatial statistics
    # or RAW signal normalization: base/temporal frequency amplitudes stay intact.
    # Compute the scale in fp32 to avoid overflow when AMP activations grow.
    y=x.float()
    scale=y.square().mean(1,keepdim=True).clamp_min(1.).rsqrt()
    return (y*scale).to(x.dtype)
def bands(x):
    a=F.avg_pool2d(x,3,1,1,count_include_pad=False)
    b=F.avg_pool2d(x,7,1,3,count_include_pad=False)
    return torch.stack((b,a-b,x-a),dim=1)

class Reconstruction(nn.Module):
    def __init__(self,channels=48,deep_blocks=4):
        super().__init__();c=channels
        self.base_stem=Block(4,c//2);self.temporal_stem=Block(4,c//2);self.noisy_stem=Block(4,c//3)
        self.encode1=nn.Sequential(Block(c+c//3+4,c),ResidualBlock(c),ResidualBlock(c))
        self.down2=nn.Conv2d(c,2*c,3,2,1)
        self.encode2=nn.Sequential(ResidualBlock(2*c),ResidualBlock(2*c))
        self.down3=nn.Conv2d(2*c,4*c,3,2,1)
        self.encode3=nn.Sequential(*[ResidualBlock(4*c) for _ in range(deep_blocks)])
        self.decode2=Block(6*c,2*c);self.decode1=Block(3*c,c)
        self.fusion_head=nn.Sequential(nn.Conv2d(c+1,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,3,1))
        nn.init.zeros_(self.fusion_head[-1].weight);nn.init.zeros_(self.fusion_head[-1].bias)
    def encode(self,noisy,base,temporal):
        with torch.autocast(device_type=noisy.device.type,enabled=False):
            return self._encode_fp32(noisy.float(),base.float(),temporal.float())
    def _encode_fp32(self,noisy,base,temporal):
        x=torch.cat((self.base_stem(base),self.temporal_stem(temporal),self.noisy_stem(noisy),temporal-base),1)
        first=bounded_features(self.encode1(x));second=bounded_features(self.encode2(F.silu(self.down2(first))));third=bounded_features(self.encode3(F.silu(self.down3(second))))
        mid=bounded_features(self.decode2(torch.cat((resize(third,second),second),1)))
        fine=bounded_features(self.decode1(torch.cat((resize(mid,first),first),1)))
        return fine,second,third
    def fuse(self,features,base,temporal,reliability):
        gates=torch.sigmoid(self.fusion_head(torch.cat((features[0],reliability.to(features[0].dtype)),1)))
        delta=(gates.float().unsqueeze(2)*bands((temporal-base).float())).sum(1)
        return gates,delta

class DetailReconstruction(nn.Module):
    def __init__(self,channels=48,maximum=.03):
        super().__init__();c=channels;self.maximum=maximum
        self.aux1=Block(25,c);self.aux2=nn.Conv2d(c,2*c,3,2,1);self.aux3=nn.Conv2d(2*c,4*c,3,2,1)
        self.deep=Block(8*c,128);self.middle=Block(128+4*c,64);self.fine=Block(64+2*c+4,c)
        self.head=nn.Conv2d(c,8,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        with torch.no_grad():self.head.bias[:4].fill_(-2.)
    @staticmethod
    def highpass(x):return x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
    def forward(self,fused,base,temporal,aggregate_noisy,aggregate_base,confidence,features):
        # Only this support group's observations enter its auxiliary path.
        difference=aggregate_noisy-fused
        aux=bounded_features(self.aux1(torch.cat((fused,base,temporal,aggregate_noisy,aggregate_base,self.highpass(difference),confidence),1)))
        mid=bounded_features(F.silu(self.aux2(aux)));deep=bounded_features(F.silu(self.aux3(mid)))
        out=bounded_features(self.deep(torch.cat((features[2],deep),1)))
        out=bounded_features(self.middle(torch.cat((resize(out,mid),features[1],mid),1)))
        out=bounded_features(self.fine(torch.cat((resize(out,aux),features[0],aux,fused),1)))
        gain,correction=self.head(out).float().chunk(2,1)
        evidence=torch.sigmoid(gain)*difference.float()+.01*torch.tanh(correction)
        detail=self.maximum*torch.tanh(self.highpass(evidence)/self.maximum)
        return confidence.float()*detail
