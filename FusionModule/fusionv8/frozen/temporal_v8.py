"""Trainable signed evidence correction on an unchanged v7 anchor."""
import torch
from torch import nn
import torch.nn.functional as F
from multiscale import DetailReconstruction, bounded_features, resize


def temporal_statistics(observations, weights, offsets, rho):
    """AR(1) conditional variance approximation, not an independence claim.

    observations: B,N,4,H,W; weights B,N,1,H,W; rho B,4.
    Statistics use only selected support RAW. Fixed-pattern noise is outside
    this dynamic covariance model and is recorded as a calibration limitation.
    """
    y=observations.float();w=weights.float()
    total=w.sum(1).clamp_min(1e-8)
    normalized=w/total[:,None]
    mean=(normalized*y).sum(1)
    distance=(offsets[:,None]-offsets[None,:]).abs()
    covariance=rho.float().clamp(0,.95)[:,:,None,None].pow(distance[None,None])
    # Explicit pair loop avoids a full B,N,N,C,H,W tensor at full resolution.
    factor=torch.zeros_like(mean)
    for i in range(y.shape[1]):
        for j in range(y.shape[1]):
            factor=factor+normalized[:,i]*normalized[:,j]*covariance[:,:,i,j,None,None]
    scatter=(normalized*(y-mean[:,None]).square()).sum(1)
    variance=F.avg_pool2d(scatter,7,1,3,count_include_pad=False)
    variance_mean=variance*factor/(1-factor).clamp_min(.05)
    neff=torch.where(total>1e-7,1/factor.clamp_min(1/y.shape[1]),torch.zeros_like(factor))
    features=torch.cat((torch.log1p(variance_mean.clamp_min(0)/1e-6)/8,
                        neff.mean(1,keepdim=True)/y.shape[1],
                        rho[:,:,None,None].expand_as(mean)),1)
    return mean,variance_mean,neff,features


class SignedEvidenceCorrection(nn.Module):
    """Per-CFA signed, noise-conditioned band weights; zero-init anchor identity.

    Current 2DNR/3DNR, temporal 2DNR and low-only linear RAW have separate
    roles. No correction is inferred from an unobserved clean target or made
    proportional to edge strength alone. Support and static masks apply to all
    paths, including the bounded offset. Fixed-pattern ambiguity remains.
    """
    def __init__(self,channels=48,maximum=.03,sensor_calibration=False):
        super().__init__();self.maximum=maximum
        self.sensor_calibration=sensor_calibration
        self.coefficients=nn.Parameter(torch.zeros(4,4,8) if sensor_calibration else torch.zeros(4,8))
        self.condition=nn.Sequential(nn.Conv2d(channels+10,32,1),nn.SiLU(),nn.Conv2d(32,32,1))
        nn.init.zeros_(self.condition[-1].weight);nn.init.zeros_(self.condition[-1].bias)

    def forward(self,anchor,base,temporal,mean_raw,mean_base,confidence,noise_features,features,safe,low_window,sensor_id=None,return_components=False):
        context=torch.cat((features.float(),noise_features.float(),confidence.float()),1)
        condition=self.condition(context).float().reshape(anchor.shape[0],4,8,*anchor.shape[-2:])
        if self.sensor_calibration:
            if sensor_id is None or sensor_id.shape!=(anchor.shape[0],):raise ValueError('Explicit sensor metadata required')
            if sensor_id.dtype!=torch.long or (sensor_id<0).any() or (sensor_id>=4).any():raise ValueError('Invalid sensor metadata')
            logits=self.coefficients[sensor_id][:,:,:,None,None]+.1*condition
        else:
            logits=self.coefficients[None,:,:,None,None]+.1*condition
        beta=2*torch.tanh(logits)
        high=torch.zeros_like(anchor,dtype=torch.float32)
        low=torch.zeros_like(anchor,dtype=torch.float32)
        for index,observation in enumerate([base,temporal,mean_base]):
            discrepancy=observation.float()-anchor.float()
            smoothed=F.avg_pool2d(discrepancy,7,1,3,count_include_pad=False)
            high=high+beta[:,:,2*index]*(discrepancy-smoothed)
            low=low+beta[:,:,2*index+1]*smoothed
        # RAW contributes only a signed low-frequency estimate. Its noisy
        # high band was the measured failure path under real supervision.
        raw_low=F.avg_pool2d(mean_raw.float()-anchor.float(),7,1,3,count_include_pad=False)
        low=low+beta[:,:,6]*raw_low
        # A separate small signed black-level correction cannot overwhelm RAW.
        low=confidence.float()*(low+.002*torch.tanh(logits[:,:,7]))
        low=self.maximum*torch.tanh(low/self.maximum)
        low=low_window*F.avg_pool2d(low,15,1,7,count_include_pad=False)
        high=self.maximum*torch.tanh(high/self.maximum)
        high=high-F.avg_pool2d(high,7,1,3,count_include_pad=False)
        high=safe*confidence.float()*high
        return (high,low) if return_components else high+low


