"""Unclipped linear RAW targets, with explicit physical ADC censoring.

Input normalization is deliberately unchanged. Negative black-subtracted RAW
values are legitimate noisy measurements, not invalid samples. Physical ADC
saturation is excluded; this cannot remove censoring bias near the ADC limits.
"""
import numpy as np


def read_packed_target(path, width, height, calibration, crop=None):
    if hasattr(path, 'read_crop'):
        frame = path.read_crop(crop)
    else:
        frame = np.memmap(path, dtype='<u2', mode='r', shape=(height, width))
        if crop is not None:
            top, left, size = crop
            frame = frame[2*top:2*(top+size), 2*left:2*(left+size)]
    packed = np.stack((frame[0::2, 0::2], frame[0::2, 1::2],
                       frame[1::2, 0::2], frame[1::2, 1::2]))
    code = packed.astype(np.float32) / float(1 << calibration.shift)
    target = (code-calibration.black)/(calibration.white-calibration.black)
    valid = (code > 0) & (code < calibration.white)
    return np.ascontiguousarray(target), np.ascontiguousarray(valid, dtype=np.float32)


def separated_target(batch):
    """Per-CFA target and reliability. Never called by model.forward.

    Geometry is selected using neighboring 2DNR guides, not target RAW values.
    The physical saturation mask is target-dependent and must be disclosed.
    """
    import torch
    import torch.nn.functional as F
    difference = (batch['target_guide']-batch['base'][:, None]).abs().mean(2, keepdim=True)
    shape = difference.shape
    difference = F.avg_pool2d(difference.flatten(0, 1), 5, 1, 2,
                             count_include_pad=False).reshape(shape)
    weights = (difference <= .003).float()*torch.exp(-difference/.003)
    weights = weights*batch['target_valid'].float()
    denominator = weights.sum(1)
    target = (batch['target_noisy'].float()*weights).sum(1)/denominator.clamp_min(1e-6)
    mask = ((weights > 0).sum(1) >= 2).float()*(denominator/weights.shape[1]).clamp(0, 1)
    return target, mask
