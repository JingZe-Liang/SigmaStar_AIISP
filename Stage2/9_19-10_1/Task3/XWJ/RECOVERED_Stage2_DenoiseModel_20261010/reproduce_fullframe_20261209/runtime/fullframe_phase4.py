"""Frozen spatial inference recipe: four aligned full-frame FP32 forwards.

Input: normalized float32 [T,4,H,W] in R/Gr/Gb/B order, eight frames.
Output: unclamped float32 [1,T,4,H,W]. Scene normalization and ISP stay outside
this function; neither temporal sampling nor scene parameters are changed here.
"""

import gc
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PHASES = (0, 2, 4, 6)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_lock():
    lock = json.loads((ROOT / 'LOCK.json').read_text())
    for relative, expected in lock['package_sha256'].items():
        if sha256(ROOT.parent / relative) != expected:
            raise RuntimeError(f'Frozen inference file changed: {relative}')
    return json.loads((ROOT / 'algorithm.json').read_text())


def infer(video, fullframe_forward, progress=None):
    """Run four full domains; callback returns [1,T,4,H+16,W+16].

    fullframe_forward must evaluate the complete padded image with the original
    model. It must not split independent outer spatial patches. Native model
    attention-window batches remain allowed. This recipe is validated for the
    reference company 05 clip; other scenes need their own visual validation.
    """
    if video.dtype != np.float32 or video.ndim != 4 or video.shape[:2] != (8, 4):
        raise ValueError('Expected normalized float32 [8,4,H,W]')
    h, w = video.shape[-2:]
    if min(h, w) <= 14 or h % 8 or w % 8:
        raise ValueError('Packed H/W must exceed 14 and be divisible by 8; do not silently resize')
    if not np.isfinite(video).all() or video.min() < 0 or video.max() > 1:
        raise ValueError('Input must already be normalized and clipped to [0,1]')
    mean = np.zeros((1, *video.shape), np.float32)
    for phase in PHASES:
        if progress:
            progress({'event': 'phase_start', 'phase_packed_yx': [phase, phase]})
        padded = np.pad(video, ((0, 0), (0, 0), (8 + phase, 8 - phase),
                               (8 + phase, 8 - phase)), mode='reflect')
        predicted = fullframe_forward(padded)
        if (predicted.dtype != np.float32 or
                predicted.shape != (1, 8, 4, h + 16, w + 16)):
            raise ValueError('Full-frame forward returned an unexpected dtype or shape')
        aligned = predicted[..., 8 + phase:8 + phase + h, 8 + phase:8 + phase + w]
        if not np.isfinite(aligned).all():
            raise ValueError('Nonfinite prediction')
        # Preserve archived stage2_render.py operation order exactly. Do not clip
        # individual phases; clip only once after averaging when exporting.
        mean += aligned * np.float32(.25)
        del aligned, predicted, padded
        gc.collect()
        if progress:
            progress({'event': 'phase_complete', 'phase_packed_yx': [phase, phase]})
    return mean


def _frozen_module(stem):
    name = '_release_20261209_fullframe_' + stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / (stem + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def infer_with_model(model, video, device='cuda:0', progress=None):
    """Use the archived full-domain streaming engine; no outer spatial tiling.

    The caller supplies and records the checkpoint explicitly. The frozen
    reference checkpoint/EMA and ISP parameters are recorded in algorithm.json.
    This function does not load another checkpoint or change an ISP.
    """
    verify_lock()
    import torch

    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('The frozen engine requires a CUDA device')
    attention = _frozen_module('fullframe_attention')
    offload = _frozen_module('fullframe_offload')
    arch = importlib.import_module(type(model).__module__)
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    model.cpu().float().eval()

    def guard(event=None):
        info = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available_gib = int(info['MemAvailable'].split()[0]) / 1024**2
        minimum = 38 if event is None else 8
        if available_gib < minimum:
            raise MemoryError(f'Need {minimum} GiB available host RAM; have {available_gib:.2f}')
        if event is not None and progress:
            progress(event)

    def forward(padded):
        guard()
        arch.compute_mask.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        restore_attention = restore_leaf = None
        try:
            restore_attention, _ = attention.install_attention_streaming(model, device, 128, guard)
            restore_leaf, _ = offload.install_leaf_offload(model, device, row_batch=65536, progress=guard)
            with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
                output = model(torch.from_numpy(padded).unsqueeze(0))
            if output.device.type != 'cpu' or output.dtype != torch.float32:
                raise ValueError('Expected FP32 output on CPU')
            return output.numpy()
        finally:
            if restore_leaf:
                restore_leaf()
            if restore_attention:
                restore_attention()
            model.cpu()
            arch.compute_mask.cache_clear()
            gc.collect()
            torch.cuda.empty_cache()

    try:
        torch.cuda.set_per_process_memory_fraction(
            4 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, device)
        return infer(video, forward, progress)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
