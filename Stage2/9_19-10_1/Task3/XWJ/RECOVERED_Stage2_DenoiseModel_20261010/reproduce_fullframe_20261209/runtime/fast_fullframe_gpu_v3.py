"""Experimental v3: resident FP32 with one-copy roll and native-result scatter.

No production/frozen file is modified. All model math, native window batches,
context interpolation and FP32 settings delegate to immutable v2. Only integer
copies change: consumed attention outputs go directly to native coordinates,
avoiding full padded window_reverse/three-axis roll/crop buffers.
"""
import hashlib
import importlib
import importlib.util
import itertools
from pathlib import Path
import sys
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

V2_SHA256 = "475a45d26310a2824dd11cc27f344be44a026eef7165bffee0692ee1ef56d9eb"


def _load_v2():
    name = "_release_20261209_scatter_v2"
    if name not in sys.modules:
        path = Path(__file__).with_name("fast_fullframe_gpu_v2.py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != V2_SHA256:
            raise RuntimeError("Immutable v2 dependency changed")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_rows = _load_v2()._rows


@torch.no_grad()
def single_copy_roll(x, shifts):
    """Exact torch.roll on [B,D,H,W,C], using one destination and <=8 copies."""
    if x.ndim != 5 or len(shifts) != 3:
        raise ValueError("Expected [B,D,H,W,C] and three spatial/time shifts")
    parts = []
    for n, shift in zip(x.shape[1:4], shifts):
        shift = int(shift) % n
        if shift == 0:
            parts.append([(slice(None), slice(None))])
        else:
            parts.append([(slice(0, shift), slice(n-shift, n)),
                          (slice(shift, n), slice(0, n-shift))])
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    for combination in itertools.product(*parts):
        target = (slice(None), *(p[0] for p in combination), slice(None))
        source = (slice(None), *(p[1] for p in combination), slice(None))
        output[target].copy_(x[source])
    return output


def native_indices(*, B, native, padded, window, shift, start, stop, device):
    """Map original window_partition token order through reverse roll + crop."""
    D, H, W = native
    Dp, Hp, Wp = padded
    wd, wh, ww = window
    if (min(B, D, H, W, Dp, Hp, Wp, wd, wh, ww) < 1 or
            Dp % wd or Hp % wh or Wp % ww or D > Dp or H > Hp or W > Wp):
        raise ValueError("Invalid native/padded/window dimensions")
    nd, nh, nw = Dp // wd, Hp // wh, Wp // ww
    if not 0 <= start < stop <= B * nd * nh * nw:
        raise ValueError("Invalid window batch bounds")
    ids = torch.arange(start, stop, dtype=torch.int64, device=device)[:, None]
    token = torch.arange(wd * wh * ww, dtype=torch.int64, device=device)[None, :]
    b = ids // (nd * nh * nw)
    d = ((ids // (nh * nw)) % nd) * wd + token // (wh * ww)
    h = ((ids // nw) % nh) * wh + (token // ww) % wh
    w = (ids % nw) * ww + token % ww
    d, h, w = ((d + shift[0]) % Dp, (h + shift[1]) % Hp, (w + shift[2]) % Wp)
    keep = (d < D) & (h < H) & (w < W)
    index = (((b * D + d) * H + h) * W + w)
    return index.reshape(-1), keep.reshape(-1)


@torch.no_grad()
def scatter_window_batch(output, prediction, *, padded, window, shift, start):
    B, D, H, W, C = output.shape
    if prediction.shape[1:] != (int(np.prod(window)), C):
        raise ValueError("Unexpected attention window result")
    index, keep = native_indices(B=B, native=(D, H, W), padded=padded,
                                window=window, shift=shift, start=start,
                                stop=start+prediction.shape[0], device=output.device)
    # The mapping is bijective before cropping: no duplicate destinations and
    # no atomic reduction. Every original native voxel is written exactly once.
    output.view(-1, C).index_copy_(0, index[keep], prediction.reshape(-1, C)[keep])


def install_resident_scheduler(model, device, *, window_batch=128, row_batch=65536,
                               offload_skips=True, progress=None,
                               lazy_context=True, reuse_window_buffer=True):
    v2 = _load_v2()
    if not lazy_context:
        return v2.install_resident_scheduler(
            model, device, window_batch=window_batch, row_batch=row_batch,
            offload_skips=offload_skips, progress=progress,
            lazy_context=False, reuse_window_buffer=reuse_window_buffer)
    arch = importlib.import_module(type(model).__module__)
    attention = v2._frozen()._frozen_module("fullframe_attention")
    original_attention = {m: m.forward for m in model.modules()
                          if type(m).__name__ == "WindowAttention"}
    undo_v2, stats = v2.install_resident_scheduler(
        model, device, window_batch=window_batch, row_batch=row_batch,
        offload_skips=offload_skips, progress=progress,
        lazy_context=True, reuse_window_buffer=True)
    stats.update(native_output_scatter=True, single_copy_roll=True)
    saved = []

    @torch.no_grad()
    def part1(module, x, mask_matrix):
        B, D, H, W, C = x.shape
        window, shift = arch.get_window_size((D, H, W), module.window_size, module.shift_size)
        window, shift = tuple(window), tuple(shift)
        x = module.norm1(x)
        pd = (window[0] - D % window[0]) % window[0]
        ph = (window[1] - H % window[1]) % window[1]
        pw = (window[2] - W % window[2]) % window[2]
        x = F.pad(x, (0, 0, 0, pw, 0, ph, 0, pd), mode="constant")
        _, Dp, Hp, Wp, _ = x.shape
        if any(v > 0 for v in shift):
            shifted = single_copy_roll(x, tuple(-v for v in shift))
            mask = mask_matrix
        else:
            shifted, mask = x, None
        del x
        windows = arch.window_partition(shifted, window)
        resize = shifted.reshape(-1, Hp, Wp, C).permute(0, 3, 1, 2)
        if Hp // window[1] <= 4:
            resize = F.interpolate(resize, size=window[1:], mode="bilinear").permute(0, 2, 3, 1)
            resize = resize.reshape(B, Dp, resize.shape[1], resize.shape[2], resize.shape[3])
            del shifted
            context = arch.window_partition(resize, window).unsqueeze(1)
            del resize
            context = context.expand(context.shape[0], windows.shape[0] // context.shape[0], context.shape[2], context.shape[3])
            context = context.reshape(-1, context.shape[2], context.shape[3])
        else:
            downsampled = F.interpolate(resize, size=(Hp // 2, Wp // 2), mode="bilinear")
            del resize, shifted
            context = v2._LazyContext(downsampled, B, Dp, Hp, Wp, window)
            del downsampled
        output = torch.empty((B, D, H, W, C), dtype=windows.dtype, device=windows.device)
        original = original_attention[module.attn]
        stats["attention_calls"] += 1
        for start in range(0, windows.shape[0], window_batch):
            stop = min(start + window_batch, windows.shape[0])
            if isinstance(mask, attention.LazyWindowMask):
                dense = mask.chunk(start, stop, windows.device)
            elif mask is not None:
                indexes = torch.arange(start, stop, device=mask.device) % mask.shape[0]
                dense = mask.index_select(0, indexes).to(windows.device)
            else:
                dense = None
            ctx = context.chunk(start, stop) if isinstance(context, v2._LazyContext) else context[start:stop]
            prediction = original(windows[start:stop], ctx, dense)
            scatter_window_batch(output, prediction, padded=(Dp, Hp, Wp),
                                 window=window, shift=shift, start=start)
            del prediction, ctx, dense
            stats["attention_chunks"] += 1
            if progress:
                progress(dict(event="resident_scatter_attention_chunk", completed=stop,
                              windows=windows.shape[0]))
        del windows, context
        return module.drop_path(output)

    try:
        for module in model.modules():
            if isinstance(module, arch.TMSA):
                saved.append((module, module.forward_part1))
                module.forward_part1 = MethodType(part1, module)
    except Exception:
        for module, previous in reversed(saved):
            module.forward_part1 = previous
        undo_v2()
        raise
    restored = False
    def restore():
        nonlocal restored
        if restored:
            return
        for module, previous in reversed(saved):
            module.forward_part1 = previous
        undo_v2()
        restored = True
    return restore, stats


def forward_fullframe(model, padded_np, device="cuda:0", window_batch=128,
                      row_batch=65536, cpu_skips=True, progress=None,
                      lazy_context=True, reuse_window_buffer=True):
    """One full padded-domain FP32 forward; allocator cap belongs to caller."""
    if (not isinstance(padded_np, np.ndarray) or padded_np.dtype != np.float32 or
            padded_np.ndim != 4 or padded_np.shape[:2] != (8, 4) or
            min(padded_np.shape[-2:]) < 16 or any(n % 8 for n in padded_np.shape[-2:]) or
            not np.isfinite(padded_np).all()):
        raise ValueError("Expected finite FP32 [8,4,H,W], H/W divisible by8")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Candidate entry requires CUDA")
    v2 = _load_v2()
    v2._frozen().verify_lock()
    arch = importlib.import_module(type(model).__module__)
    previous = (torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    restore = None
    began = time.monotonic()
    def guard(event=None):
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(info["MemAvailable"].split()[0]) / 1024**2
        if available < 8:
            raise MemoryError("Need8GiB available hostRAM")
        if progress and event is not None:
            progress(dict(event, host_available_gib=available))
    try:
        guard()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.to(device).float().eval()
        restore, stats = install_resident_scheduler(
            model, device, window_batch=window_batch, row_batch=row_batch,
            offload_skips=cpu_skips, progress=guard, lazy_context=lazy_context,
            reuse_window_buffer=reuse_window_buffer)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            output = model(torch.from_numpy(padded_np).unsqueeze(0).to(device))
            if output.shape != (1, *padded_np.shape) or output.dtype != torch.float32:
                raise ValueError("Unexpected resident result")
            result = output.to("cpu").numpy()
            del output
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite prediction")
        guard(dict(event="resident_forward_complete", **stats,
                   seconds=time.monotonic()-began,
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        return result
    finally:
        if restore:
            restore()
        model.cpu()
        arch.compute_mask.cache_clear()
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark) = previous
        torch.cuda.empty_cache()
