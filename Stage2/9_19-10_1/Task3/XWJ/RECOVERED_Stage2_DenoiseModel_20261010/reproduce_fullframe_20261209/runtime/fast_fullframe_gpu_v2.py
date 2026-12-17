"""EXPERIMENTAL resident-FP32 scheduler; never imported by production.

The complete spatial feature remains on the selected device. Original native
attention windows and independent token operations are batched, not independent
outer image patches. Four spatial phases, time overlap, normalization, weights,
RAW export, and ISP remain the caller's responsibility. Numerical comparison
against the frozen scheduler is required before selecting this candidate.
"""

from functools import lru_cache
import importlib
import importlib.util
import math
from pathlib import Path
import sys
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

FROZEN = Path(__file__).resolve().parent


def _frozen():
    name = "_release_20261209_resident_phase4"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FROZEN / "fullframe_phase4.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _rows(x, start, stop, tail_dims):
    """Logical prefix rows, retaining coordinates for non-contiguous features."""
    tail = x.shape[-tail_dims:]
    if x.is_contiguous():
        return x.view(-1, *tail)[start:stop]
    indexes = torch.arange(start, stop, dtype=torch.long, device=x.device)
    coordinates = []
    for length in reversed(x.shape[:-tail_dims]):
        coordinates.append(indexes.remainder(length))
        indexes = torch.div(indexes, length, rounding_mode="floor")
    return x[tuple(reversed(coordinates))]


def _context_module():
    name = "_release_20261209_context_gather"
    if name not in sys.modules:
        path = Path(__file__).with_name("fast_fullframe_context.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class _LazyContext:
    """Half-resolution source plus original integer window-copy schedule."""
    def __init__(self, source, B, D, H, W, window):
        self.source = source
        self.B, self.D, self.H, self.W, self.window = B, D, H, W, tuple(window)
        wd, wh, ww = window
        self.shape = (B * (D // wd) * (H // wh) * (W // ww), wd * wh * ww, source.shape[1])
        self.dtype, self.device = source.dtype, source.device

    def chunk(self, start, stop):
        return _context_module().gather_context_window_batch(
            self.source, B=self.B, D=self.D, H=self.H, W=self.W,
            window=self.window, start=start, stop=stop)


def _lazy_part1(arch):
    """Frozen part1 operations; only full context copies become lazy gathers."""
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
            shifted = torch.roll(x, shifts=tuple(-v for v in shift), dims=(1, 2, 3))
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
            context = _LazyContext(downsampled, B, Dp, Hp, Wp, window)
            del downsampled
        attended = module.attn(windows, context, mask=mask)
        del windows, context
        attended = attended.view(-1, *(window + (C,)))
        shifted = arch.window_reverse(attended, window, B, Dp, Hp, Wp)
        del attended
        x = torch.roll(shifted, shifts=shift, dims=(1, 2, 3)) if any(v > 0 for v in shift) else shifted
        del shifted
        if pd or ph or pw:
            x = x[:, :D, :H, :W, :]
        return module.drop_path(x)
    return part1


def install_resident_scheduler(model, device, *, window_batch=128,
                               row_batch=262144, offload_skips=True,
                               progress=None, lazy_context=True,
                               reuse_window_buffer=True):
    """Install process-local wrappers; caller must always invoke restore().

    Supports CPU only for small contract tests. Production candidate entry below
    requires CUDA. Parameters must already be FP32/eval on the selected device.
    Without lazy_context it reuses frozen _part1_with_release. The default
    lazy copy path retains that function's exact context source/interpolation
    and replaces its integer context copies with per-window gathers. CUDA
    interpolation can differ numerically from CPU; comparison is mandatory.
    """
    if model.training or window_batch < 1 or row_batch < 1:
        raise ValueError("Expected eval model and positive batching limits")
    device = torch.device(device)
    arch = importlib.import_module(type(model).__module__)
    frozen = _frozen()
    attention = frozen._frozen_module("fullframe_attention")
    if getattr(arch.compute_mask, "_fullframe_streaming", False):
        raise RuntimeError("Another streaming scheduler is installed")
    original_mask = arch.compute_mask
    replacements = []
    stats = dict(attention_calls=0, attention_chunks=0, token_calls=0,
                 token_chunks=0, conv_calls=0, full_spatial_conv_frames=0,
                 window_batch=window_batch, row_batch=row_batch,
                 offload_skips=offload_skips, lazy_context=lazy_context,
                 reuse_window_buffer=reuse_window_buffer)

    def event(kind, **kwargs):
        if progress:
            progress(dict(event=kind, **kwargs))

    def replace(module, name, function):
        existed = name in module.__dict__
        old = module.__dict__.get(name)
        replacements.append((module, name, existed, old))
        setattr(module, name, MethodType(function, module))

    @lru_cache(maxsize=128)
    def cached_mask(d, h, w, window, shift):
        return attention._make_mask(arch, d, h, w, window, shift)

    def compute_mask(d, h, w, window, shift, mask_device):
        return cached_mask(d, h, w, tuple(window), tuple(shift))

    compute_mask._fullframe_streaming = True
    compute_mask.cache_clear = cached_mask.cache_clear

    def make_attention(name, original):
        @torch.no_grad()
        def forward(module, x, x_resize, mask=None):
            if (module.training or x.dtype != torch.float32 or
                    x_resize.dtype != torch.float32 or x.device != device or
                    x_resize.device != device or x.shape != x_resize.shape):
                raise ValueError("Expected resident matching FP32 attention windows")
            if mask is not None:
                mask_count = mask.labels.shape[0] if isinstance(mask, attention.LazyWindowMask) else mask.shape[0]
                if x.shape[0] % mask_count:
                    raise ValueError("Window/mask repetitions disagree")
            # All windows are independent and context was already downsampled
            # into separate storage. A consumed window is never read again.
            # Reusing its buffer avoids another full padded feature allocation.
            output = x if reuse_window_buffer else torch.empty_like(x)
            stats["attention_calls"] += 1
            for start in range(0, x.shape[0], window_batch):
                stop = min(start + window_batch, x.shape[0])
                if isinstance(mask, attention.LazyWindowMask):
                    dense = mask.chunk(start, stop, device)
                elif mask is not None:
                    indices = torch.arange(start, stop, device=mask.device) % mask.shape[0]
                    dense = mask.index_select(0, indices).to(device)
                else:
                    dense = None
                context = x_resize.chunk(start, stop) if isinstance(x_resize, _LazyContext) else x_resize[start:stop]
                result = original(x[start:stop], context, dense)
                output[start:stop].copy_(result)
                del result, dense, context
                stats["attention_chunks"] += 1
                event("resident_attention_chunk", module=name, completed=stop,
                      windows=x.shape[0])
            return output
        return forward

    def make_token(name, original):
        @torch.no_grad()
        def forward(module, x, *args, **kwargs):
            if args or kwargs or module.training or x.dtype != torch.float32 or x.device != device:
                raise ValueError("Expected a single resident FP32 token tensor")
            if isinstance(module, torch.nn.LayerNorm):
                tail_dims = len(module.normalized_shape)
                out_tail = tuple(module.normalized_shape)
            elif isinstance(module, torch.nn.Linear):
                tail_dims, out_tail = 1, (module.out_features,)
            else:
                tail_dims, out_tail = 1, (module.fc2.out_features,)
            prefix = tuple(x.shape[:-tail_dims])
            count = math.prod(prefix)
            # Attention projections stay on their original small native batch.
            if count <= row_batch:
                return original(x)
            output = torch.empty((*prefix, *out_tail), dtype=x.dtype, device=device)
            rows = output.view(count, *out_tail)
            stats["token_calls"] += 1
            for start in range(0, count, row_batch):
                stop = min(start + row_batch, count)
                batch = _rows(x, start, stop, tail_dims)
                predicted = original(batch)
                if predicted.shape != (stop - start, *out_tail) or predicted.dtype != torch.float32:
                    raise ValueError("Unexpected resident token result")
                rows[start:stop].copy_(predicted)
                del batch, predicted
                stats["token_chunks"] += 1
            event("resident_token", module=name, rows=count)
            return output
        return forward

    def make_conv(name, original):
        @torch.no_grad()
        def forward(module, x, *args, **kwargs):
            if args or kwargs or module.training or x.dtype != torch.float32 or x.device != device or x.ndim != 5:
                raise ValueError("Expected resident FP32 [B,C,D,H,W]")
            output = None
            for b in range(x.shape[0]):
                for d in range(x.shape[2]):
                    # Keep the frozen scheduler's one-whole-frame conv shape.
                    frame = x[b:b+1, :, d:d+1].contiguous()
                    predicted = original(frame)
                    if output is None:
                        output = torch.empty((x.shape[0], module.out_channels, x.shape[2],
                                              *predicted.shape[3:]), dtype=x.dtype, device=device)
                    output[b:b+1, :, d:d+1].copy_(predicted)
                    del predicted, frame
                    stats["full_spatial_conv_frames"] += 1
            stats["conv_calls"] += 1
            event("resident_conv", module=name, shape=list(x.shape))
            return output
        return forward

    def features(module, x):
        if not offload_skips:
            x1 = module.stage1(x)
            x2 = module.stage2(x1)
            x3 = module.stage3(x2)
            x4 = module.stage4(x3)
            x = module.stage5(x4)
            del x4
            x = module.stage6(x + x3)
            del x3
            x = module.stage7(x + x2)
            del x2
            x = x + x1
            del x1
        else:
            x1 = module.stage1(x)
            skip1 = x1.to("cpu")
            x2 = module.stage2(x1)
            del x1
            skip2 = x2.to("cpu")
            x3 = module.stage3(x2)
            del x2
            skip3 = x3.to("cpu")
            x4 = module.stage4(x3)
            del x3
            x = module.stage5(x4)
            del x4
            x = x + skip3.to(device)
            del skip3
            x = module.stage6(x)
            x = x + skip2.to(device)
            del skip2
            x = module.stage7(x)
            x = x + skip1.to(device)
            del skip1
        for layer in module.stage8:
            x = layer(x)
        x = module.norm(x.permute(0, 2, 3, 4, 1))
        return x.permute(0, 4, 1, 2, 3)

    try:
        targets = list(model.named_modules())
        for name, module in targets:
            if type(module).__name__ == "WindowAttention":
                replace(module, "forward", make_attention(name, module.forward))
            if isinstance(module, arch.TMSA):
                replace(module, "forward_part1", _lazy_part1(arch) if lazy_context else attention._part1_with_release(arch))
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) or type(module).__name__ == "Mlp_GEGLU":
                replace(module, "forward", make_token(name, module.forward))
            elif isinstance(module, torch.nn.Conv3d):
                if (module.kernel_size[0] != 1 or module.stride[0] != 1 or
                        module.padding[0] != 0 or module.dilation[0] != 1):
                    raise ValueError("Only frame-independent native convolutions are supported")
                replace(module, "forward", make_conv(name, module.forward))
        replace(model, "forward_features", features)
        arch.compute_mask = compute_mask
    except Exception:
        for module, name, existed, old in reversed(replacements):
            if existed:
                setattr(module, name, old)
            else:
                delattr(module, name)
        cached_mask.cache_clear()
        raise

    restored = False
    def restore():
        nonlocal restored
        if restored:
            return
        for module, name, existed, old in reversed(replacements):
            if existed:
                setattr(module, name, old)
            else:
                delattr(module, name)
        if arch.compute_mask is compute_mask:
            arch.compute_mask = original_mask
        cached_mask.cache_clear()
        restored = True
    return restore, stats


def infer_fullframe(model, video, *, device="cuda:0", window_batch=128,
                    row_batch=262144, offload_skips=True, progress=None,
                    cuda_memory_limit_gib=None, lazy_context=True,
                    reuse_window_buffer=True):
    """One complete padded-domain forward, returning CPU FP32 [1,8,4,H,W].

    Plug this callback into the frozen phase4 infer() outside this module. It
    never changes temporal/spatial averaging or silently handles unsupported
    dimensions. Conservative memory estimates do not prove a large scene fits.
    """
    if (not isinstance(video, np.ndarray) or video.dtype != np.float32 or
            video.ndim != 4 or video.shape[:2] != (8, 4) or
            min(video.shape[-2:]) < 16 or any(n % 8 for n in video.shape[-2:]) or
            not np.isfinite(video).all()):
        raise ValueError("Expected finite FP32 [8,4,H,W], packed H/W divisible by8")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Candidate full-frame entry requires CUDA")
    frozen = _frozen()
    frozen.verify_lock()
    arch = importlib.import_module(type(model).__module__)
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_benchmark = torch.backends.cudnn.benchmark
    restore = None
    began = time.monotonic()

    def guard(event=None):
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(info["MemAvailable"].split()[0]) / 1024**2
        if available < 8:
            raise MemoryError(f"Need8GiB available hostRAM, have{available:.2f}")
        if progress and event is not None:
            progress(dict(event, host_available_gib=available))
    try:
        guard()
        if cuda_memory_limit_gib is not None:
            fraction = cuda_memory_limit_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
            if not 0 < fraction <= 1:
                raise ValueError("Invalid CUDA allocator fraction")
            torch.cuda.set_per_process_memory_fraction(fraction, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.to(device).float().eval()
        restore, stats = install_resident_scheduler(
            model, device, window_batch=window_batch, row_batch=row_batch,
            offload_skips=offload_skips, progress=guard,
            lazy_context=lazy_context, reuse_window_buffer=reuse_window_buffer)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            output = model(torch.from_numpy(video).unsqueeze(0).to(device))
            if output.dtype != torch.float32 or output.shape != (1, *video.shape):
                raise ValueError("Unexpected resident full-frame result")
            result = output.to("cpu").numpy()
            del output
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite resident prediction")
        stats.update(seconds=time.monotonic()-began,
                     cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                     cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        guard(dict(event="resident_forward_complete", **stats))
        return result
    finally:
        if restore:
            restore()
        model.cpu()
        arch.compute_mask.cache_clear()
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.backends.cudnn.benchmark = old_benchmark
        torch.cuda.empty_cache()


def forward_fullframe(model, padded_np, device="cuda:0", window_batch=128,
                      row_batch=65536, cpu_skips=True, progress=None,
                      lazy_context=True, reuse_window_buffer=True):
    """Benchmark API: caller owns allocator cap; one unbounded FP32 prediction."""
    return infer_fullframe(model, padded_np, device=device,
                          window_batch=window_batch, row_batch=row_batch,
                          offload_skips=cpu_skips, progress=progress,
                          cuda_memory_limit_gib=None, lazy_context=lazy_context,
                          reuse_window_buffer=reuse_window_buffer)
