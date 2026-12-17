"""Stream independent STaR attention windows without cropping the image domain."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import importlib
from types import MethodType, ModuleType

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LazyWindowMask:
    labels: torch.Tensor

    def chunk(self, start: int, stop: int, device: torch.device) -> torch.Tensor:
        indices = torch.arange(start, stop, device='cpu') % self.labels.shape[0]
        labels = self.labels.index_select(0, indices).to(device)
        return labels.unsqueeze(1).ne(labels.unsqueeze(2)).to(torch.float32).mul_(-100.)


def _make_mask(
    arch: ModuleType, D: int, H: int, W: int,
    window_size: tuple[int, int, int], shift_size: tuple[int, int, int],
) -> LazyWindowMask:
    image = torch.zeros((1, D, H, W, 1), dtype=torch.uint8, device='cpu')
    count = 0
    for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
        for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
            for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                image[:, d, h, w, :] = count
                count += 1
    return LazyWindowMask(arch.window_partition(image, window_size).squeeze(-1))


def _part1_with_release(arch: ModuleType) -> Callable:
    # Adapted from STaR_RAW_arch.TMSA.forward_part1 (upstream BSD license).
    @torch.no_grad()
    def forward_part1(self: torch.nn.Module, x: torch.Tensor, mask_matrix: LazyWindowMask) -> torch.Tensor:
        B, D, H, W, C = x.shape
        window_size, shift_size = arch.get_window_size((D, H, W), self.window_size, self.shift_size)
        x = self.norm1(x)
        pad_d1 = (window_size[0] - D % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - H % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - W % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, pad_d1), mode='constant')
        _, Dp, Hp, Wp, _ = x.shape
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        del x
        x_windows = arch.window_partition(shifted_x, window_size)
        shifted_x_resize = shifted_x.reshape(-1, Hp, Wp, C).permute(0, 3, 1, 2)
        if Hp // window_size[1] <= 4:
            shifted_x_resize = F.interpolate(shifted_x_resize, size=(window_size[1], window_size[2]), mode='bilinear').permute(0, 2, 3, 1)
            shifted_x_resize = shifted_x_resize.reshape(B, Dp, shifted_x_resize.shape[1], shifted_x_resize.shape[2], shifted_x_resize.shape[3])
            del shifted_x
            x_resize_windows = arch.window_partition(shifted_x_resize, window_size).unsqueeze(1)
            del shifted_x_resize
            x_resize_windows = x_resize_windows.expand(x_resize_windows.shape[0], x_windows.shape[0] // x_resize_windows.shape[0], x_resize_windows.shape[2], x_resize_windows.shape[3])
            x_resize_windows = x_resize_windows.reshape(-1, x_resize_windows.shape[2], x_resize_windows.shape[3])
        else:
            scale = 2
            context_shape = shifted_x_resize.shape
            context_stride = shifted_x_resize.stride()
            context_dtype, context_device = shifted_x_resize.dtype, shifted_x_resize.device
            h, w = context_shape[2:]
            h_resize, w_resize = int(h / scale), int(w / scale)
            shifted_x_d3 = F.interpolate(shifted_x_resize, size=(h_resize, w_resize), mode='bilinear')
            del shifted_x_resize, shifted_x
            # Match zeros_like's dense layout after releasing its full-size source.
            nb3w_x = torch.empty_strided(context_shape, context_stride, dtype=context_dtype, device=context_device).zero_()
            win_h, win_w = window_size[1:]
            win_h_resize, win_w_resize = win_h / scale, win_w / scale
            for m in range(h // win_h):
                for n in range(w // win_w):
                    if m == 0:
                        h_start = 0
                        h_end = h_start + win_h
                    elif m == h // win_h:
                        h_end = h_resize
                        h_start = h_end - win_h
                    else:
                        h_start = int((m + 0.5) * win_h_resize) - win_h // 2
                        h_end = h_start + win_h
                    if h_end > h_resize:
                        h_end = h_resize
                        h_start = h_end - win_h
                    if n == 0:
                        w_start = 0
                        w_end = w_start + win_w
                    elif n == w // win_w:
                        w_end = w_resize
                        w_start = w_end - win_w
                    else:
                        w_start = int((n + 0.5) * win_w_resize) - win_w // 2
                        w_end = w_start + win_w
                    if w_end > w_resize:
                        w_end = w_resize
                        w_start = w_end - win_w
                    nb3w_x[:, :, m * win_h:(m + 1) * win_h, n * win_w:(n + 1) * win_w] = shifted_x_d3[:, :, h_start:h_end, w_start:w_end]
            del shifted_x_d3
            nb3w_x = nb3w_x.permute(0, 2, 3, 1)
            nb3w_x = nb3w_x.reshape(B, Dp, nb3w_x.shape[1], nb3w_x.shape[2], nb3w_x.shape[3])
            x_resize_windows = arch.window_partition(nb3w_x, window_size).unsqueeze(1)
            del nb3w_x
            x_resize_windows = x_resize_windows.expand(x_resize_windows.shape[0], x_windows.shape[0] // x_resize_windows.shape[0], x_resize_windows.shape[2], x_resize_windows.shape[3])
            x_resize_windows = x_resize_windows.reshape(-1, x_resize_windows.shape[2], x_resize_windows.shape[3])
        attn_windows = self.attn(x_windows, x_resize_windows, mask=attn_mask)
        del x_windows, x_resize_windows
        attn_windows = attn_windows.view(-1, *(window_size + (C,)))
        shifted_x = arch.window_reverse(attn_windows, window_size, B, Dp, Hp, Wp)
        del attn_windows
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=shift_size, dims=(1, 2, 3))
        else:
            x = shifted_x
        del shifted_x
        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :D, :H, :W, :]
        return self.drop_path(x)

    return forward_part1


def install_attention_streaming(
    model: torch.nn.Module, device: torch.device | str, window_batch: int = 128,
    progress: Callable[[dict], None] | None = None,
) -> tuple[Callable[[], None], dict]:
    """Install CPU-domain inference wrappers; call restore before another install."""
    if window_batch <= 0:
        raise ValueError('window_batch must be positive')
    if model.training:
        raise ValueError('Attention streaming requires model.eval()')
    device = torch.device(device)
    targets = [(name, module) for name, module in model.named_modules() if type(module).__name__ == 'WindowAttention']
    if not targets:
        raise ValueError('No STaR WindowAttention modules found')
    arch = importlib.import_module(type(targets[0][1]).__module__)
    if getattr(arch.compute_mask, '_fullframe_streaming', False):
        raise RuntimeError('Attention streaming is already installed in this architecture')
    original_compute_mask = arch.compute_mask
    stats = {'attention_modules': len(targets), 'attention_calls': 0, 'window_chunks': 0, 'windows': 0,
             'max_chunk_windows': 0, 'max_dense_mask_elements': 0, 'mask_cache_entries': 0,
             'mask_label_bytes': 0, 'part1_modules': 0}

    @lru_cache(maxsize=128)
    def cached_mask(D: int, H: int, W: int, window_size: tuple, shift_size: tuple) -> LazyWindowMask:
        mask = _make_mask(arch, D, H, W, window_size, shift_size)
        stats['mask_cache_entries'] += 1
        stats['mask_label_bytes'] += mask.labels.numel()
        return mask

    def compute_mask(D: int, H: int, W: int, window_size: tuple, shift_size: tuple, device: torch.device) -> LazyWindowMask:
        return cached_mask(D, H, W, tuple(window_size), tuple(shift_size))

    compute_mask._fullframe_streaming = True
    replacements = []

    def replace(module: torch.nn.Module, name: str, function: Callable) -> None:
        previous = module.__dict__.get(name)
        existed = name in module.__dict__
        replacements.append((module, name, existed, previous))
        setattr(module, name, MethodType(function, module))

    def make_forward(name: str, original: Callable) -> Callable:
        @torch.no_grad()
        def forward(self: torch.nn.Module, x: torch.Tensor, x_resize: torch.Tensor,
                    mask: LazyWindowMask | torch.Tensor | None = None) -> torch.Tensor:
            if x.device.type != 'cpu':
                if isinstance(mask, LazyWindowMask):
                    raise ValueError('Lazy masks require CPU-domain input; obtain GPU baseline before installation')
                return original(x, x_resize, mask)
            if self.training or x.dtype != torch.float32 or x_resize.dtype != torch.float32:
                raise ValueError('Streaming requires eval-mode FP32 tensors')
            if x_resize.device.type != 'cpu' or x_resize.shape != x.shape:
                raise ValueError('x and x_resize must have matching CPU window shapes')
            if mask is not None:
                mask_count = mask.labels.shape[0] if isinstance(mask, LazyWindowMask) else mask.shape[0]
                if x.shape[0] % mask_count:
                    raise ValueError('Window batch must contain whole repetitions of the spatial mask')
            stats['attention_calls'] += 1
            call = stats['attention_calls']
            output = torch.empty_like(x, device='cpu')
            try:
                self.to(device)
                if progress is not None:
                    progress({'event': 'attention_start', 'module': name, 'call': call, 'windows': x.shape[0]})
                for start in range(0, x.shape[0], window_batch):
                    stop = min(start + window_batch, x.shape[0])
                    if isinstance(mask, LazyWindowMask):
                        dense_mask = mask.chunk(start, stop, device)
                    elif mask is not None:
                        indices = torch.arange(start, stop, device=mask.device) % mask.shape[0]
                        dense_mask = mask.index_select(0, indices).to(device)
                    else:
                        dense_mask = None
                    gpu_x = x[start:stop].to(device)
                    gpu_resize = x_resize[start:stop].to(device)
                    result = original(gpu_x, gpu_resize, dense_mask)
                    output[start:stop].copy_(result.to('cpu'))
                    stats['window_chunks'] += 1
                    stats['windows'] += stop - start
                    stats['max_chunk_windows'] = max(stats['max_chunk_windows'], stop - start)
                    if dense_mask is not None:
                        stats['max_dense_mask_elements'] = max(stats['max_dense_mask_elements'], dense_mask.numel())
                    del gpu_x, gpu_resize, dense_mask, result
                    if progress is not None:
                        progress({'event': 'attention_chunk', 'module': name, 'call': call,
                                  'completed_windows': stop, 'windows': x.shape[0]})
            finally:
                self.to('cpu')
            return output

        return forward

    for name, module in targets:
        replace(module, 'forward', make_forward(name, module.forward))
    part1 = _part1_with_release(arch)
    for module in model.modules():
        if isinstance(module, arch.TMSA):
            replace(module, 'forward_part1', part1)
            stats['part1_modules'] += 1
    arch.compute_mask = compute_mask
    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        for module, name, existed, previous in reversed(replacements):
            if existed:
                setattr(module, name, previous)
            else:
                delattr(module, name)
        if arch.compute_mask is compute_mask:
            arch.compute_mask = original_compute_mask
        cached_mask.cache_clear()
        restored = True

    return restore, stats
