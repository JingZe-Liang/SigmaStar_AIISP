"""Exact CPU gather replacement for the full-frame attention context loop.

This is an opt-in candidate, not a modification of the frozen runtime. It keeps
normalization, bilinear interpolation, attention, padding, shift and window
ordering unchanged. Only copies/indices change. No feature values are cached.
"""

from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
import importlib
from types import MethodType, ModuleType

import torch
import torch.nn.functional as F


class ContextIndexCache:
    """Bounded CPU-only integer index cache; it contains no image features."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be nonnegative")
        self.max_bytes = max_bytes
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self._entries: OrderedDict[tuple, torch.Tensor] = OrderedDict()

    def get(self, B: int, D: int, H: int, W: int, window: tuple[int, int, int]) -> torch.Tensor:
        key = (B, D, H, W, *window)
        value = self._entries.pop(key, None)
        if value is not None:
            self.hits += 1
            self._entries[key] = value
            return value
        self.misses += 1
        value = context_gather_indices(B, D, H, W, window)
        size = value.numel() * value.element_size()
        if size <= self.max_bytes:
            while self._entries and self.bytes + size > self.max_bytes:
                _, previous = self._entries.popitem(last=False)
                self.bytes -= previous.numel() * previous.element_size()
            self._entries[key] = value
            self.bytes += size
        return value

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0


@lru_cache(maxsize=64)
def _axis_starts(length: int, window: int) -> torch.Tensor:
    # Literal integer counterpart of the original scale=2 branch. The original
    # `m == length // window` arm is unreachable in range(length // window).
    # Do not replace the remaining rules with a different border policy.
    count, resized = length // window, length // 2
    starts = torch.empty(count, dtype=torch.int64, device="cpu")
    for m in range(count):
        start = 0 if m == 0 else int((m + 0.5) * (window / 2)) - window // 2
        if start + window > resized:
            start = resized - window
        starts[m] = start
    return starts


def context_gather_indices(B: int, D: int, H: int, W: int,
                           window: tuple[int, int, int]) -> torch.Tensor:
    """Indices into half-resolution [B*D,H//2,W//2,C] in final window order."""
    wd, wh, ww = window
    if min(B, D, H, W, wd, wh, ww) <= 0 or D % wd or H % wh or W % ww:
        raise ValueError("Padded dimensions must be positive window multiples")
    if H // wh <= 4 or W // 2 < ww:
        raise ValueError("This gather implements only the original large-context branch")
    nh, nw, hr, wr = H // wh, W // ww, H // 2, W // 2
    rows = _axis_starts(H, wh)[:, None] + torch.arange(wh, dtype=torch.int64)[None, :]
    cols = _axis_starts(W, ww)[:, None] + torch.arange(ww, dtype=torch.int64)[None, :]
    if rows.min() < 0 or rows.max() >= hr or cols.min() < 0 or cols.max() >= wr:
        raise ValueError("Original context slice would be out of bounds")
    # [B,D/wd,nh,nw,wd,wh,ww], exactly arch.window_partition's sequence.
    frames = torch.arange(B * D, dtype=torch.int64).view(B, D // wd, wd)
    indices = (frames[:, :, None, None, :, None, None] * (hr * wr)
               + rows[None, None, :, None, None, :, None] * wr
               + cols[None, None, None, :, None, None, :])
    return indices.reshape(-1)


def context_window_batch_indices(B: int, D: int, H: int, W: int,
                                 window: tuple[int, int, int], start: int, stop: int,
                                 device: torch.device | str = "cpu") -> torch.Tensor:
    """Small per-batch gather plan, avoiding all-window indices/features.

    The optional device argument supports a separate resident engine. This
    module's qualification runs only CPU; CUDA equivalence needs its own test.
    """
    wd, wh, ww = window
    if min(B, D, H, W, wd, wh, ww) <= 0 or D % wd or H % wh or W % ww:
        raise ValueError("Padded dimensions must be positive window multiples")
    if H // wh <= 4 or W // 2 < ww:
        raise ValueError("Only the original large-context branch is supported")
    nh, nw, hr, wr = H // wh, W // ww, H // 2, W // 2
    count = B * (D // wd) * nh * nw
    if not (0 <= start < stop <= count):
        raise ValueError("Invalid context window batch interval")
    ids = torch.arange(start, stop, dtype=torch.int64, device=device)
    tokens = torch.arange(wd * wh * ww, dtype=torch.int64, device=device)
    frames = (ids // (nh * nw))[:, None] * wd + (tokens // (wh * ww))[None, :]
    rows = _axis_starts(H, wh).to(device).index_select(0, (ids // nw) % nh)[:, None]
    rows = rows + ((tokens // ww) % wh)[None, :]
    cols = _axis_starts(W, ww).to(device).index_select(0, ids % nw)[:, None]
    cols = cols + (tokens % ww)[None, :]
    return ((frames * hr + rows) * wr + cols).reshape(-1)


@torch.no_grad()
def gather_context_window_batch(downsampled: torch.Tensor, *, B: int, D: int, H: int, W: int,
                                window: tuple[int, int, int], start: int, stop: int) -> torch.Tensor:
    """Gather one attention batch directly from the unchanged half-res source."""
    if downsampled.dtype != torch.float32 or downsampled.device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU/CUDA FP32 context tensors are supported")
    if downsampled.ndim != 4 or downsampled.shape[0] != B * D or tuple(downsampled.shape[2:]) != (H // 2, W // 2):
        raise ValueError("Half-resolution context shape differs from padded input")
    indices = context_window_batch_indices(B, D, H, W, window, start, stop, downsampled.device)
    C = downsampled.shape[1]
    source = downsampled.permute(0, 2, 3, 1).reshape(-1, C)
    return source.index_select(0, indices).view(stop - start, window[0] * window[1] * window[2], C)


@torch.no_grad()
def gather_context_windows(downsampled: torch.Tensor, *, B: int, D: int, H: int, W: int,
                           window: tuple[int, int, int],
                           cache: ContextIndexCache | None = None) -> torch.Tensor:
    """Copy exactly the original context pixels straight into final windows.

    Input is the unchanged F.interpolate(scale=2) result [B*D,C,H//2,W//2].
    Returning a contiguous tensor preserves the attention input layout while
    avoiding full-resolution zero/fill plus a second window_partition copy.
    """
    if downsampled.device.type != "cpu" or downsampled.dtype != torch.float32:
        raise ValueError("Only CPU FP32 context tensors are supported")
    if downsampled.ndim != 4 or downsampled.shape[0] != B * D or tuple(downsampled.shape[2:]) != (H // 2, W // 2):
        raise ValueError("Half-resolution context shape differs from padded input")
    wd, wh, ww = window
    indices = (context_gather_indices(B, D, H, W, window) if cache is None
               else cache.get(B, D, H, W, window))
    C = downsampled.shape[1]
    # interpolate receives channels-last NCHW in the frozen runtime, making
    # this reshape a view. Nonmatching strides remain correct via reshape's
    # explicit copy; no arithmetic or memory-format conversion is performed.
    source = downsampled.permute(0, 2, 3, 1).reshape(-1, C)
    result = torch.index_select(source, 0, indices)
    return result.view(B * (D // wd) * (H // wh) * (W // ww), wd * wh * ww, C)


def make_fast_part1(arch: ModuleType, cache: ContextIndexCache | None = None) -> Callable:
    """Opt-in forward_part1; attention streaming must be installed separately."""
    @torch.no_grad()
    def forward_part1(self: torch.nn.Module, x: torch.Tensor, mask_matrix: object) -> torch.Tensor:
        if x.device.type != "cpu" or x.dtype != torch.float32:
            raise ValueError("Exact context candidate requires CPU-domain FP32")
        B, D, H, W, C = x.shape
        window, shift = arch.get_window_size((D, H, W), self.window_size, self.shift_size)
        window, shift = tuple(window), tuple(shift)
        x = self.norm1(x)
        pd = (window[0] - D % window[0]) % window[0]
        ph = (window[1] - H % window[1]) % window[1]
        pw = (window[2] - W % window[2]) % window[2]
        # Keep even the zero-padding call identical to the frozen runtime. The
        # candidate deliberately changes only the large-context construction.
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
            context = gather_context_windows(downsampled, B=B, D=Dp, H=Hp, W=Wp, window=window, cache=cache)
            del downsampled
        attended = self.attn(windows, context, mask=mask)
        del windows, context
        attended = attended.view(-1, *(window + (C,)))
        shifted = arch.window_reverse(attended, window, B, Dp, Hp, Wp)
        del attended
        x = torch.roll(shifted, shifts=shift, dims=(1, 2, 3)) if any(v > 0 for v in shift) else shifted
        del shifted
        if pd > 0 or ph > 0 or pw > 0:
            x = x[:, :D, :H, :W, :]
        return self.drop_path(x)

    return forward_part1


def install_fast_context(model: torch.nn.Module, *, max_cache_bytes: int = 256 * 1024 * 1024) -> tuple[Callable, ContextIndexCache]:
    """Replace only TMSA.forward_part1 after frozen attention/offload setup."""
    if model.training:
        raise ValueError("Exact context candidate requires model.eval()")
    modules = [m for m in model.modules() if type(m).__name__ == "TMSA"]
    if not modules:
        raise ValueError("No TMSA modules found")
    arch = importlib.import_module(type(modules[0]).__module__)
    cache = ContextIndexCache(max_cache_bytes)
    function = make_fast_part1(arch, cache)
    saved = []
    for module in modules:
        existed = "forward_part1" in module.__dict__
        saved.append((module, existed, module.__dict__.get("forward_part1")))
        module.forward_part1 = MethodType(function, module)
    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        for module, existed, value in reversed(saved):
            if existed:
                module.forward_part1 = value
            else:
                delattr(module, "forward_part1")
        cache.clear()
        restored = True

    return restore, cache
