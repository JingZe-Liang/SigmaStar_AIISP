"""Portable entry for the production four-phase, whole-spatial-domain runtime."""

from collections.abc import Callable

import numpy as np
import torch

from runtime import fast_fullframe_gpu_v3, fullframe_phase4
from runtime.company_phase4_padding import crop_prediction, pad_video_bottom_right


def infer_video(
    model: torch.nn.Module,
    video: np.ndarray,
    device: str = "cuda:0",
    window_batch: int = 128,
    row_batch: int = 65536,
    cuda_memory_limit_gib: float | None = None,
    cpu_skips: bool = True,
    progress: Callable[[dict], None] | None = None,
    engine: str = "resident_v3",
) -> np.ndarray:
    """Return unclamped float32 [1,8,4,H,W] at the original packed dimensions.

    The caller owns temporal-window aggregation and performs a single final
    clamp, RAW quantization, and ISP render. Attention-window/token batches are
    only memory scheduling; every phase evaluates the whole spatial domain.
    The optional CUDA cap defaults to 21 GiB for resident_v3, or the archived
    4 GiB for reference_offload. The latter keeps its fixed batches and host
    memory guards (38 GiB before a phase and 8 GiB while running).
    """
    fullframe_phase4.verify_lock()
    if window_batch <= 0 or row_batch <= 0:
        raise ValueError("Native attention-window and row batches must be positive")
    if engine not in {"resident_v3", "reference_offload"}:
        raise ValueError("Expected resident_v3 or reference_offload engine")
    if cuda_memory_limit_gib is None:
        cuda_memory_limit_gib = 4 if engine == "reference_offload" else 21
    if not np.isfinite(cuda_memory_limit_gib) or cuda_memory_limit_gib <= 0:
        raise ValueError("CUDA allocator limit must be finite and positive")
    if engine == "reference_offload" and cuda_memory_limit_gib != 4:
        raise ValueError("The archived reference_offload engine uses exactly a 4 GiB allocator cap")
    if engine == "reference_offload" and (window_batch != 128 or row_batch != 65536 or not cpu_skips):
        raise ValueError("The archived reference_offload engine uses fixed batches 128/65536 and CPU features")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Both fullframe inference engines require CUDA")
    fraction = cuda_memory_limit_gib * 1024**3 / torch.cuda.get_device_properties(target).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("CUDA allocator limit exceeds the selected GPU memory")
    torch.cuda.set_per_process_memory_fraction(fraction, target)
    padded, padding = pad_video_bottom_right(video)

    def forward(phase_input: np.ndarray) -> np.ndarray:
        return fast_fullframe_gpu_v3.forward_fullframe(
            model,
            phase_input,
            device=target,
            window_batch=window_batch,
            row_batch=row_batch,
            cpu_skips=cpu_skips,
            progress=progress,
            lazy_context=True,
            reuse_window_buffer=True,
        )

    previous_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        if engine == "reference_offload":
            prediction = fullframe_phase4.infer_with_model(model, padded, target, progress)
        else:
            prediction = fullframe_phase4.infer(padded, forward, progress)
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark
    return crop_prediction(prediction, padding)
