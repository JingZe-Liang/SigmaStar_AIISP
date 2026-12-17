"""Load the exact B_motion_balanced step500 EMA architecture on CPU."""

import hashlib
from pathlib import Path

import torch

from model.STaR_RAW_arch import RViDeformer


CHECKPOINT_SHA256 = "7167824da763d5f48bdceb22afaf39c67c0c44c5bbeee83bf1d34411c3a445b6"
EMA_STATE_SHA256 = "c099ef8f4439b6261e54a11f3400796b5e1ad0bf7d5dac45cccf55be18b89513"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def state_digest(state: dict[str, torch.Tensor]) -> str:
    """Hash sorted names, NumPy dtype/shape representations, and tensor bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def build_model() -> RViDeformer:
    """Keep every constructor argument identical to finetune.a3.build_rvideformer."""
    return RViDeformer(
        upscale=1,
        img_size=[8, 64, 64],
        window_size=[6, 8, 8],
        depths=[4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2],
        indep_reconsts=[11, 12],
        embed_dims=[84, 84, 84, 84, 84, 84, 84, 108, 108, 108, 108],
        num_heads=[6] * 11,
        spynet_path=None,
        pa_frames=2,
        deformable_groups=12,
    )


def load_model(checkpoint: Path | str) -> RViDeformer:
    """Reject another checkpoint; load this release's EMA with strict keys/shapes."""
    path = Path(checkpoint)
    if file_sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 does not match the published B500 checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["arm"] != "B_motion_balanced" or payload["step"] != 500:
        raise ValueError("Expected B_motion_balanced, additional step500")
    if state_digest(payload["ema"]) != EMA_STATE_SHA256:
        raise ValueError("Checkpoint EMA tensor digest does not match")
    model = build_model().cpu().float().eval().requires_grad_(False)
    model.load_state_dict(payload["ema"], strict=True)
    if state_digest(model.state_dict()) != EMA_STATE_SHA256:
        raise ValueError("Loaded model differs from the checkpoint EMA")
    return model
