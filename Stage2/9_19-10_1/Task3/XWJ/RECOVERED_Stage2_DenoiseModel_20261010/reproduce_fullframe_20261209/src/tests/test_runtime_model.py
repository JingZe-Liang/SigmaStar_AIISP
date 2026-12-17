"""CPU contracts for CFA alignment, unclamped fusion, and native scheduling."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))

from model import STaR_RAW_arch as arch
from model_loader import build_model
from runtime import fast_fullframe_gpu_v3 as v3
from runtime.company_phase4_padding import crop_prediction, pad_video_bottom_right
from runtime.fullframe_phase4 import infer, verify_lock


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads() -> None:
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


def test_portable_runtime_lock() -> None:
    assert verify_lock()["id"] == "company_fullframe_phase4_v1"


def test_phases_align_without_mixing_cfa_channels() -> None:
    values = np.linspace(0, 1, 8 * 4 * 24 * 32, dtype=np.float32)
    video = values.reshape(8, 4, 24, 32)
    calls = []

    def identity(padded: np.ndarray) -> np.ndarray:
        phase = (0, 2, 4, 6)[len(calls)]
        aligned = padded[..., 8 + phase:32 + phase, 8 + phase:40 + phase]
        np.testing.assert_array_equal(aligned, video)
        np.testing.assert_array_equal(padded[..., 7 + phase, 8 + phase], video[..., 1, 0])
        calls.append(padded.shape)
        return padded[None].copy()

    result = infer(video, identity)
    assert calls == [(8, 4, 40, 48)] * 4
    np.testing.assert_array_equal(result[0], video)


def test_negative_and_overrange_predictions_are_averaged_unclamped() -> None:
    video = np.zeros((8, 4, 24, 32), np.float32)
    values = iter((-1.0, 2.0, 0.8, 0.8))

    def predictor(padded: np.ndarray) -> np.ndarray:
        return np.full((1, *padded.shape), next(values), dtype=np.float32)

    expected = np.float32(0)
    for value in (-1.0, 2.0, 0.8, 0.8):
        expected += np.float32(value) * np.float32(0.25)
    result = infer(video, predictor)
    np.testing.assert_array_equal(result, np.full(result.shape, expected, np.float32))
    assert expected != np.mean(np.clip([-1.0, 2.0, 0.8, 0.8], 0, 1))


def test_packed_bottom_reflection_and_native_crop() -> None:
    video = np.broadcast_to(np.arange(540, dtype=np.float32)[None, None, :, None] / 540,
                            (8, 4, 540, 32)).copy()
    padded, receipt = pad_video_bottom_right(video)
    assert padded.shape == (8, 4, 544, 32)
    np.testing.assert_array_equal(padded[..., :540, :], video)
    np.testing.assert_array_equal(padded[..., 540:544, :], video[..., 538:534:-1, :])
    prediction = padded[None] * np.float32(3) - np.float32(1)
    native = crop_prediction(prediction, receipt)
    np.testing.assert_array_equal(native, prediction[..., :540, :])
    assert native.dtype == np.float32 and native.shape == (1, 8, 4, 540, 32)


@pytest.mark.parametrize("shape", [(8, 4, 23, 32), (7, 4, 24, 32)])
def test_frozen_recipe_rejects_silent_resizing(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        infer(np.zeros(shape, np.float32), lambda value: value[None])


def test_single_copy_roll_preserves_signed_zero_and_noncontiguous_input() -> None:
    source = torch.arange(2 * 8 * 9 * 11 * 3, dtype=torch.float32).reshape(2, 8, 9, 11, 3)
    source.view(-1)[0] = -0.0
    for value in (source, source.transpose(2, 3)):
        for shifts in ((0, 0, 0), (3, 4, 4), (-3, -4, -4), (100, -100, 8)):
            expected = torch.roll(value, shifts=shifts, dims=(1, 2, 3))
            actual = v3.single_copy_roll(value, shifts)
            assert torch.equal(actual.contiguous().view(torch.int32),
                               expected.contiguous().view(torch.int32))


def test_scatter_is_bijective_and_matches_dense_reverse_roll_crop() -> None:
    batch, native, padded, window = 2, (8, 13, 19), (12, 16, 24), (6, 8, 8)
    depth, height, width = native
    pd, ph, pw = padded
    value = torch.arange(batch * pd * ph * pw * 3, dtype=torch.float32).reshape(batch, pd, ph, pw, 3)
    value.view(-1)[0] = -0.0
    windows = arch.window_partition(value, window)
    for shift in ((0, 0, 0), (3, 4, 4), (-1, 5, 20)):
        indices, keep = v3.native_indices(B=batch, native=native, padded=padded,
                                         window=window, shift=shift, start=0,
                                         stop=len(windows), device="cpu")
        counts = torch.bincount(indices[keep], minlength=batch * depth * height * width)
        assert torch.equal(counts, torch.ones_like(counts))
        output = torch.full((batch, depth, height, width, 3), torch.nan)
        for start in range(0, len(windows), 7):
            v3.scatter_window_batch(output, windows[start:start + 7], padded=padded,
                                    window=window, shift=shift, start=start)
        dense = arch.window_reverse(windows, window, batch, pd, ph, pw)
        expected = torch.roll(dense, shifts=shift, dims=(1, 2, 3))[:, :depth, :height, :width]
        assert torch.equal(output.contiguous().view(torch.int32),
                           expected.contiguous().view(torch.int32))


def test_full_architecture_scheduler_matches_native_cpu_forward_and_restores() -> None:
    torch.manual_seed(20261217)
    model = build_model().eval().requires_grad_(False)
    video = torch.rand(1, 8, 4, 64, 64)
    original_mask = arch.compute_mask
    original_features = model.forward_features
    with torch.inference_mode():
        expected = model(video)
        undo, stats = v3.install_resident_scheduler(model, "cpu", window_batch=7,
                                                   row_batch=257, offload_skips=True)
        try:
            actual = model(video)
        finally:
            undo()
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)
    assert stats["attention_chunks"] > stats["attention_calls"]
    assert stats["native_output_scatter"] and stats["single_copy_roll"]
    assert arch.compute_mask is original_mask
    assert model.forward_features == original_features
    assert not torch.cuda.is_initialized()
