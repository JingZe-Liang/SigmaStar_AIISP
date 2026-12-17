"""Explicit size adapter outside the frozen company_fullframe_phase4_v1 package.

No resize, RAW mosaic padding, channel mixing, clipping, or model call occurs
here.  Inference applies these helpers around the unchanged frozen infer().
The bottom/right adapter is a separately recorded extension of the validated
spatial recipe; coordinate tests are not a model-quality validation.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PackedPadding:
    original_height: int
    original_width: int
    padded_height: int
    padded_width: int
    bottom: int
    right: int
    mode: str = "reflect_per_CFA_channel_bottom_right"

    def to_dict(self):
        return asdict(self)


def pad_video_bottom_right(video):
    """Return FP32 [8,4,H',W'] and its immutable padding receipt.

    H'/W' are the smallest multiples of eight.  Original packed coordinates
    retain their top-left origin.  Already supported dimensions are an exact
    no-op, including object identity.  Padding operates only on spatial axes.
    """
    if (not isinstance(video, np.ndarray) or video.dtype != np.float32 or
            video.ndim != 4 or video.shape[:2] != (8, 4)):
        raise ValueError("Expected normalized float32 [8,4,H,W]")
    h, w = video.shape[-2:]
    if min(h, w) <= 14:
        raise ValueError("Packed H/W must exceed 14")
    if not np.isfinite(video).all() or video.min() < 0 or video.max() > 1:
        raise ValueError("Input must already be normalized and clipped to [0,1]")
    bottom, right = (-h) % 8, (-w) % 8
    padding = PackedPadding(h, w, h + bottom, w + right, bottom, right)
    if bottom == right == 0:
        return video, padding
    padded = np.pad(video, ((0, 0), (0, 0), (0, bottom), (0, right)),
                    mode="reflect")
    return padded, padding


def crop_prediction(prediction, padding):
    """Crop an UNCLAMPED frozen [1,8,4,H',W'] prediction to native support.

    A cropped result is contiguous and owns only the original support, so a
    saved native result need not retain a padded backing allocation.
    """
    if not isinstance(padding, PackedPadding):
        raise ValueError("Expected PackedPadding from pad_video_bottom_right")
    h, w = padding.original_height, padding.original_width
    if (min(h, w) <= 14 or padding.bottom != (-h) % 8 or
            padding.right != (-w) % 8 or padding.padded_height != h + padding.bottom or
            padding.padded_width != w + padding.right or
            padding.mode != "reflect_per_CFA_channel_bottom_right"):
        raise ValueError("Invalid padding receipt")
    expected = (1, 8, 4, padding.padded_height, padding.padded_width)
    if (not isinstance(prediction, np.ndarray) or prediction.dtype != np.float32 or
            prediction.shape != expected):
        raise ValueError(f"Expected unclamped float32 prediction {expected}")
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite prediction")
    if padding.bottom == padding.right == 0:
        return prediction
    return prediction[..., :h, :w].copy(order="C")

