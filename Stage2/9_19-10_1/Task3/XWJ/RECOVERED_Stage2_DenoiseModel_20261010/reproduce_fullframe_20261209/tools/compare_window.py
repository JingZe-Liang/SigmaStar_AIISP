"""Compare a complete eight-frame V3 prediction with a saved float32 reference."""

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_loader import CHECKPOINT_SHA256, load_model
from pipeline import load_config, normalize, read_frame, source_path
from runtime.inference import infer_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Saved unclamped float32 [8,4,H,W] .npy reference")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prediction", type=Path,
                        help="Optional destination for the new complete prediction")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/company_19scenes.json")
    parser.add_argument("--scene", default="04__mis20s1__darkroom__iso_064588__capture")
    parser.add_argument("--window-start", type=int, default=36)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-input-sha256")
    args = parser.parse_args()

    config = load_config(args.config)
    scene = next(scene for scene in config["scenes"] if scene["id"] == args.scene)
    source = source_path(args.data_root, scene)
    frames = list(range(args.window_start, args.window_start + 8))
    video = np.stack([normalize(read_frame(source, scene, frame), scene) for frame in frames])
    input_hash = hashlib.sha256(video.tobytes()).hexdigest()
    if args.expected_input_sha256 and input_hash != args.expected_input_sha256:
        raise ValueError("The normalized company input differs from the reference experiment")
    reference = np.load(args.reference, mmap_mode="r", allow_pickle=False)
    if reference.shape != video.shape or reference.dtype != np.float32:
        raise ValueError("Reference must have the same [8,4,H,W] shape and float32 dtype")
    if not np.isfinite(reference).all():
        raise ValueError("Nonfinite reference prediction")

    torch.set_num_threads(4)
    model = load_model(args.checkpoint)
    began = time.monotonic()

    def progress(event: dict) -> None:
        if event["event"] in {"phase_start", "phase_complete", "resident_forward_complete"}:
            print(json.dumps(event), flush=True)

    result = infer_video(model, video, device=args.device, progress=progress)[0]
    scale = np.float32(4095) - np.asarray(scene["model_black"], np.float32)[None, :, None, None]
    delta_dn = np.abs(result - reference) * scale
    maximum, average = float(delta_dn.max()), float(delta_dn.mean(dtype=np.float64))
    passed = maximum <= 0.5 and average <= 0.01
    report = {
        "status": "passed" if passed else "failed",
        "scene_id": scene["id"],
        "source_frame_indices": frames,
        "native_raw_wh": [scene["width"], scene["height"]],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_state": "ema",
        "normalized_input_sha256": input_hash,
        "engine": "resident_v3",
        "phases": [0, 2, 4, 6],
        "external_spatial_tiling": False,
        "seconds": time.monotonic() - began,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "reference_prediction_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
        "prediction_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
        "prediction_digest_definition": "C-order float32 array bytes, excluding the .npy file header",
        "exact_float32": bool(np.array_equal(result, reference)),
        "max_abs_12bit_dn": maximum,
        "mean_abs_12bit_dn": average,
        "thresholds": {"max_abs_12bit_dn": 0.5, "mean_abs_12bit_dn": 0.01},
        "raw_quantization_and_isp_tested": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.prediction:
        args.prediction.parent.mkdir(parents=True, exist_ok=True)
        with args.prediction.open("wb") as output:
            np.save(output, result, allow_pickle=False)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("The complete-window numerical comparison failed")


if __name__ == "__main__":
    main()
