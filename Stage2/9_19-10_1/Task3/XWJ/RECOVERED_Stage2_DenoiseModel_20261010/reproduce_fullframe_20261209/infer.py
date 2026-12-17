"""Reproduce the company full-frame phase4/EMA500 RAW and RGB delivery."""

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from collections.abc import Callable

from pipeline import (ROOT, execution_settings, load_config, load_isp,
                      run_scene, source_path, temporal_starts)


def make_progress() -> Callable[[str, dict], None]:
    last_detail = -float("inf")

    def progress(event: str, details: dict) -> None:
        nonlocal last_detail
        if event == "engine_progress":
            engine_event = details.get("engine", {}).get("event")
            if engine_event not in {"phase_start", "phase_complete", "resident_forward_complete"}:
                current = time.monotonic()
                if current - last_detail < 5:
                    return
                last_detail = current
        print(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "event": event,
                          **details}, ensure_ascii=False), flush=True)

    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/company_19scenes.json")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Company dataset directory containing 02_*,04_*,05_* subdirectories")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", help="Exact scene id; repeat to select multiple scenes")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--isp-root", type=Path, default=ROOT / "isp",
                        help="Exact unmodified matrix65 ISP package; its source/requirements SHA256 are checked")
    parser.add_argument("--raw-only", action="store_true",
                        help="Explicitly omit ISP/RGB; produce input/denoised RAW only")
    parser.add_argument("--start", type=int, default=40, help="First zero-based output frame")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--window-batch", type=int, default=128)
    parser.add_argument("--row-batch", type=int, default=65536)
    parser.add_argument("--engine", choices=("resident_v3", "reference_offload"),
                        help="Override the actual per-scene delivery engine recorded in the configuration")
    parser.add_argument("--cuda-memory-limit-gib", type=float,
                        help="Default21 for resident_v3, fixed4 for reference_offload")
    parser.add_argument("--check-only", action="store_true",
                        help="CPU validation of checkpoint/model/code/ISP/source metadata; no inference or output writes")
    args = parser.parse_args()

    config = load_config(args.config)
    available = {scene["id"]: scene for scene in config["scenes"]}
    selected = args.scene if args.scene is not None else list(available)
    if len(selected) != len(set(selected)) or not set(selected) <= set(available):
        parser.error("--scene must be a unique exact id from the scene configuration")
    if min(args.window_batch, args.row_batch) <= 0 or (
            args.cuda_memory_limit_gib is not None and args.cuda_memory_limit_gib <= 0):
        parser.error("Batch sizes and CUDA memory limit must be positive")
    for scene_id in selected:
        scene = available[scene_id]
        source_path(args.data_root, scene)
        temporal_starts(args.start, args.count, scene["frames"])
        execution_settings(scene, args.engine, args.cuda_memory_limit_gib,
                           args.window_batch, args.row_batch)
    if not args.raw_only:
        core, _ = load_isp(args.isp_root)
        for scene_id in selected:
            core.validate_spec(available[scene_id]["isp_spec"])
    if args.output_root.resolve().is_relative_to(args.data_root.resolve()):
        parser.error("Keep the source dataset read-only; choose an output root outside --data-root")

    from model_loader import load_model
    from runtime.fullframe_phase4 import verify_lock

    verify_lock()
    model = load_model(args.checkpoint)
    if args.check_only:
        print(json.dumps({"status": "cpu_checks_passed", "scene_count": len(selected),
                          "source_frames": [args.start, args.start + args.count - 1],
                          "checkpoint_state": "ema", "gpu_inference_started": False,
                          "output_mode": "raw_only" if args.raw_only else "raw_and_rgb",
                          "source_content_hashed": False, "source_metadata_checked": True,
                          "output_written": False}, ensure_ascii=False))
        return

    import cv2
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Production inference requires a CUDA device; --check-only runs on CPU")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    progress = make_progress()

    for scene_id in selected:
        scene = available[scene_id]
        engine = execution_settings(scene, args.engine, args.cuda_memory_limit_gib,
                                    args.window_batch, args.row_batch)
        run_scene(model, scene, config, args.data_root, args.output_root,
                  args.start, args.count, args.device, engine, progress,
                  isp_root=args.isp_root, raw_only=args.raw_only)


if __name__ == "__main__":
    main()
