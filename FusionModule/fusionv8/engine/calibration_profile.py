"""Bind checkpoints to the exact normalization table used by this experiment."""

import hashlib
import json
from pathlib import Path


def calibration_profile() -> dict:
    table = json.loads(Path(__file__).with_name("calibration.json").read_text(encoding="utf-8"))
    canonical = json.dumps(table, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(), "table": table}


def validate_checkpoint_calibration(checkpoint: dict) -> None:
    if checkpoint.get("calibration_version") != 8 or checkpoint.get("calibration_profile") != calibration_profile():
        raise ValueError("Checkpoint normalization differs from this per-stream black-level experiment")
