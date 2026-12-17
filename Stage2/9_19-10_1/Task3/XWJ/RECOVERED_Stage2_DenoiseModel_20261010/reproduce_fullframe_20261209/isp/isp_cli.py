"""CPU CLI: validate, fit, render, run. See README_zh.md."""
import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np
from isp_core import validate_spec, read_raw, prepare_linear, render, tone_rgb, write_png

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def safe(root, rel):
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", str(rel)) or "\\" in str(rel):
        raise ValueError("Use portable relative paths with forward slashes")
    p = (root / p).resolve()
    if not p.is_relative_to(root):
        raise ValueError("Path escapes root")
    return p

def inputs(config, root, selected):
    scenes = config["scenes"]
    names = [s["scene"] for s in scenes]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Empty or duplicate scene names")
    if selected:
        missing = set(selected) - set(names)
        if missing:
            raise ValueError(f"Unknown scenes: {missing}")
        scenes = [s for s in scenes if s["scene"] in selected]
    jobs = []
    for s in scenes:
        validate_spec(s)
        safe(root, s["scene"])
        indices = s["indices"]
        if not indices or len(indices) != len(set(indices)) or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("indices must be unique nonnegative frame numbers")
        if "orginal" not in s["roles"] or not set(s["roles"]) <= {"orginal", "fused"}:
            raise ValueError("roles must include orginal, optionally fused")
        rows = []
        seen = set()
        for role, template in s["roles"].items():
            for i in indices:
                rel = s["scene"] + "/" + template.format(index=i)
                p = safe(root, rel)
                if p in seen:
                    raise ValueError("Input templates map multiple frames/roles to one file")
                seen.add(p)
                expected = s["width"] * s["height"] * 2
                if not p.is_file() or p.stat().st_size != expected:
                    raise ValueError(f"Missing or incorrectly sized RAW: {rel}")
                rows.append((role, i, p))
        jobs.append((s, rows))
    return jobs

def fit_scene(s, rows, target, tolerance):
    refs = [p for role, i, p in rows if role == "orginal"]
    samples, proof = [], []
    for j, p in enumerate(refs):
        x = prepare_linear(read_raw(p, s), s)
        samples.append(x[j % 16::16, (j // 16) % 16::16].reshape(-1, 3).copy())
        proof.append({"name": p.name, "sha256": digest(p)})
    sample = np.concatenate(samples, axis=0)
    def solve(desired):
        lo, hi = -16., 24.
        lowmean = float(tone_rgb(sample, 2**lo).mean(dtype=np.float64))
        highmean = float(tone_rgb(sample, 2**hi).mean(dtype=np.float64))
        if not lowmean <= desired <= highmean:
            raise ValueError(f"Target {desired} unreachable within gain range; sample mean limits {lowmean}, {highmean}")
        for _ in range(24):
            mid = (lo + hi) / 2
            mean = float(tone_rgb(sample, 2**mid).mean(dtype=np.float64))
            if mean < desired:
                lo = mid
            else:
                hi = mid
        return 2**((lo + hi) / 2)
    gain = solve(target)
    for attempt in range(5):
        means = [float(render(read_raw(p, s), s, gain).mean(dtype=np.float64)) for p in refs]
        fullmean = float(np.mean(means))
        print(json.dumps({"stage": "fit", "scene": s["scene"], "attempt": attempt + 1,
                          "gain": gain, "original_mean": fullmean}), flush=True)
        if abs(fullmean - target) <= tolerance:
            return gain, {"reference": "all configured orginal frames, full resolution, encoded RGB8 arithmetic mean",
                          "target": target, "tolerance": tolerance,
                          "original_mean": fullmean, "frame_means": means,
                          "exposure_multiplier": gain, "EV": math.log2(gain),
                          "source_sha256": proof}
        sampled = float(tone_rgb(sample, gain).mean(dtype=np.float64))
        gain = solve(sampled + target - fullmean)
    raise RuntimeError(f"Cannot fit full resolution mean within tolerance: {s['scene']}, {fullmean}")

def execute(args):
    cv2.setNumThreads(2)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if config.get("pipeline") != "matrix65_fine_mean100_v1":
        raise ValueError("Unsupported pipeline configuration")
    root = Path(args.input_root).resolve(strict=True)
    jobs = inputs(config, root, args.scene)
    if args.command == "validate":
        print(json.dumps({"status": "passed", "scenes": len(jobs),
                          "raw_files": sum(len(rows) for s, rows in jobs)}))
        return
    if args.command in ("render", "run"):
        dest = Path(args.output_root).resolve()
        if dest == root or dest.is_relative_to(root) or root.is_relative_to(dest):
            raise ValueError("Input/output trees must be separate")
        if dest.exists():
            raise ValueError("Output root must not exist; use a new output directory")
    if args.command in ("fit", "run"):
        fitpath = Path(args.fitted_config).resolve()
        if fitpath.exists() or fitpath.is_relative_to(root):
            raise ValueError("Fitted config must be a new file outside input root")
        if args.command == "run" and fitpath.is_relative_to(dest):
            raise ValueError("Save fitted config outside the new output directory")
    if args.command in ("fit", "run"):
        target, tol = config.get("target_mean", 100.), config.get("mean_tolerance", .5)
        if not (0 < target < 255 and 0 < tol <= 5):
            raise ValueError("Invalid target or tolerance")
        fitted = copy.deepcopy(config)
        fitted["scenes"] = []
        for s, rows in jobs:
            s = copy.deepcopy(s)
            gain, report = fit_scene(s, rows, target, tol)
            s["exposure_multiplier"] = gain
            s["fit_report"] = report
            fitted["scenes"].append(s)
        fitpath = Path(args.fitted_config).resolve()
        if fitpath.exists() or fitpath.is_relative_to(root):
            raise ValueError("Fitted config must be a new file outside input root")
        save(fitpath, fitted)
        config = fitted
        jobs = inputs(config, root, args.scene)
    if args.command == "fit":
        return
    dest = Path(args.output_root).resolve()
    if dest == root or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise ValueError("Input/output trees must be separate")
    if dest.exists():
        raise ValueError("Output root must not exist; use a new output directory")
    # Check every gain and planned destination before creating any output.
    for s, rows in jobs:
        gain = s["exposure_multiplier"]
        if not math.isfinite(gain) or not 0 < gain <= 2**24:
            raise ValueError("Invalid fitted exposure")
        for role, i, p in rows:
            safe(dest, s["scene"] + "/RGB/" + role + "/" + p.stem + ".png")
            if args.copy_raw:
                safe(dest, s["scene"] + "/RAW/" + role + "/" + p.name)
    dest.mkdir(parents=True)
    measurements, scene_reports = [], []
    for s, rows in jobs:
        gain, role_means = s["exposure_multiplier"], {}
        for role, i, p in rows:
            rgb = render(read_raw(p, s), s, gain)
            out = safe(dest, s["scene"] + "/RGB/" + role + "/" + p.stem + ".png")
            write_png(out, rgb)
            if args.copy_raw:
                rawout = safe(dest, s["scene"] + "/RAW/" + role + "/" + p.name)
                rawout.parent.mkdir(parents=True, exist_ok=True)
                with p.open("rb") as src, rawout.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if digest(rawout) != digest(p):
                    raise RuntimeError("Copied RAW checksum mismatch")
            means = rgb.mean(axis=(0, 1), dtype=np.float64)
            mean = float(means.mean())
            role_means.setdefault(role, []).append(mean)
            measurements.append({"scene": s["scene"], "frame": i, "role": role,
                "exposure_multiplier": gain, "RGB_mean": mean,
                "R_mean": float(means[0]), "G_mean": float(means[1]), "B_mean": float(means[2]),
                "any_channel_255_pixel_percent": float((rgb.max(-1) == 255).mean() * 100)})
        scene_reports.append({"scene": s["scene"], "exposure_multiplier": gain,
                              "role_means": {k: float(np.mean(v)) for k, v in role_means.items()}})
        print(json.dumps({"stage": "rendered", **scene_reports[-1]}), flush=True)
    with (dest / "RGB_MEANS.csv").open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(measurements[0]))
        w.writeheader()
        w.writerows(measurements)
    save(dest / "PROCESSING_REPORT.json", {
        "status": "passed", "pipeline": config["pipeline"],
        "numpy": np.__version__, "opencv": cv2.__version__,
        "scene_count": len(jobs), "PNG_count": len(measurements),
        "RAW_copied": bool(args.copy_raw), "scene_summaries": scene_reports,
        "note": "One orginal-fitted gain shared across roles and frames; fused and individual frames are not forced to target."})
    save(dest / "CONFIG_USED.json", config)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "fit", "render", "run"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--scene", action="append", help="Exact scene ID; repeat to select multiple")
    parser.add_argument("--output-root")
    parser.add_argument("--fitted-config")
    parser.add_argument("--copy-raw", action="store_true")
    args = parser.parse_args()
    if args.command in ("fit", "run") and not args.fitted_config:
        parser.error("fit/run require --fitted-config")
    if args.command in ("render", "run") and not args.output_root:
        parser.error("render/run require --output-root")
    try:
        execute(args)
    except (ValueError, KeyError, OSError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
