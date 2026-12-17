"""Portable integration checks; no real data or model required."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
from isp_core import MATRIX65, prepare_linear, render, tone_rgb, validate_spec

HERE = Path(__file__).resolve().parent

def main():
    cv2.setNumThreads(2)
    spec = {"scene": "demo/100x/scene1", "width": 64, "height": 48,
            "raw": {"shift": 0, "black": 0, "white": 4095},
            "cfa": "RGGB", "wb_gains_rgb": [1., 1., 1.], "fixed_scale": 1.,
            "indices": [0, 1],
            "roles": {"orginal": "RAW/orginal/frame_{index:04d}_original.RAW",
                      "fused": "RAW/fused/frame_{index:04d}_fused.RAW"}}
    validate_spec(spec)
    observed = {}
    colors = {"R": .7, "G": .4, "B": .1}
    for cfa in ("RGGB", "BGGR", "GRBG", "GBRG"):
        s = copy.deepcopy(spec)
        s["cfa"] = cfa
        raw = np.empty((48, 64), np.uint16)
        for k, ch in enumerate(cfa):
            raw[k // 2::2, k % 2::2] = round(colors[ch] * 4095)
        got = prepare_linear(raw, s)[4:-4, 4:-4].mean((0, 1))
        expected = np.maximum(np.array([.7, .4, .1], np.float32) @ MATRIX65.T, 0)
        assert np.allclose(got, expected, atol=.0004), (cfa, got, expected)
        observed[cfa] = got.tolist()
    # Neutral colors and linear luminance are preserved by the matrix itself.
    assert np.allclose(MATRIX65.sum(1), 1, atol=1e-6)
    y = np.array([.2126, .7152, .0722], np.float32)
    assert np.allclose(y @ MATRIX65, y, atol=1e-6)
    assert not tone_rgb(np.zeros((8, 8, 3), np.float32), 100).any()
    for gain in (.01, 1, 100, 2**24):
        pixels = tone_rgb(np.array([[0, 0, 0], [.01, .03, .02], [100, 1, 3]], np.float32), gain)
        assert pixels.dtype == np.uint8 and pixels.shape == (3, 3)
    with tempfile.TemporaryDirectory(prefix="matrix65_isp_") as tmp:
        tmp = Path(tmp)
        inp = tmp / "input"
        fingerprints = {}
        for role in spec["roles"]:
            for i in spec["indices"]:
                path = inp / spec["scene"] / spec["roles"][role].format(index=i)
                path.parent.mkdir(parents=True, exist_ok=True)
                yy, xx = np.mgrid[:48, :64]
                raw = (300 + xx * 18 + yy * 7 + i * 40).astype("<u2")
                if role == "fused":
                    raw = (raw + 20).astype("<u2")
                raw.tofile(path)
                fingerprints[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        config = {"pipeline": "matrix65_fine_mean100_v1", "target_mean": 100.,
                  "mean_tolerance": .5, "scenes": [spec]}
        cfg = tmp / "config.json"
        cfg.write_text(json.dumps(config), encoding="utf-8")
        def run(*args, ok=True):
            result = subprocess.run([sys.executable, "-B", str(HERE / "isp_cli.py"), *args],
                                    cwd=tmp, capture_output=True, text=True)
            assert (result.returncode == 0) == ok, (result.stdout, result.stderr)
            return result
        run("validate", "--config", str(cfg), "--input-root", str(inp))
        fitpath, output = tmp / "fitted.json", tmp / "output"
        run("run", "--config", str(cfg), "--input-root", str(inp),
            "--fitted-config", str(fitpath), "--output-root", str(output), "--copy-raw")
        fitted = json.loads(fitpath.read_text())
        assert abs(fitted["scenes"][0]["fit_report"]["original_mean"] - 100) <= .5
        report = json.loads((output / "PROCESSING_REPORT.json").read_text())
        assert report["PNG_count"] == 4
        assert abs(report["scene_summaries"][0]["role_means"]["orginal"] - 100) <= .5
        assert len(list(output.rglob("*.RAW"))) == 4
        reused = tmp / "reused"
        run("render", "--config", str(fitpath), "--input-root", str(inp),
            "--output-root", str(reused))
        for p in output.rglob("*.png"):
            assert p.read_bytes() == (reused / p.relative_to(output)).read_bytes()
        run("render", "--config", str(fitpath), "--input-root", str(inp),
            "--output-root", str(output), ok=False)
        run("render", "--config", str(fitpath), "--input-root", str(inp),
            "--output-root", str(inp / "inside"), ok=False)
        for p, sha in fingerprints.items():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
        bad = copy.deepcopy(config)
        bad["scenes"][0]["width"] += 2
        badpath = tmp / "bad.json"
        badpath.write_text(json.dumps(bad), encoding="utf-8")
        run("validate", "--config", str(badpath), "--input-root", str(inp), ok=False)
    print(json.dumps({"status": "passed", "CFA_checks": observed,
                      "matrix_neutral_luminance_preservation": True,
                      "synthetic_fit_within_0_5": True, "CLI_from_other_cwd": True,
                      "fitted_config_reuse_exact_PNG": True, "RAW_copy_SHA_equal": True,
                      "reject_existing_or_overlapping_output": True,
                      "reject_RAW_size_mismatch": True, "source_unchanged": True}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
