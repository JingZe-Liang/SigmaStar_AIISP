"""Standalone matrix65 + fine ISP. Input/output arrays use RGB order."""
import math
from pathlib import Path
import cv2
import numpy as np

MATRIX65 = np.asarray([
 [0.7675600051879883, 0.46487998962402344, -0.23243999481201172],
 [0.09256000071763992, 0.8148800134658813, 0.09256000071763992],
 [-0.23243999481201172, 0.46487998962402344, 0.7675600051879883]], np.float32)
YW = np.asarray([.2126, .7152, .0722], np.float32)

def validate_spec(s):
    for k in ("width", "height"):
        if type(s[k]) is not int or s[k] < 8 or s[k] % 2:
            raise ValueError(k + " must be an even integer >=8")
    c = s["raw"]
    if type(c["shift"]) is not int or not 0 <= c["shift"] <= 15:
        raise ValueError("RAW shift must be 0..15")
    if not (math.isfinite(c["black"]) and math.isfinite(c["white"])
            and 0 <= c["black"] < c["white"] <= 65535 / (1 << c["shift"])):
        raise ValueError("Invalid black/white levels or bit alignment")
    wb = np.asarray(s["wb_gains_rgb"], dtype=float)
    if wb.shape != (3,) or not np.isfinite(wb).all() or (wb <= 0).any():
        raise ValueError("wb_gains_rgb must contain three positive finite gains")
    if s["cfa"] not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        raise ValueError("Unsupported Bayer pattern")
    if not math.isfinite(s["fixed_scale"]) or s["fixed_scale"] <= 0:
        raise ValueError("fixed_scale must be positive")

def read_raw(path, s):
    path = Path(path)
    expected = s["width"] * s["height"] * 2
    if path.stat().st_size != expected:
        raise ValueError(f"RAW byte size mismatch: {path}; expected {expected}")
    return np.fromfile(path, dtype="<u2").reshape(s["height"], s["width"])

def prepare_linear(code, s):
    c = s["raw"]
    if code.shape != (s["height"], s["width"]) or code.dtype != np.uint16:
        raise ValueError("Expected uint16 Bayer mosaic with configured dimensions")
    mosaic = np.clip((code.astype(np.float32) / (1 << c["shift"]) - c["black"])
                     / (c["white"] - c["black"]), 0, 1)
    raw16 = np.clip(mosaic * 65535.0, 0, 65535).astype(np.uint16)
    codes = {
        "RGGB": cv2.COLOR_BayerRGGB2RGB_EA,
        "BGGR": cv2.COLOR_BayerBGGR2RGB_EA,
        "GRBG": cv2.COLOR_BayerGRBG2RGB_EA,
        "GBRG": cv2.COLOR_BayerGBRG2RGB_EA}
    x = cv2.demosaicing(raw16, codes[s["cfa"]]).astype(np.float32) / 65535.0
    x = x * np.asarray(s["wb_gains_rgb"], np.float32)
    return np.maximum(x @ MATRIX65.T, 0) * np.float32(s["fixed_scale"])

def tone_rgb(x, gain):
    if not math.isfinite(gain) or not 0 < gain <= 2**24:
        raise ValueError("Exposure multiplier must be positive, finite and <=2**24")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Linear RGB must be finite and nonnegative")
    y = x @ YW
    a = y * np.float32(gain)
    target = (a / (1 + a)) ** np.float32(.8)
    scale = np.divide(target, y, out=np.zeros_like(y), where=y > 0)
    z = x * scale[..., None]
    peak = z.max(-1)
    t = np.minimum(1, (1 - target) / np.maximum(peak - target, 1e-12))
    linear = target[..., None] + t[..., None] * (z - target[..., None])
    if not np.isfinite(linear).all():
        raise ValueError("Nonfinite tone output")
    image = np.clip(linear, 0, 1)
    srgb = np.where(image <= .0031308, 12.92 * image,
                    1.055 * np.power(image, 1.0 / 2.4) - .055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)

def render(code, s, gain):
    return tone_rgb(prepare_linear(code, s), gain)

def write_png(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                              [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    with path.open("xb") as f:
        f.write(encoded.tobytes())
    check = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if check is None or not np.array_equal(cv2.cvtColor(check, cv2.COLOR_BGR2RGB), rgb):
        raise RuntimeError("PNG pixel roundtrip failed")
