"""Portable scene I/O and temporal fusion for the delivered phase4 model."""

import fcntl
import hashlib
import importlib.util
import json
import math
import os
import platform
from pathlib import Path
import sys
import time
from types import ModuleType
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = (1, 2, 3, 4, 4, 3, 2, 1)
CHECKPOINT_SHA256 = "7167824da763d5f48bdceb22afaf39c67c0c44c5bbeee83bf1d34411c3a445b6"
ISP_SHA256 = {
    "isp_core.py": "34c137db5bdeb4b5719a51a8d7dd94ac3f8757dbca19f1144d1bbc68eacc3470",
    "isp_cli.py": "552dea0791f4a265123d475fca9086ac9b9531d6b982858d688470fe9d1c9385",
    "requirements-reproduce.txt": "f92b0a1062542bb78b827e6306d00aa8983824f9ca8190aa805bdfdce80255f6",
    "requirements.txt": "046d50c036a8457655d1c4b67c443ab0846acfa45f1275b67463195341a827cb",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value: object) -> str:
    content = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8") as destination:
        json.dump(value, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    temporary.replace(path)


def write_bytes(path: Path, content: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing output differs; choose a new output root: {path}")
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
        with temporary.open("wb") as destination:
            destination.write(content)
            destination.flush()
            os.fsync(destination.fileno())
        temporary.replace(path)
    return {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def write_array(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = np.load(path, mmap_mode="r", allow_pickle=False)
        if existing.dtype != value.dtype or not np.array_equal(existing, value):
            raise ValueError(f"Existing cache differs: {path}")
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
        with temporary.open("wb") as destination:
            np.save(destination, value, allow_pickle=False)
            destination.flush()
            os.fsync(destination.fileno())
        temporary.replace(path)


def package_code_sha256() -> str:
    files = list(ROOT.glob("*.py"))
    for directory in ("model", "runtime", "isp", "tools"):
        files.extend(path for path in (ROOT / directory).rglob("*.py")
                     if not {".venv", "venv", "__pycache__"}.intersection(path.relative_to(ROOT).parts))
    files = sorted(files)
    return object_sha256({str(path.relative_to(ROOT)): file_sha256(path) for path in files})


def execution_environment(device: str) -> dict:
    import cv2
    import torch
    import torchvision

    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Production environment binding requires the selected CUDA GPU")
    properties = torch.cuda.get_device_properties(target)
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu_name": properties.name,
            "gpu_compute_capability": [properties.major, properties.minor],
            "gpu_total_memory_bytes": properties.total_memory}


def safe_relative(value: str) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a safe relative path: {value!r}")
    return path


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["schema"] != "company_fullframe_reproduction_v1" or
            config["algorithm_id"] != "company_fullframe_phase4_v1" or
            config["checkpoint"]["sha256"] != CHECKPOINT_SHA256 or
            config["checkpoint"]["state"] != "ema" or
            config["checkpoint"]["arm"] != "B_motion_balanced"):
        raise ValueError("Configuration does not describe the delivered EMA/phase4 recipe")
    if (config["temporal"] != {"window": 8, "stride": 4, "source_step": 1,
                                "weights": list(WEIGHTS)} or
            config["reference_frame_start"] != 40 or config["reference_frame_count"] != 100):
        raise ValueError("The reference temporal recipe and ISP fit frames are fixed")
    if (config["isp"]["pipeline"] != "matrix65_fine_mean100_v1" or
            config["isp"]["reference_fit_target_mean"] != 100.0 or
            config["isp"]["reference_fit_tolerance"] != 0.5 or
            config["isp"]["fit_from_input_only"] is not True or
            config["isp"]["same_scene_gain_for_input_and_denoised"] is not True):
        raise ValueError("The delivered ISP exposure recipe is fixed")
    ids, output_paths = set(), set()
    for scene in config["scenes"]:
        relative = str(safe_relative(scene["relative_scene"]))
        source_relative = safe_relative(scene["source_relative_path"])
        if (scene["id"] in ids or relative in output_paths or
                len(safe_relative(scene["output_name"]).parts) != 1):
            raise ValueError("Scene identifiers and output paths must be unique")
        ids.add(scene["id"])
        output_paths.add(relative)
        if (scene["sensor"] not in {"MIS20S1", "SC465SL"} or scene["iso"] < 12800 or
                not scene["output_name"].endswith("__capture") or
                scene["cfa"] != "RGGB" or source_relative.suffix.lower() != ".raw" or
                scene["execution_engine"] not in {"reference_offload", "resident_v3"}):
            raise ValueError("Only the selected high-ISO company capture streams are supported")
        width, height, frames = scene["width"], scene["height"], scene["frames"]
        if (not all(isinstance(value, int) for value in (width, height, frames)) or
                min(width, height) < 32 or width % 2 or height % 2 or frames < 144 or
                scene["source_size_bytes"] != width * height * frames * 2 or
                scene["bit_shift"] not in range(5)):
            raise ValueError("Invalid RAW stream dimensions, frame count, or storage shift")
        black = np.asarray(scene["model_black"], np.float32)
        if black.shape != (4,) or not np.isfinite(black).all() or np.any(black < 0) or np.any(black >= 4095):
            raise ValueError("Expected four finite model black levels below 4095")
        spec = scene["isp_spec"]
        if (spec["width"] != width or spec["height"] != height or spec["cfa"] != "RGGB" or
                spec["raw"]["shift"] != scene["bit_shift"]):
            raise ValueError("ISP dimensions/CFA/storage shift disagree with the model input")
    if not ids:
        raise ValueError("No scenes in configuration")
    return config


def source_path(data_root: Path, scene: dict) -> Path:
    root = data_root.resolve()
    path = (root / safe_relative(scene["source_relative_path"])).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source resolves outside the supplied company dataset root")
    if not path.is_file() or path.stat().st_size != scene["source_size_bytes"]:
        raise ValueError(f"Missing RAW stream or incorrect byte count: {path}")
    return path


def temporal_starts(start: int, count: int, frames: int) -> list[int]:
    if start < 4 or count < 1:
        raise ValueError("Frame numbers are zero-based; require --start >= 4 and --count >= 1")
    starts = list(range(start // 4 * 4 - 4, (start + count - 1) // 4 * 4 + 1, 4))
    if starts[0] < 0 or starts[-1] + 8 > frames:
        raise ValueError("Requested frames do not have both complete adjacent-eight-frame windows")
    return starts


def execution_settings(scene: dict, engine_override: str | None, memory_limit: float | None,
                       window_batch: int, row_batch: int) -> dict:
    engine = engine_override if engine_override is not None else scene["execution_engine"]
    if engine not in {"reference_offload", "resident_v3"} or min(window_batch, row_batch) <= 0:
        raise ValueError("Unknown engine or nonpositive batching limits")
    default = 4 if engine == "reference_offload" else 21
    limit = memory_limit if memory_limit is not None else default
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("CUDA memory limit must be positive and finite")
    if engine == "reference_offload" and (limit != 4 or window_batch != 128 or row_batch != 65536):
        raise ValueError("The historical reference engine uses fixed4GiB/window_batch128/row_batch65536")
    return {"window_batch": window_batch, "row_batch": row_batch,
            "cuda_memory_limit_gib": limit, "cpu_skips": True, "engine": engine}


def read_frame(path: Path, scene: dict, index: int) -> np.ndarray:
    if not 0 <= index < scene["frames"]:
        raise ValueError("Source frame index out of range")
    size = scene["width"] * scene["height"] * 2
    with path.open("rb") as source:
        source.seek(index * size)
        content = source.read(size)
    if len(content) != size:
        raise ValueError(f"Truncated RAW frame {index}: {path}")
    return np.frombuffer(content, dtype="<u2").reshape(scene["height"], scene["width"]).copy()


def normalize(code: np.ndarray, scene: dict) -> np.ndarray:
    dn = code.astype(np.float32) / np.float32(1 << scene["bit_shift"])
    packed = np.stack([dn[0::2, 0::2], dn[0::2, 1::2], dn[1::2, 0::2], dn[1::2, 1::2]])
    black = np.asarray(scene["model_black"], np.float32)[:, None, None]
    return np.clip((packed - black) / (4095 - black), 0, 1).astype(np.float32)


def quantize(prediction: np.ndarray, scene: dict) -> np.ndarray:
    expected = (4, scene["height"] // 2, scene["width"] // 2)
    if prediction.shape != expected or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
        raise ValueError(f"Expected a finite unclamped FP32 prediction {expected}")
    black = np.asarray(scene["model_black"], np.float32)[:, None, None]
    dn = np.clip(prediction, 0, 1) * (4095 - black) + black
    mosaic = np.empty((scene["height"], scene["width"]), np.float32)
    for channel, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        mosaic[y::2, x::2] = dn[channel]
    return np.clip(np.round(mosaic), 0, 4095).astype("<u2") << scene["bit_shift"]


def frame_relative(scene: dict, frame: int, role: str, extension: str) -> Path:
    folder = "RAW" if extension == "raw" else "RGB"
    return Path(folder) / role / f"{scene['output_name']}__frame_{frame:06d}__{role}.{extension}"


def isp_source_identity(root: Path) -> dict[str, str]:
    for name, expected in ISP_SHA256.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"The exact delivered matrix65 ISP dependency is missing: {path}")
        if file_sha256(path) != expected:
            raise ValueError(f"ISP dependency differs from the delivered unmodified package: {path}")
    return dict(ISP_SHA256)


def load_isp(root: Path = ROOT / "isp") -> tuple[ModuleType, ModuleType]:
    isp_source_identity(root)
    modules = []
    for stem in ("isp_core", "isp_cli"):
        path = root / f"{stem}.py"
        spec = importlib.util.spec_from_file_location(stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[stem] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[0], modules[1]


def source_content_sha256(path: Path, scene: dict, indices: list[int]) -> str:
    initial = path.stat()
    digest = hashlib.sha256()
    for frame in indices:
        digest.update(read_frame(path, scene, frame).tobytes())
    final = path.stat()
    if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
        raise ValueError("Source RAW changed while its content was being checked")
    return digest.hexdigest()


@contextmanager
def scene_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process owns scene output: {directory}") from error
        yield


def bind_request(path: Path, request: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != request:
            raise ValueError(f"Existing output/cache belongs to another request: {path}")
    else:
        if any(item.name != ".writer.lock" for item in path.parent.iterdir()):
            raise ValueError(f"Nonempty output without a request receipt: {path.parent}")
        save_json(path, request)


def prepare_isp(scene: dict, directory: Path, config: dict, request: dict,
                path: Path, core: ModuleType, cli: ModuleType,
                reference: Path, progress: Callable[[str, dict], None]) -> dict:
    receipt = directory / "ISP_CONFIG_USED.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        body = {key: value for key, value in saved.items() if key != "body_sha256"}
        if saved.get("body_sha256") != object_sha256(body):
            raise ValueError("ISP receipt content checksum disagrees")
        if saved["request_sha256"] != object_sha256(request):
            raise ValueError("ISP receipt belongs to another request")
        expected_spec = dict(scene["isp_spec"], scene=scene["relative_scene"])
        static_spec = {key: value for key, value in saved["spec"].items() if key != "exposure_multiplier"}
        gain, proof = saved["spec"]["exposure_multiplier"], saved["fit_report"]
        if (static_spec != expected_spec or saved["reference_frame_indices"] != list(range(40, 140)) or
                saved["input_and_denoised_share_gain"] is not True or saved["no_per_frame_exposure_fit"] is not True or
                not math.isfinite(gain) or not 0 < gain <= 2**24 or proof["exposure_multiplier"] != gain or
                proof["target"] != config["isp"]["reference_fit_target_mean"] or
                proof["tolerance"] != config["isp"]["reference_fit_tolerance"] or
                not math.isfinite(proof["original_mean"]) or abs(proof["original_mean"] - 100) > 0.5 or
                len(proof["frame_means"]) != 100 or not np.isfinite(proof["frame_means"]).all() or
                abs(float(np.mean(proof["frame_means"])) - proof["original_mean"]) > 1e-9):
            raise ValueError("ISP receipt disagrees with the fixed scene specification or100-input fit")
        expected_sources = [{"name": f"frame_{frame:06d}.raw",
                             "sha256": hashlib.sha256(read_frame(path, scene, frame).tobytes()).hexdigest()}
                            for frame in range(40, 140)]
        if proof["source_sha256"] != expected_sources:
            raise ValueError("ISP fit proof does not match the100 reference input RAW frames")
        core.validate_spec(saved["spec"])
        return saved["spec"]
    spec = dict(scene["isp_spec"])
    spec["scene"] = scene["relative_scene"]
    core.validate_spec(spec)
    rows = []
    for frame in range(40, 140):
        target = reference / f"frame_{frame:06d}.raw"
        write_bytes(target, read_frame(path, scene, frame).astype("<u2", copy=False).tobytes())
        rows.append(("orginal", frame, target))
    progress("isp_fit_start", {"reference_frames": [40, 139], "input_frames": 100})
    gain, proof = cli.fit_scene(spec, rows, config["isp"]["reference_fit_target_mean"],
                                config["isp"]["reference_fit_tolerance"])
    spec["exposure_multiplier"] = gain
    body = {"request_sha256": object_sha256(request), "spec": spec,
            "reference_frame_indices": list(range(40, 140)), "fit_report": proof,
            "input_and_denoised_share_gain": True, "no_per_frame_exposure_fit": True}
    save_json(receipt, dict(body, body_sha256=object_sha256(body)))
    progress("isp_fit_complete", {"gain": gain, "reference_input_mean": proof["original_mean"]})
    return spec


def save_frame(scene: dict, frame: int, prediction: np.ndarray, path: Path,
               directory: Path, core: ModuleType | None, spec: dict | None) -> dict:
    import cv2

    records = {}
    for role, code in (("input", read_frame(path, scene, frame)), ("denoised", quantize(prediction, scene))):
        raw_relative = frame_relative(scene, frame, role, "raw")
        records[str(raw_relative)] = write_bytes(directory / raw_relative, code.astype("<u2", copy=False).tobytes())
        saved = np.fromfile(directory / raw_relative, dtype="<u2").reshape(scene["height"], scene["width"])
        if not np.array_equal(saved, code):
            raise ValueError("Saved RAW does not match the encoded sensor values")
        relatives = [raw_relative]
        if core is not None and spec is not None:
            rgb = core.render(saved, spec, spec["exposure_multiplier"])
            if rgb.shape != (scene["height"], scene["width"], 3) or rgb.dtype != np.uint8:
                raise ValueError("The delivered ISP returned an unexpected RGB format")
            success, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                            [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not success:
                raise ValueError("PNG encoding failed")
            png_relative = frame_relative(scene, frame, role, "png")
            records[str(png_relative)] = write_bytes(directory / png_relative, encoded.tobytes())
            decoded = cv2.cvtColor(cv2.imdecode(np.fromfile(directory / png_relative, np.uint8),
                                              cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if not np.array_equal(decoded, rgb):
                raise ValueError("PNG readback differs from ISP output")
            relatives.append(png_relative)
        elif core is not None or spec is not None:
            raise ValueError("The ISP module and scene specification must be supplied together")
        for relative in relatives:
            records[str(relative)].update(source_frame_index=frame, role=role)
    return records


def cached_window(model: object, video: np.ndarray, directory: Path, request: dict,
                  device: str, engine: dict, progress: Callable[[str, dict], None]) -> np.ndarray:
    from runtime.inference import infer_video

    directory.mkdir(parents=True, exist_ok=True)
    binding = {"request_sha256": object_sha256(request), "shape": list(video.shape),
               "normalized_input_sha256": hashlib.sha256(video.tobytes()).hexdigest()}
    array_path, proof_path = directory / "prediction.npy", directory / "prediction.json"
    if proof_path.exists():
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        if proof["binding"] != binding or file_sha256(array_path) != proof["sha256"]:
            raise ValueError("Prediction cache binding or content checksum disagrees")
        prediction = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if prediction.dtype != np.float32 or prediction.shape != video.shape or not np.isfinite(prediction).all():
            raise ValueError("Invalid cached prediction")
        progress("window_cache_reused", {})
        return prediction
    started = time.monotonic()
    result = infer_video(model, video, device=device, **engine,
                         progress=lambda event: progress("engine_progress", {"engine": event}))
    if (result.dtype != np.float32 or result.shape != (1, *video.shape) or
            not np.isfinite(result).all()):
        raise ValueError("Expected unclamped FP32 [1,8,4,H,W] from the phase4 engine")
    write_array(array_path, result[0])
    save_json(proof_path, {"binding": binding, "sha256": file_sha256(array_path),
                           "elapsed_seconds": time.monotonic() - started})
    return np.load(array_path, mmap_mode="r", allow_pickle=False)


def temporal_average(frame: int, starts: list[int], predictions: dict[int, np.ndarray]) -> np.ndarray:
    contributors = [start for start in starts if start <= frame < start + 8]
    denominator = sum(WEIGHTS[frame - start] for start in contributors)
    if len(contributors) != 2 or denominator != 5:
        raise ValueError("Each delivered frame must have two complete temporal contributions of total weight5")
    first = predictions[contributors[0]]
    result = np.zeros(first.shape[1:], np.float32)
    for start in contributors:
        prediction = predictions[start]
        if prediction.dtype != np.float32 or prediction.shape != first.shape:
            raise ValueError("Temporal predictions must have one common FP32 shape")
        result += prediction[frame - start] * np.float32(WEIGHTS[frame - start] / denominator)
    return result


def verify_scene(directory: Path, request: dict, expected_frames: list[int], scene: dict) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    raw_only = request["output_mode"] == "raw_only"
    status = "complete_raw_only" if raw_only else "complete"
    if (manifest["request"] != request or manifest["status"] != status or
            manifest["source_frame_indices"] != expected_frames):
        raise ValueError("Completed scene belongs to a different request")
    expected = {str(frame_relative(scene, frame, role, ext)) for frame in expected_frames
                for role in ("input", "denoised") for ext in (("raw",) if raw_only else ("raw", "png"))}
    if set(manifest["files"]) != expected:
        raise ValueError("Completed manifest does not describe exactly the requested four files per frame")
    actual_media = {str(path.relative_to(directory)) for path in directory.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".raw", ".png"}}
    if actual_media != expected:
        raise ValueError("Scene media paths do not match the completed manifest")
    for relative, record in manifest["files"].items():
        path = directory / relative
        if path.stat().st_size != record["size_bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"Completed output checksum disagrees: {path}")
    if not raw_only and file_sha256(directory / "ISP_CONFIG_USED.json") != manifest["isp_config_sha256"]:
        raise ValueError("The completed scene ISP configuration was changed")
    return manifest


def run_scene(model: object, scene: dict, config: dict, data_root: Path, output_root: Path,
              start: int, count: int, device: str, engine: dict,
              progress: Callable[[str, dict], None], *,
              isp_root: Path = ROOT / "isp", raw_only: bool = False) -> dict:
    path = source_path(data_root, scene)
    starts = temporal_starts(start, count, scene["frames"])
    frames = list(range(start, start + count))
    checked_indices = sorted(set(range(starts[0], starts[-1] + 8)) |
                             (set() if raw_only else set(range(40, 140))))
    source_digest = source_content_sha256(path, scene, checked_indices)
    code_digest = package_code_sha256()
    request = {"schema": "company_fullframe_reproduction_request_v1", "config_sha256": object_sha256(config),
               "scene_id": scene["id"], "checkpoint_sha256": CHECKPOINT_SHA256, "code_sha256": code_digest,
               "source_relative_path": scene["source_relative_path"], "source_checked_indices": checked_indices,
               "source_checked_sha256": source_digest, "source_frame_indices": frames,
               "temporal_starts": starts, "engine": engine,
               "execution_environment": execution_environment(device),
               "output_mode": "raw_only" if raw_only else "raw_and_rgb",
               "isp_source_sha256": {} if raw_only else isp_source_identity(isp_root)}
    directory = output_root / safe_relative(scene["relative_scene"])
    with scene_lock(directory):
        bind_request(directory / ".run_request.json", request)
        if (directory / "manifest.json").exists():
            result = verify_scene(directory, request, frames, scene)
            progress("completed_scene_verified", {"scene": scene["id"], "frames": count})
            return result
        cache = output_root / "_cache" / scene["id"]
        core, spec = None, None
        if not raw_only:
            core, cli = load_isp(isp_root)
            spec = prepare_isp(scene, directory, config, request, path, core, cli,
                               cache / "_isp_reference_input", progress)
        predictions = {}
        records = {}
        for position, window_start in enumerate(starts):
            if package_code_sha256() != code_digest:
                raise ValueError("Package code changed during this run")
            video = np.stack([normalize(read_frame(path, scene, frame), scene)
                              for frame in range(window_start, window_start + 8)])
            progress("window_start", {"scene": scene["id"], "start": window_start,
                                       "number": position + 1, "total": len(starts)})
            predictions[window_start] = cached_window(model, video, cache / f"window_{window_start:06d}",
                                                       request, device, engine, progress)
            next_start = starts[position + 1] if position + 1 < len(starts) else start + count
            for frame in [frame for frame in frames if frame < next_start and
                          str(frame_relative(scene, frame, "input", "raw")) not in records]:
                averaged = temporal_average(frame, starts, predictions)
                records.update(save_frame(scene, frame, averaged, path, directory, core, spec))
                progress("frame_complete", {"scene": scene["id"], "frame": frame,
                                            "completed": len(records) // (2 if raw_only else 4), "total": count})
        if source_content_sha256(path, scene, checked_indices) != source_digest or package_code_sha256() != code_digest:
            raise ValueError("Source content or code changed during this scene")
        manifest = {"schema": "company_fullframe_reproduction_result_v1",
                    "status": "complete_raw_only" if raw_only else "complete",
                    "scene": scene, "request": request, "source_frame_indices": frames,
                    "files": records, "media_file_count": len(records),
                    "output_mode": request["output_mode"],
                    "isp_config_sha256": None if raw_only else file_sha256(directory / "ISP_CONFIG_USED.json"),
                    "temporal_weights": list(WEIGHTS), "cache_retained": True}
        save_json(directory / "manifest.json", manifest)
        verify_scene(directory, request, frames, scene)
        progress("scene_complete_verified", {"scene": scene["id"], "frames": count, "media_files": len(records)})
        return manifest
