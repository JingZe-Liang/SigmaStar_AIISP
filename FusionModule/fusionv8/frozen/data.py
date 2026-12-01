"""Scene discovery and packed RAW windows for FGRF-Net v4."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


TEST_SCENES = {"mis20s1/645x/scene1", "sc450ai/804x/scene1"}
DEFAULT_VAL_SCENE = "mis20s1/1000x/scene2"
CALIBRATION_PATH = Path(__file__).with_name("calibration.json")
_INDEX = re.compile(r"(\d+)$")


def _files(path: Path) -> list[Path]:
    result = sorted(path.glob("*.raw"), key=lambda p: int(_INDEX.search(p.stem).group(1)))
    if not result:
        raise ValueError(f"No RAW frames: {path}")
    indices = [int(_INDEX.search(p.stem).group(1)) for p in result]
    if indices != list(range(len(result))):
        raise ValueError(f"Noncontiguous frame indices: {path}")
    return result


@dataclass(frozen=True)
class RawCalibration:
    shift: int
    black: float
    white: float


@dataclass(frozen=True)
class Scene:
    name: str
    path: Path
    width: int
    height: int
    noisy_calibration: RawCalibration
    base_calibration: RawCalibration
    temporal_calibration: RawCalibration
    noisy: tuple[Path, ...]
    base: tuple[Path, ...]
    temporal: tuple[Path, ...]

    @property
    def count(self) -> int:
        return len(self.noisy)


def discover(root: Path) -> list[Scene]:
    table = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    if table.get("version") != 2 or not 0 <= table["black_level"] < table["white_level"] <= 4095:
        raise ValueError(f"Invalid calibration table: {CALIBRATION_PATH}")
    scenes = []
    found = set()
    for meta_path in sorted(root.glob("*/*/*/scene.json")):
        name = "/".join(meta_path.relative_to(root).parts[:3])
        if meta_path.parent.name.casefold() in {"black", "color"}:
            continue
        if name not in table["scenes"]:
            raise ValueError(f"No calibration for scene {name}")
        found.add(name)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        width, height = meta["source_raw"]["resolution_width_height"]
        paths = (_files(meta_path.parent / "orginal"), _files(meta_path.parent / "2DNR"), _files(meta_path.parent / "3DNR"))
        shifts = table["scenes"][name]
        if set(shifts) != {"orginal_shift", "2DNR_shift", "3DNR_shift"}:
            raise ValueError(f"Incomplete calibration for {name}")
        sensor = name.split("/")[0]
        sensor_levels = table.get("sensor_black_levels", {}).get(sensor)
        if sensor_levels is None or set(sensor_levels) != {"orginal", "2DNR", "3DNR"}:
            raise ValueError(f"Missing explicit sensor black levels: {sensor}")
        if sensor_levels["2DNR"] != 300 or sensor_levels["3DNR"] != 300:
            raise ValueError(f"This experiment requires denoised black level 300: {sensor}")
        calibrations = tuple(
            RawCalibration(int(shifts[f"{role}_shift"]),
                           float(sensor_levels[role]),
                           float(table["white_level"]))
            for role in ("orginal", "2DNR", "3DNR"))
        if any(not 0 <= cal.black < cal.white for cal in calibrations):
            raise ValueError(f"Invalid stream black level for {name}")
        if any(cal.shift not in (0, 4) for cal in calibrations):
            raise ValueError(f"Unsupported 12-bit domain shift in {name}")
        if len({len(p) for p in paths}) != 1:
            raise ValueError(f"Frame count mismatch in {name}")
        expected = width * height * 2
        if any(p.stat().st_size != expected for group in paths for p in group):
            raise ValueError(f"RAW frame size mismatch in {name}")
        for files, cal in zip(paths, calibrations):
            sample = np.memmap(files[0], dtype="<u2", mode="r")
            sample = sample[::max(1, sample.size // 4096)]
            if cal.shift == 0 and sample.max() > 4095:
                raise ValueError(f"Low-aligned stream exceeds 12-bit range: {files[0]}")
            if cal.shift == 4 and np.any(sample & 15):
                raise ValueError(f"High-aligned stream has nonzero low bits: {files[0]}")
        scenes.append(Scene(name, meta_path.parent, width, height, *calibrations, *map(tuple, paths)))
    if not scenes:
        raise ValueError(f"No usable scenes under {root}")
    if root.resolve() == CALIBRATION_PATH.parent.parent.joinpath("given_dataset", "processed").resolve() and found != set(table["scenes"]):
        raise ValueError(f"Calibration table has unknown scenes: {sorted(set(table['scenes']) - found)}")
    return scenes


def split_scenes(scenes: list[Scene], validation: str = DEFAULT_VAL_SCENE) -> tuple[list[Scene], list[Scene], list[Scene]]:
    by_name = {scene.name: scene for scene in scenes}
    missing = (TEST_SCENES | {validation}) - by_name.keys()
    if missing:
        raise ValueError(f"Missing required scenes: {sorted(missing)}")
    if validation in TEST_SCENES:
        raise ValueError("Validation scene cannot be a held-out test scene")
    train = [scene for scene in scenes if scene.name not in TEST_SCENES | {validation}]
    if not train:
        raise ValueError("No training scenes")
    return train, [by_name[validation]], [by_name[name] for name in sorted(TEST_SCENES)]


def read_packed(path: Path, width: int, height: int, calibration: RawCalibration, crop: tuple[int, int, int] | None = None) -> np.ndarray:
    if hasattr(path, 'read_crop'):
        frame = path.read_crop(crop)
    else:
        frame = np.memmap(path, dtype="<u2", mode="r", shape=(height, width))
        if crop is not None:
            top, left, size = crop
            frame = frame[2 * top:2 * (top + size), 2 * left:2 * (left + size)]
    channels = np.stack((frame[0::2, 0::2], frame[0::2, 1::2], frame[1::2, 0::2], frame[1::2, 1::2]))
    code = channels.astype(np.float32) / float(1 << calibration.shift)
    return np.ascontiguousarray(np.clip((code - calibration.black) / (calibration.white - calibration.black), 0.0, 1.0))


def unpack(packed: np.ndarray) -> np.ndarray:
    _, height, width = packed.shape
    frame = np.empty((height * 2, width * 2), dtype=packed.dtype)
    frame[0::2, 0::2], frame[0::2, 1::2] = packed[0], packed[1]
    frame[1::2, 0::2], frame[1::2, 1::2] = packed[2], packed[3]
    return frame


class WindowDataset(Dataset):
    def __init__(self, scenes: list[Scene], radius: int, crop_size: int, halo: int, samples: int, seed: int, training: bool):
        self.scenes, self.radius, self.crop_size, self.halo = scenes, radius, crop_size, halo
        self.samples, self.seed, self.training, self.epoch = samples, seed, training, 0
        for scene in scenes:
            if scene.count <= 2 * radius or min(scene.height, scene.width) // 2 < crop_size + 2 * halo:
                raise ValueError(f"Scene too small for temporal window or crop: {scene.name}")

    def __len__(self) -> int:
        return self.samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + (self.epoch if self.training else 0) * self.samples + item)
        scene = self.scenes[item % len(self.scenes)]
        center = int(rng.integers(self.radius, scene.count - self.radius))
        size = self.crop_size + 2 * self.halo
        top = int(rng.integers(0, scene.height // 2 - size + 1))
        left = int(rng.integers(0, scene.width // 2 - size + 1))
        crop = top, left, size

        def read(group: tuple[Path, ...], index: int, calibration: RawCalibration) -> np.ndarray:
            return read_packed(group[index], scene.width, scene.height, calibration, crop)

        offsets = [i for i in range(-self.radius, self.radius + 1) if i]
        result = {
            "noisy": read(scene.noisy, center, scene.noisy_calibration),
            "base": read(scene.base, center, scene.base_calibration),
            "temporal": read(scene.temporal, center, scene.temporal_calibration),
            "neighbors_noisy": np.stack([read(scene.noisy, center + o, scene.noisy_calibration) for o in offsets]),
            "neighbors_base": np.stack([read(scene.base, center + o, scene.base_calibration) for o in offsets]),
        }
        if self.training and rng.random() < 0.5:
            result = {key: np.flip(value, axis=-1).copy() for key, value in result.items()}
        if self.training and rng.random() < 0.5:
            result = {key: np.flip(value, axis=-2).copy() for key, value in result.items()}
        return {key: torch.from_numpy(value.copy()) for key, value in result.items()}
