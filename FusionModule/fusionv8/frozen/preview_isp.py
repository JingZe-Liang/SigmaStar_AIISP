"""Render held-out RAW scenes with FGRFv7 and a fixed, reproducible preview ISP."""
from __future__ import annotations
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time
import cv2
import numpy as np
import torch
import imageio_ffmpeg

from calibration_profile import calibration_profile
from data import RawCalibration, discover, read_packed
from model import FGRFv8

ROOT = Path(__file__).resolve().parent
REAL_ROOT = Path('/home/zihancao/Data/baidu-downloads/6042372088_/processed_just_one')
SYNTH_ROOT = Path('/home/zihancao/Data/baidu-downloads/6042372088_/modeled_dataset/sc465sl/256x')
INDEX = re.compile(r'(\d+)$')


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
    def count(self):
        return len(self.noisy)


def numeric_files(path: Path):
    files = sorted(path.glob('*.raw'), key=lambda p: int(INDEX.search(p.stem).group(1)))
    if not files or [int(INDEX.search(p.stem).group(1)) for p in files] != list(range(len(files))):
        raise ValueError(f'Non-contiguous RAW sequence: {path}')
    return tuple(files)


def synthetic_scene(name: str) -> Scene:
    path = SYNTH_ROOT / name
    meta = json.loads((path / 'scene.json').read_text(encoding='utf-8'))
    width, height = meta['raw_format']['resolution_width_height']
    return Scene('synthetic/' + name, path, width, height,
                 RawCalibration(0, 252., 4095.), RawCalibration(0, 300., 4095.),
                 RawCalibration(0, 300., 4095.),
                 numeric_files(path / 'orginal'), numeric_files(path / '2DNR'), numeric_files(path / '3DNR'))


class Loader:
    def __init__(self, scene, radius):
        self.scene, self.radius = scene, radius
        self.cache = OrderedDict()

    def read(self, role, index):
        key = role, index
        if key not in self.cache:
            paths, cal = {
                'noisy': (self.scene.noisy, self.scene.noisy_calibration),
                'base': (self.scene.base, self.scene.base_calibration),
                'temporal': (self.scene.temporal, self.scene.temporal_calibration),
            }[role]
            self.cache[key] = read_packed(paths[index], self.scene.width, self.scene.height, cal)
        self.cache.move_to_end(key)
        while len(self.cache) > 2 * (2 * self.radius + 1) + 3:
            self.cache.popitem(last=False)
        return self.cache[key]

    def frame(self, center):
        offsets = [i for i in range(-self.radius, self.radius + 1) if i]
        indices = [min(max(center + i, 0), self.scene.count - 1) for i in offsets]
        current = {role: self.read(role, center) for role in ('noisy', 'base', 'temporal')}
        current['neighbors_noisy'] = np.stack([self.read('noisy', i) for i in indices])
        current['neighbors_base'] = np.stack([self.read('base', i) for i in indices])
        available = np.asarray([0 <= center + i < self.scene.count for i in offsets], dtype=np.float32)
        return current, available


def wb_gains(scene):
    try:
        source = json.loads((scene.path / 'scene.json').read_text(encoding='utf-8')).get('source_raw', {})
        wb = source.get('white_balance_from_filename') or source.get('white_balance_from_filename_or_readme') or {}
        values = np.asarray([float(wb.get(k, 1.0)) for k in ('R', 'G', 'B')], dtype=np.float32)
        if np.all(values > 0):
            return values / values[1]
    except Exception:
        pass
    return np.ones(3, dtype=np.float32)


def demosaic(mosaic):
    # RGGB bilinear demosaic. The v7 model is trained on normalized packed RAW;
    # this fixed display transform is only for viewing and never feeds training.
    h, w = mosaic.shape
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
    channels = []
    masks = []
    for locations in (((0, 0),), ((0, 1), (1, 0)), ((1, 1),)):
        known = np.zeros_like(mosaic, dtype=np.float32)
        mask = np.zeros_like(mosaic, dtype=np.float32)
        for row, col in locations:
            known[row::2, col::2] = mosaic[row::2, col::2]
            mask[row::2, col::2] = 1
        padded = np.pad(known, 1, mode='reflect')
        pmask = np.pad(mask, 1, mode='reflect')
        numerator = sum(kernel[dy, dx] * padded[dy:dy+h, dx:dx+w] for dy in range(3) for dx in range(3))
        denominator = sum(kernel[dy, dx] * pmask[dy:dy+h, dx:dx+w] for dy in range(3) for dx in range(3))
        channels.append(numerator / np.maximum(denominator, 1e-6))
    return np.stack(channels, axis=-1)


def isp(mosaic, gains, scale):
    rgb = demosaic(mosaic) * gains.reshape(1, 1, 3)
    rgb = np.clip(rgb * scale, 0, None)
    rgb = rgb / (1 + rgb)
    return np.uint8(np.clip(rgb ** (1 / 2.2) * 255 + .5, 0, 255))


class Encoder:
    def __init__(self, path, width, height, fps):
        self.path = path
        self.log_path = path.with_suffix('.encode.log')
        self.log = self.log_path.open('wb')
        self.proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', f'{width}x{height}', '-r', str(fps), '-i', '-',
            '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE, stderr=self.log)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.proc.stdin.close()
        code = self.proc.wait()
        self.log.close()
        if code:
            raise RuntimeError(f'ffmpeg failed; inspect {self.log}')
        if self.log_path.stat().st_size == 0:
            self.log_path.unlink()


def fixed_scale(scene, count, stride=16):
    values = []
    for i in range(count):
        for role, cal in (('base', scene.base_calibration), ('temporal', scene.temporal_calibration)):
            packed = read_packed(getattr(scene, role)[i], scene.width, scene.height, cal)
            rgb = demosaic(packed_to_mosaic(packed)) * wb_gains(scene).reshape(1, 1, 3)
            values.append(rgb[::stride, ::stride].reshape(-1))
    return .9 / max(float(np.percentile(np.concatenate(values), 99.5)), 1e-6)


def packed_to_mosaic(packed):
    _, h, w = packed.shape
    mosaic = np.empty((h * 2, w * 2), dtype=np.float32)
    mosaic[0::2, 0::2], mosaic[0::2, 1::2] = packed[0], packed[1]
    mosaic[1::2, 0::2], mosaic[1::2, 1::2] = packed[2], packed[3]
    return mosaic


