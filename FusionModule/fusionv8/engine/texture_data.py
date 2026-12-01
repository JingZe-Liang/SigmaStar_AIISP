"""Validated RAW datasets; synthetic clean targets never enter model inputs."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from data import RawCalibration, WindowDataset, discover, read_packed


def inside(path, root):
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError(f'Path leaves authorized root: {path} -> {resolved}')
    return resolved


class SynthScene:
    def __init__(self, name, root, cache, scene_prefix='sc465sl/256x', sensor='sc465sl'):
        self.name = sensor + '/' + name
        self.source_scene = name
        self.sensor = sensor
        path = inside(Path(root) / scene_prefix / name, root)
        meta = json.loads(inside(path / 'scene.json', root).read_text(encoding='utf-8'))
        fmt = meta['raw_format']
        if meta['sensor_name'] != sensor:
            raise ValueError('Sensor metadata mismatch: ' + self.name)
        self.input_black = float(fmt['nominal_input_black_level_dn'])
        self.operator_black = float(fmt['operator_model_ob_dn'])
        self.white = float(fmt['white_level_dn'])
        if not (0 <= self.input_black < self.white and self.operator_black == 300 and self.white == 4095):
            raise ValueError('Unsupported sensor calibration: ' + self.name)
        self.role_calibration = meta.get('role_calibration', {
            role: {'shift': 0, 'black': self.input_black if role in ('noisy','clean') else self.operator_black, 'white': self.white}
            for role in ('noisy','base','temporal','clean')})
        if set(self.role_calibration) != {'noisy','base','temporal','clean'}:
            raise ValueError('Missing explicit role calibration')
        for entry in self.role_calibration.values():
            if entry['shift'] != 0 or not 0 <= entry['black'] < entry['white'] == 4095:
                raise ValueError('Invalid synthetic role calibration')
        self.width, self.height = fmt['resolution_width_height']
        self.count = fmt['frame_count_per_role']
        if fmt['sample_field_alignment'] != 'low' or fmt['bayer_pattern'] != 'RGGB':
            raise ValueError('Synthetic RAW calibration/packing differs')
        self.paths = {role: tuple(sorted(inside(p, root) for p in (path / folder).glob('*.raw')))
                      for role, folder in [('noisy', 'orginal'), ('base', '2DNR'), ('temporal', '3DNR')]}
        if not all(len(ps) == self.count and all(p.stat().st_size == self.width*self.height*2 for p in ps)
                   for ps in self.paths.values()):
            raise ValueError(f'Synthetic stream lengths or RAW sizes differ: {name}')
        self.clean_path = inside(Path(cache) / (name + '.npy'), cache)
        clean = np.load(self.clean_path, mmap_mode='r', allow_pickle=False)
        if clean.shape != (self.count, self.height, self.width) or clean.dtype != np.dtype('<u2'):
            raise ValueError(f'Clean shape/dtype mismatch: {name}')
        self.clean = clean


class SynthDataset(Dataset):
    def __init__(self, scenes, radius, crop_size, halo, samples, seed, training):
        self.scenes, self.radius, self.crop_size, self.halo = scenes, radius, crop_size, halo
        self.samples, self.seed, self.training, self.epoch = samples, seed, training, 0

    def __len__(self):
        return self.samples

    def set_epoch(self, epoch):
        self.epoch = epoch

    def scene_for_item(self, item):
        present={getattr(s,'sensor',None) for s in self.scenes}
        order=('sc465sl','sc450ai','mis20s1','sc635hai')
        if present and present.issubset(set(order)):
            sensors=tuple(s for s in order if s in present)
            group=[s for s in self.scenes if s.sensor==sensors[item%len(sensors)]]
            return group[(item//len(sensors))%len(group)]
        return self.scenes[item%len(self.scenes)]

    def __getitem__(self, item):
        rng = np.random.default_rng(self.seed + (self.epoch if self.training else 0)*self.samples + item)
        s = self.scene_for_item(item)
        center = int(rng.choice(s.valid_centers)) if hasattr(s, 'valid_centers') else int(rng.integers(self.radius, s.count-self.radius))
        size = self.crop_size + 2*self.halo
        top, left = int(rng.integers(s.height//2-size+1)), int(rng.integers(s.width//2-size+1))
        def read(role, i):
            # Sensor-specific noisy/clean black; operator outputs retain black 300.
            cal = RawCalibration(**s.role_calibration[role])
            return read_packed(s.paths[role][i], s.width, s.height, cal, (top, left, size))
        offsets = [o for o in range(-self.radius, self.radius+1) if o]
        result = {role: read(role, center) for role in ('noisy', 'base', 'temporal')}
        result['neighbors_noisy'] = np.stack([read('noisy', center+o) for o in offsets])
        result['neighbors_base'] = np.stack([read('base', center+o) for o in offsets])
        frame = s.clean[center, 2*top:2*(top+size), 2*left:2*(left+size)]
        packed = np.stack([frame[0::2,0::2], frame[0::2,1::2], frame[1::2,0::2], frame[1::2,1::2]]).astype(np.float32)
        cal=s.role_calibration['clean']
        result['clean'] = np.clip((packed-cal['black'])/(cal['white']-cal['black']), 0, 1)
        if self.training and rng.random() < .5:
            result = {k: np.flip(v, -1).copy() for k,v in result.items()}
        if self.training and rng.random() < .5:
            result = {k: np.flip(v, -2).copy() for k,v in result.items()}
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k,v in result.items()}


def build_data(cfg, split, strategy):
    domains = ('real', 'synthetic', 'synthetic_motion')
    for domain in domains:
        parts = split[domain]
        a,b,c = map(set, (parts['train'],parts['validation'],parts['test']))
        if a & b or a & c or b & c:
            raise ValueError('Overlapping scene split: '+domain)
        assert all(len(parts[k])==len(set(parts[k])) for k in ['train','validation','test'])
    root = Path(cfg['real_root'])
    for p in root.glob('*/*/*/scene.json'):inside(p,root)
    real = {s.name:s for s in discover(root)}
    assert set(real)==set(sum((split['real'][k] for k in ['train','validation','test']),[]))
    for scene in real.values():
        for files in (scene.noisy,scene.base,scene.temporal):
            for p in files:inside(p,root)
    train,val = {},{}
    for training,dest,n,tag in ((True,train,cfg['samples_per_epoch'],'train'),
                               (False,val,cfg['validation_samples'],'validation')):
        dest['real']=WindowDataset([real[name] for name in split['real'][tag]],cfg['radius'],
            cfg['crop_size'],cfg['halo'],n,cfg['seed']+(11 if training else 33),training)
        if strategy=='sim_then_real':
            from h5_scene import static_scene
            for split_key,domain,entries_key,seed_offset in [
                ('synthetic','synthetic_static','static_scenes',22),
                ('synthetic_motion','synthetic_motion','motion_scenes',55)]:
                entries={(e['id'],e['sensor']):e for e in cfg[entries_key]}
                assert len(entries)==len(cfg[entries_key])
                universe={name for name,sensor in entries}
                assert universe==set(sum((split[split_key][k] for k in ['train','validation','test']),[]))
                sensors=tuple(s for s in ('sc465sl','sc450ai','mis20s1','sc635hai')
                              if any(sensor==s for name,sensor in entries))
                scenes=[static_scene(entries[name,sensor]) for name in split[split_key][tag]
                        for sensor in sensors if (name,sensor) in entries]
                expected={(name,sensor) for name,sensor in entries if name in set(split[split_key][tag])}
                assert scenes and {(s.source_scene,s.sensor) for s in scenes}==expected
                dest[domain]=SynthDataset(scenes,cfg['radius'],cfg['crop_size'],cfg['halo'],n,
                    cfg['seed']+seed_offset+(0 if training else 22),training)
    from temporal_data_v8 import condition_datasets
    return condition_datasets(train,val,cfg)
