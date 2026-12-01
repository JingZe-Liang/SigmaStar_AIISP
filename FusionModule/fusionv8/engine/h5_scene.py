"""Lossless cropped HDF5 reads; uint16 pixels retain original calibration."""
from pathlib import Path
from collections import OrderedDict
import sys,json,os
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import h5py
HANDLES=OrderedDict()
def opened(path):
    path=str(Path(path).resolve(strict=True))
    if path not in HANDLES:HANDLES[path]=h5py.File(path,'r',rdcc_nbytes=2*1024**2)
    HANDLES.move_to_end(path)
    while len(HANDLES)>8:HANDLES.popitem(last=False)[1].close()
    return HANDLES[path]
class H5Frame:
    def __init__(self,path,field,index):self.path,self.field,self.index=path,field,index
    def read_crop(self,crop):
        d=opened(self.path)[self.field]
        if crop is None:return d[self.index]
        top,left,size=crop
        return d[self.index,2*top:2*(top+size),2*left:2*(left+size)]
class H5Clean:
    def __init__(self,path):self.path=path
    def __getitem__(self,key):return opened(self.path)['clean'][key]
class H5Scene:
    def __init__(self,entry):
        self.name=entry['sensor']+'/'+entry['id'];self.sensor=entry['sensor'];self.source_scene=entry['id']
        self.path=Path(entry['h5']).resolve(strict=True)
        allowed=[Path(p).resolve(strict=True) for p in os.environ.get('FUSIONV8_H5_ROOTS','/home/zihancao/Data/motion_modeled/staticmerge_20261103/packages').split(os.pathsep)]
        assert any(self.path.is_relative_to(p) for p in allowed)
        h=opened(self.path);meta=json.loads(h.attrs['metadata'])
        self.count,self.height,self.width=meta['shape']
        assert self.sensor==meta['sensor'] and meta['calibration']==entry['calibration']
        raw_calibration=meta['calibration']
        self.role_calibration={'clean':raw_calibration['clean'],'noisy':raw_calibration['noisy'],'base':raw_calibration['2dnr'],'temporal':raw_calibration['3dnr']}
        self.clean=H5Clean(self.path)
        self.paths={role:tuple(H5Frame(self.path,field,i) for i in range(self.count)) for role,field in [('noisy','noisy'),('base','2dnr'),('temporal','3dnr')]}
        self.valid_centers=entry.get('valid_centers',list(range(3,self.count-3)))
def static_scene(entry):
    if entry['format']=='hdf5':return H5Scene(entry)
    from texture_data import SynthScene
    # Existing RAW inputs, optionally paired with newly exported clean labels.
    if entry.get('clean_h5'):
        # The RAW loader expects a .npy; construct the same validated inputs directly.
        scene=object.__new__(SynthScene)
        p=Path(entry['root'])/entry['scene_prefix']/entry['name'];m=json.loads((p/'scene.json').read_text());f=m['raw_format']
        scene.sensor=entry['sensor'];scene.source_scene=entry['id'];scene.name=scene.sensor+'/'+entry['id']
        scene.width,scene.height=f['resolution_width_height'];scene.count=f['frame_count_per_role']
        scene.role_calibration=m.get('role_calibration',{r:dict(shift=0,black=f['nominal_input_black_level_dn'] if r in ['noisy','clean'] else f['operator_model_ob_dn'],white=4095) for r in ['noisy','base','temporal','clean']})
        scene.paths={r:tuple(sorted((p/folder).glob('*.raw'))) for r,folder in [('noisy','orginal'),('base','2DNR'),('temporal','3DNR')]}
        assert all(len(ps)==scene.count and all(x.resolve().is_relative_to(Path(entry['root']).resolve()) and x.stat().st_size==scene.width*scene.height*2 for x in ps) for ps in scene.paths.values())
        scene.clean=H5Clean(entry['clean_h5'])
    else:
        scene=SynthScene(entry['name'],entry['root'],entry['clean_cache'],entry['scene_prefix'],entry['sensor'])
        scene.name=scene.sensor+'/'+entry['id'];scene.source_scene=entry['id']
    scene.valid_centers=entry.get('valid_centers',list(range(3,scene.count-3)))
    return scene
