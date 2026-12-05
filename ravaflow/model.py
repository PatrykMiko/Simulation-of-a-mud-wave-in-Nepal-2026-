"""Native-grid preparation and solver parameters used for the published run."""
import os
import subprocess
from pathlib import Path

from scipy import ndimage

from ravaflow_tools import metrics as M
from . import runner


def prepare_terrain(data, output):
    """Extend boundary elevations exactly as in the original native-grid run."""
    z, meta = M.read_raster(data / 'elevation.tif')
    ref, rm = M.read_raster(data / 'reference_extent.tif')
    if not M.same_grid(rm, meta) or meta['cellsize'] != 30:
        raise ValueError('Expected aligned 30 m terrain and reference rasters.')
    outside = ref < 0
    nearest = ndimage.distance_transform_edt(outside, return_distances=False, return_indices=True)
    z[outside] = z[tuple(nearest[:, outside])]
    M.write_raster(output, z, meta, epsg=32645)


def ensure_mapset(workdir):
    location = Path(workdir) / 'grass'
    tempdir = Path(workdir) / '.create_tmp'
    tempdir.mkdir(exist_ok=True)
    subprocess.run(['grass', '-c', 'EPSG:32645', '-e', str(location)],
                   env={**runner.grass_environment(), 'TMPDIR': str(tempdir)}, check=True, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return location / 'PERMANENT'


def model_config(cfg, params, directory, grid, mapset, duration):
    p = params
    return {'workdir': str(directory), 'grass_mapset': str(mapset), 'flags': '-e',
            'region_from': 'elev', 'timeout_seconds': cfg['timeout_seconds'],
            'inputs': {'elev': str(directory / 'terrain.tif'), 'rel': str(grid / 'release_height.tif'),
                       'ent': str(grid / 'entrainment_height.tif')},
            'params': {'prefix': 'nepal', 'phases': 3, 'elevation': 'elev',
                       'hrelease': 'rel', 'rhrelease1': p['solid_fraction'],
                       'hentrmax1': 'ent', 'rhentrmax1': cfg['entrained_solid_fraction'],
                       'centrainment': 1, 'entrainment': [p['entrainment_log10'], 0],
                       'density': [2700, 1800, 1000],
                       'friction': [p['phi'], 0, 0, p['delta'], 0, 0, 0, 0, p['manning']],
                       'deformation': [1, 1, 1], 'cmelt': 0, 'ctopo': 0, 'csurface': 0,
                       'cfl': [0.4, 0.001], 'thresholds': [0.1, 10000, 10000, 0.1, '0.000001'],
                       **({'ctrlpoints': [v for p in cfg['control_points'] for v in (p['x'], p['y'])]}
                          if cfg.get('control_points') else {}),
                       'time': [min(cfg['output_interval_s'], duration), duration]}}
