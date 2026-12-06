"""Run the manuscript configuration or verify its deposited results."""
import argparse
import csv
import hashlib
import json
import math
import shlex
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ravaflow_tools import metrics as M
from . import build, model, objective, render, runner

ARCHIVE = Path(__file__).resolve().parent / 'results/final_30m_15480s'
DATA = build.ROOT / 'data/nepal/derived/v2/copernicus'
WORK = build.ROOT / 'reruns'
HORIZON_S = 15480
FRAME = np.dtype([('index', '<i4'), ('depth', '<f4'), ('solid', '<f4'), ('water', '<f4')])


def read_json(path):
    return json.loads(path.read_text())


def inputs():
    protocol = read_json(ARCHIVE / 'protocol/protocol.json')
    params = read_json(ARCHIVE / 'protocol/params.json')
    if params != protocol['final_run']['params'] or params['mode'] != 'instant':
        raise ValueError('Final parameter files disagree.')
    for name, digest in protocol['grid']['sources'].items():
        if hashlib.sha256((DATA.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input checksum mismatch: {name}')
    return protocol, params


def frame_summary(folder, data, spec, split):
    """Use maxima across saved frames and the same valid, non-source evaluation cells."""
    ref, meta = M.read_raster(data / 'reference_extent.tif')
    rel, _ = M.read_raster(data / 'release_height.tif')
    observed, valid = M.reference_masks(ref, meta)
    valid &= rel == 0
    depth = np.zeros(ref.size, dtype=np.float32)
    speed = np.zeros_like(depth)
    with (folder / 'frames/timeline.csv').open() as stream:
        timeline = list(csv.reader(stream))
    if not timeline:
        raise ValueError('Empty frame timeline.')
    for number, _, *_ in timeline:
        path = folder / 'frames' / f'{int(number):05d}.bin'
        if path.stat().st_size % FRAME.itemsize:
            raise ValueError(f'Incomplete frame: {path}')
        frame = np.fromfile(path, dtype=FRAME)
        idx = frame['index']
        if np.any(idx < 0) or np.any(idx >= ref.size):
            raise ValueError(f'Invalid raster index: {path}')
        np.maximum.at(depth, idx, frame['depth'])
        np.maximum.at(speed, idx, np.maximum(frame['solid'], frame['water']))
    depth, speed = depth.reshape(ref.shape), speed.reshape(ref.shape)
    wet = depth >= 0.1
    x = meta['xll'] + (np.arange(meta['ncols']) + 0.5) * meta['cellsize']
    sectors = {'all': valid, 'train': valid & (x >= split), 'holdout': valid & (x < split)}
    metrics = {name: M.score(wet, observed, mask, meta['cellsize']) for name, mask in sectors.items()}
    last = timeline[-1]
    iou = metrics['all']['jaccard']
    summary = dict(time_s=float(last[1]), last_frame=int(last[0]), reached=float(last[4]) >= 0,
                   end_reason=last[5], metrics=metrics, iou_all=iou, holdout_west_of_x=split,
                   **objective.evaluate(folder / 'dynamics.csv', iou, spec))
    return summary, depth, speed, meta


def verify(protocol, params):
    report = read_json(ARCHIVE / 'report.json')
    summary, depth, speed, meta = frame_summary(ARCHIVE, DATA, protocol['objective'],
                                                report['holdout_west_of_x'])
    for name, array in [('hflow_max', depth), ('vmax_frames', speed)]:
        stored, other = M.read_raster(ARCHIVE / f'{name}.tif')
        if not M.same_grid(meta, other) or not np.array_equal(array, stored):
            raise ValueError(f'Archived frames disagree with {name}.tif')
    for key in ('time_s', 'last_frame', 'reached', 'iou_all', 'dynamics'):
        if summary[key] != report[key]:
            raise ValueError(f'Archive verification failed: {key}')
    for sector, values in summary['metrics'].items():
        for key in ('tp', 'fp', 'fn', 'tn'):
            if values[key] != report['metrics'][sector][key]:
                raise ValueError(f'Archive verification failed: {sector} {key}')
    if params != report['params']:
        raise ValueError('Archived report parameters disagree with the protocol.')
    print(f"Verified {summary['last_frame']} frames, both rasters and Gyirong dynamics. "
          f"Whole-area IoU = {summary['iou_all']:.6f}")


def simulate(folder, data, params, spec, cfg, horizon, outlet, split, prefix):
    frames = folder / 'frames'
    frames.mkdir()
    model.prepare_terrain(data, folder / 'terrain.tif')
    mapset = model.ensure_mapset(folder)
    rc = model.model_config(cfg, params, folder, data, mapset, horizon)
    ref, _ = M.read_raster(data / 'reference_extent.tif')
    source, _ = M.read_raster(data / 'release_height.tif')
    mask = folder / 'valid.u8'
    ((ref >= 0) & (source == 0)).astype('uint8').tofile(mask)
    del ref, source
    samples = objective.prepare(spec, data, folder)
    variables = dict(NEPAL_VALID=mask, NEPAL_FRAME_DIR=frames, NEPAL_OUTLET_X=outlet[0],
                     NEPAL_OUTLET_Y=outlet[1], NEPAL_DYNAMICS_SPEC=samples,
                     NEPAL_DYNAMICS_CSV=folder / 'dynamics.csv')
    rc['pre_commands'] = ['export PATH=' + shlex.quote(str(prefix)) + ':"$PATH"']
    rc['pre_commands'].extend(f'export {k}={shlex.quote(str(v))}' for k, v in variables.items())
    (folder / 'run.json').write_text(json.dumps(rc, indent=2) + '\n')
    result = runner.run(rc)
    summary, depth, speed, meta = frame_summary(folder, data, spec, split)
    if summary['end_reason'] not in {'safety_cap', 'outlet_stable', 'flow_stopped', 'stalled'}:
        raise ValueError(f"Unconfirmed solver termination: {summary['end_reason']}")
    for name, array in [('hflow_max', depth), ('vmax_frames', speed)]:
        M.write_raster(folder / f'{name}.tif', array, meta, epsg=32645)
    render.render(folder, data)
    summary.update(params=params, depth_source='maximum across saved frames')
    # Undefined sector metrics are represented as JSON null.
    for values in summary['metrics'].values():
        for key, value in values.items():
            if isinstance(value, float) and not math.isfinite(value):
                values[key] = None
    (folder / 'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    shutil.rmtree(mapset.parent)
    shutil.rmtree(result['results_dir'])
    mask.unlink()
    print(f"Finished at {summary['time_s']:.1f} s. Whole-area IoU = {summary['iou_all']:.6f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'run'))
    args = parser.parse_args()
    protocol, params = inputs()
    if args.action == 'verify':
        verify(protocol, params)
        return
    WORK.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='ravaflow_30m_', dir=WORK))
    print(f'New run: {folder}', flush=True)
    prefix = folder / 'solver'
    build.build(prefix)
    cfg = read_json(Path(__file__).with_name('settings.json'))
    cfg['output_interval_s'] = protocol['interval_s']
    simulate(folder, DATA, params, protocol['objective'], cfg, HORIZON_S,
             protocol['outlet_epsg32645'], read_json(ARCHIVE / 'report.json')['holdout_west_of_x'], prefix)


if __name__ == '__main__':
    main()
