import os
from pathlib import Path
import subprocess

import pytest

from ravaflow import final, model, runner
from ravaflow_tools import metrics as M


def test_real_parameter_order_and_erosion_limit():
    cfg = final.read_json(Path(model.__file__).with_name('settings.json'))
    cfg['output_interval_s'] = 120
    _, final_params = final.inputs()
    p = model.model_config(cfg, final_params, Path('/tmp/work'), Path('/tmp/grid'), Path('/tmp/mapset'), 600)
    params = p['params']
    assert params['friction'] == [35., 0, 0, 5., 0, 0, 0, 0, .02]
    assert params['hentrmax1'] == 'ent' and 'hentrmax' not in params
    assert params['centrainment'] == 1
    assert params['rhentrmax1'] == .65
    script = runner.build_start_script(p)
    assert ' -o ' not in script
    assert '-e ' in script


def test_runner_fails_on_import_error(tmp_path):
    # A successful final g.region must never conceal a failed raster import.
    cfg = {'inputs': {'elev': 'file with spaces.tif'}, 'params': {'prefix': 'test'}}
    script = runner.build_start_script(cfg)
    assert "input='file with spaces.tif'" in script
    stub = tmp_path / 'r.in.gdal'
    stub.write_text('#!/bin/sh\nexit 7\n')
    stub.chmod(0o755)
    result = subprocess.run(['sh', '-c', script], capture_output=True,
                            env={**os.environ, 'PATH': str(tmp_path) + ':' + os.environ['PATH']})
    assert result.returncode == 7


def test_solver_success_marker(tmp_path):
    with pytest.raises(RuntimeError):
        runner.validate_success(tmp_path, 'test')
    marker = tmp_path / 'test_nout1.txt'
    marker.write_text('10\n0\n0\n')
    with pytest.raises(RuntimeError):
        runner.validate_success(tmp_path, 'test')
    marker.write_text('10\n1\n0\n')
    runner.validate_success(tmp_path, 'test')


def test_grass_solver_header_workaround_does_not_change_generic_ascii(tmp_path):
    p = tmp_path / 'nepal_hflow_max.asc'
    p.write_text('ncols 1\nnrows 1\nxllcenter 300\nyllcenter 600\ncellsize 30\nNODATA_value -9999\n1\n')
    _, generic = M.read_ascii(p)
    _, solver = runner.read_output_ascii(p)
    assert generic['xll'] == 285 and generic['yll'] == 585
    assert solver['xll'] == 300 and solver['yll'] == 600


def test_normalized_solver_exports_keep_data_and_are_idempotent(tmp_path):
    p = tmp_path / 'nepal_hflow_max.asc'
    p.write_text('ncols 1\nnrows 1\nxllcenter 300\nyllcenter 600\ncellsize 30\nNODATA_value -9999\n1\n')
    runner.normalize_output_headers(tmp_path, 'nepal')
    expected = p.read_bytes()
    runner.normalize_output_headers(tmp_path, 'nepal')
    assert p.read_bytes() == expected
    arr, meta = M.read_ascii(p)
    assert meta['xll'] == 300 and meta['yll'] == 600 and arr[0, 0] == 1
