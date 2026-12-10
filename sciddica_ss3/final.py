"""Repeat or verify the fixed SCIDDICA-SS3 reconstruction."""
import argparse
import csv
import hashlib
import json
import logging
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from ravaflow import objective
from .constants import GRAVITY
from .dtypes import resolve_cpp_flag
from .outputs import MovieFrames, render_results, square_comparison_grid, square_frame_iou
from .simulation import load_nepal_scene, run_model
from .state import MediumParameters, ModelParameters

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
ARCHIVE = PACKAGE / "results/final_45m_15478s"
SOURCE = ROOT / "data/nepal/derived/v2/copernicus"


def sector_cells(scene, geo, spec):
    point, = spec["points"]
    row, col = np.ogrid[:scene.domain.shape[0], :scene.domain.shape[1]]
    dx = geo["origin_e"] + np.sqrt(3) * scene.pc * (col + row / 2) - point["x"]
    dy = geo["origin_n"] - 1.5 * scene.pc * row - point["y"]
    mask = (dx**2 + dy**2 <= point["radius_m"]**2) & scene.evaluation_mask & (scene.thickness == 0)
    cells = np.nonzero(mask)
    if len(cells[0]) < spec["min_wet_cells"]:
        raise ValueError("Gyirong sector contains too few valid cells")
    return cells


class FirstWave:
    """Sample at the first solver state on or after each scheduled observation."""
    def __init__(self, cells, spec, end_s):
        self.end_s = end_s
        self.cells = cells
        self.spec = spec
        self.next_time = 0.
        self.rows = []

    def __call__(self, model):
        if model.time < self.next_time and model.time != self.end_s:
            return
        self.next_time += self.spec["sample_interval_s"]
        h = model.thickness[self.cells].astype(float)
        wet = h >= self.spec["wet_depth_m"]
        depth = h[wet]
        head = model.kinetic_head[self.cells][wet].astype(float)
        speed = np.sqrt(2 * GRAVITY * np.maximum(0., head))
        self.rows.append((model.time, 0, int(wet.sum()), depth.sum(), depth @ speed))


def inputs():
    settings = json.loads((PACKAGE / "settings.json").read_text())
    for name, expected in settings["input_sha256"].items():
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input checksum mismatch: {name}")
    scene = load_nepal_scene(data_dir=PACKAGE / "inputs")
    geo = json.loads((PACKAGE / "inputs/ss3_meta.json").read_text())["meta"]
    if scene.pc != settings["model_parameters"]["pc"]:
        raise ValueError("Grid side length differs from published configuration")
    return settings, scene, geo


def repeat(out, settings, scene, geo):
    resolve_cpp_flag(True)
    coefficients = settings["model_parameters"].copy()
    for medium in ("air", "water"):
        coefficients[medium] = MediumParameters(**coefficients[medium])
    params = ModelParameters(**coefficients)
    end_s = settings["simulated_time_s"]
    steps = int(end_s / params.pt)
    if steps * params.pt != end_s:
        raise ValueError("End time must be an integer number of steps")
    protocol = settings["objective"]
    monitor = FirstWave(sector_cells(scene, geo, protocol), protocol, end_s)
    frames = MovieFrames(scene, end_s)

    def observe(model):
        monitor(model)
        frames.observe(model)

    start = perf_counter()
    model = run_model(scene, params, steps=steps, max_steps=steps, stable_tolerance=None,
                      release_scale=settings["release_scale"], use_float32=True, use_cpp=True,
                      use_numba=False, cpp_threads=2, check_every=500, log_every=500, observe=observe)
    wall_seconds = perf_counter() - start
    comparison = square_comparison_grid(scene, geo, SOURCE)
    iou = square_frame_iou(scene, comparison, frames.indices)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        trace = Path(tmp) / "samples.csv"
        with trace.open("w", newline="") as stream:
            csv.writer(stream).writerows(monitor.rows)
        dynamics = objective.evaluate(trace, iou, protocol)["dynamics"]
    np.savez_compressed(out / "frames.npz", max_thickness=model.max_thickness,
                        final_thickness=model.thickness, dynamics=np.asarray(monitor.rows),
                        **frames.arrays())
    checks = model.run_diagnostics["checks"]
    diagnostics = dict(model_parameters=settings["model_parameters"], release_scale=settings["release_scale"],
                       simulated_time_s=model.time, wall_seconds=wall_seconds, history=checks,
                       iou=iou, square_iou=iou, native_iou=checks[-1]["iou"], dynamics=dynamics)
    render_results(out, diagnostics, scene, geo, SOURCE, protocol)


def verify(settings, scene, geo):
    for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        with (ARCHIVE / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Archived output checksum mismatch: {name}")
    report = json.loads((ARCHIVE / "metrics.json").read_text())
    with np.load(ARCHIVE / "frames.npz") as saved:
        if saved["frame_times"][-1] != settings["simulated_time_s"]:
            raise ValueError("Last archived frame time differs from the configuration")
        iou = square_frame_iou(scene, square_comparison_grid(scene, geo, SOURCE),
                               [saved["frame_indices"]])
    if (iou != report["comparison_square_30m_outside_source"]["jaccard"]
            or report["model_parameters"] != settings["model_parameters"]
            or report["release_scale"] != settings["release_scale"]):
        raise ValueError("Published parameters or footprint score differ from archive")
    print(f"Verified published SCIDDICA-SS3 run: common-grid IoU {iou:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"), nargs="?", default="run")
    args = parser.parse_args()
    settings, scene, geo = inputs()
    if args.action == "verify":
        verify(settings, scene, geo)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reruns = ROOT / "reruns"
    reruns.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="sciddica_45m_", dir=reruns))
    print(f"SCIDDICA-SS3 repeat: {out}", flush=True)
    repeat(out, settings, scene, geo)
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
