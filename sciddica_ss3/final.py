"""Run or verify the selected SCIDDICA-SS3 reconstruction on 900 m² hexagons."""
import argparse
from collections import deque
import csv
import hashlib
import json
import logging
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from ravaflow import objective
from ravaflow_tools.to_ss3 import convert
from .constants import GRAVITY
from .dtypes import resolve_cpp_flag
from .outputs import MovieFrames, render_results, square_comparison_grid, square_frame_iou
from .simulation import load_nepal_scene, run_model
from .state import MediumParameters, ModelParameters

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
ARCHIVE = PACKAGE / "results/calibrated_30m_eq"
SOURCE = ROOT / "data/nepal/derived/v2/copernicus"
FINE_SIDE = (900 / (1.5 * 3**.5))**.5


class DepthCheck:
    """Track rapid reversals that can disappear between 120 s frames."""
    def __init__(self, scene):
        self.cells = np.flatnonzero(scene.domain)
        self.recent = deque(maxlen=5)
        self.worst = {"gap_m": 0.0}

    def observe(self, model):
        ids = getattr(model, "active_indices", None)
        if ids is not None:
            # Packed cells are appended in order. New entries were dry
            # in all prior states. Recover the initial frame on first use.
            if len(self.recent) == 1:
                initial = np.zeros(model.thickness.size, dtype=model.thickness.dtype)
                initial[self.cells] = self.recent[0]
                self.recent[0] = initial[ids]
            self.cells = ids
            for i, old in enumerate(self.recent):
                if old.size < ids.size:
                    padded = np.zeros(ids.size, dtype=old.dtype)
                    padded[:old.size] = old
                    self.recent[i] = padded
        if not self.cells.size:
            return
        self.recent.append(model.thickness.ravel()[self.cells])
        if len(self.recent) < 5:
            return
        # A positive gap means all odd samples are above all even ones
        # or vice versa. A single isolated peak does not qualify.
        a, b, c, d, e = self.recent
        gap = np.maximum(np.minimum(np.minimum(a, c), e) - np.maximum(b, d),
                         np.minimum(b, d) - np.maximum(np.maximum(a, c), e))
        i = gap.argmax()
        if gap[i] > self.worst["gap_m"]:
            row, col = np.unravel_index(self.cells[i], model.thickness.shape)
            self.worst = dict(gap_m=float(gap[i]), end_s=model.time,
                              row=int(row), col=int(col),
                              depths_m=[float(h[i]) for h in self.recent])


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
    params = settings["model_parameters"]
    if params["pc"] != FINE_SIDE or not params["limit_transfers"]:
        raise ValueError("The reconstruction requires 900 m² hexagons and limited transfers")

    # Generate the solver grid from the four shared rasters. All arrays are
    # loaded into memory before removing the temporary conversion.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        convert(SOURCE, directory, pc=FINE_SIDE, cellsize=30, epsg=32645, volume=140e6,
                boundary="open", fill_value=0., outlet_west_of=300000.)
        scene = load_nepal_scene(directory)
        geo = json.loads((directory / "ss3_meta.json").read_text())["meta"]
    if scene.pc != params["pc"] or scene.source_cellsize != 30 or not scene.outlet.any():
        raise ValueError("Expected 900 m² hexagons from 30 m rasters and an open outlet")
    return settings, scene, geo


def repeat(out, settings, scene, geo, *, render=True):
    resolve_cpp_flag(True)
    coefficients = settings["model_parameters"].copy()
    for medium in ("air", "water"):
        coefficients[medium] = MediumParameters(**coefficients[medium])
    params = ModelParameters(**coefficients)
    if params.pc != scene.pc:
        raise ValueError("Solver and scene use different hexagon sizes")
    end_s = settings["simulated_time_s"]
    steps = int(end_s / params.pt)
    if steps * params.pt != end_s:
        raise ValueError("End time must be an integer number of steps")
    protocol = settings["objective"]
    monitor = FirstWave(sector_cells(scene, geo, protocol), protocol, end_s)
    frames = MovieFrames(scene, end_s)
    depths = DepthCheck(scene)

    def observe(model):
        monitor(model)
        frames.observe(model)
        depths.observe(model)

    start = perf_counter()
    model = run_model(scene, params, steps=steps, max_steps=steps, stable_tolerance=None,
                      release_scale=settings["release_scale"], use_float32=True, use_cpp=True,
                      use_numba=False, compact=True, cpp_threads=1,
                      check_every=500, log_every=500, observe=observe)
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
                       largest_five_step_alternation=depths.worst,
                       max_depth_m=float(model.max_thickness.max()),
                       max_depth_outside_release_m=float(model.max_thickness[scene.thickness == 0].max()),
                       volume_balance=model.run_diagnostics["volume_balance"],
                       simulated_time_s=model.time, wall_seconds=wall_seconds, history=checks,
                       iou=iou, square_iou=iou, native_iou=checks[-1]["iou"], dynamics=dynamics)
    if render:
        render_results(out, diagnostics, scene, geo, SOURCE, protocol)
    return diagnostics


def verify(settings, scene, geo, archive=ARCHIVE):
    for line in (archive / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        with (archive / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Archived output checksum mismatch: {name}")
    report = json.loads((archive / "metrics.json").read_text())
    with np.load(archive / "frames.npz") as saved:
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings, scene, geo = inputs()
    if args.action == "verify":
        verify(settings, scene, geo)
        return
    reruns = ROOT / "reruns"
    reruns.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="sciddica_30m_eq_", dir=reruns))
    print(f"SCIDDICA-SS3 repeat: {out}", flush=True)
    result = repeat(out, settings, scene, geo)
    print(f"Common-grid IoU: {result['square_iou']:.6f}")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
