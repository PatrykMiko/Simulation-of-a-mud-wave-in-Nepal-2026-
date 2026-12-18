"""Reproduce the paired SCIDDICA-SS3 transfer limiter experiment."""
import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from ravaflow_tools.metrics import confusion
from . import ModelParameters, SciddicaSS3
from .final import ARCHIVE, SOURCE, inputs, repeat, verify
from .outputs import square_comparison_grid, square_iou_series
from .simulation import FOOTPRINT_THRESHOLD


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def flat_bed(enabled):
    """Run both synthetic tests for ten steps without erosion or export."""
    results = {}
    ring = np.array([[0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=bool)
    for name, domain, receiver in (
        ("pair", np.ones((1, 2), dtype=bool), (0, 1)),
        ("ring", ring, (1, 1)),
    ):
        h = domain * 100.
        h[receiver] = 0.
        model = SciddicaSS3(
            np.zeros_like(h), h, np.zeros_like(h),
            params=ModelParameters(pc=45, pt=2, limit_transfers=enabled),
            domain=domain, use_cpp=True, use_numba=False, use_float32=False,
        )
        model.kinetic_head[h > 0] = 300.
        start = model.total_volume()
        trace = [0.]
        for _ in range(10):
            model.step()
            np.testing.assert_allclose(model.total_volume(), start, rtol=1e-10)
            trace.append(float(model.thickness[receiver]))
        results[name + "_receiver_m"] = trace
    return results


def run(out, enabled):
    out.mkdir(parents=True, exist_ok=False)
    settings, scene, geo = inputs()
    settings["model_parameters"]["limit_transfers"] = enabled
    save_json(out / "settings.json", settings)
    result = repeat(out, settings, scene, geo, render=False)
    if result["simulated_time_s"] != settings["simulated_time_s"]:
        raise RuntimeError("Run ended before the comparison horizon")
    save_json(out / "diagnostics.json", result)
    print(f"{out.name}  IoU {result['square_iou']:.6f}  {out}")


def footprint(wet, grid):
    """Evaluate native wet cells at the centres of the common square pixels."""
    meta, _, valid, index, mapped, mask = grid
    counts = confusion(valid & wet.ravel()[index], mapped, mask)
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    km2 = (meta["cellsize"] / 1000.) ** 2
    return dict(iou=tp / (tp + fp + fn), overlap_km2=tp * km2,
                excess_km2=fp * km2, missed_km2=fn * km2)


def assess(out, settings, scene, grid, enabled):
    config = json.loads((out / "settings.json").read_text())
    d = json.loads((out / "diagnostics.json").read_text())
    expected = dict(settings["model_parameters"], limit_transfers=enabled)
    if (config != dict(settings, model_parameters=expected)
            or d["model_parameters"] != expected
            or d["release_scale"] != settings["release_scale"]
            or d["simulated_time_s"] != settings["simulated_time_s"]):
        raise ValueError(f"{out}: mismatched parameters or simulation time")

    with np.load(out / "frames.npz") as frames:
        times, ids, offsets = (frames["frame_" + k] for k in ("times", "indices", "offsets"))
        np.testing.assert_array_equal(times, np.r_[0:settings["simulated_time_s"]:120,
                                                  settings["simulated_time_s"]])
        series = square_iou_series(grid, ids, offsets)
        wet = np.zeros(scene.domain.size, dtype=bool)
        wet[ids] = True
        sampled = footprint(wet, grid)
        if not (sampled["iou"] == series[-1] == d["square_iou"]):
            raise ValueError(f"{out}: inconsistent final footprint scores")
        peak = frames["max_thickness"]
        if not np.isfinite(peak).all() or peak.min() < 0:
            raise ValueError(f"{out}: invalid thickness")
        all_steps = footprint(peak >= FOOTPRINT_THRESHOLD, grid)
        if enabled:
            with np.load(ARCHIVE / "frames.npz") as archive:
                matches = {k: np.array_equal(frames[k], archive[k]) for k in
                           ("frame_times", "frame_indices", "frame_offsets", "frame_speed",
                            "frame_depth", "max_thickness", "final_thickness", "dynamics")}
    summary = dict(limit_transfers=enabled, saved_frames=sampled, all_steps=all_steps,
                   flat_bed=flat_bed(enabled), gyirong=d["dynamics"][0])
    if enabled:
        summary["matches_archived_arrays"] = matches
    for key in ("largest_five_step_alternation", "max_depth_outside_release_m", "volume_balance"):
        summary[key] = d[key]
    return summary, times, series


def plot(directory, report, times, scores):
    """Contrast the flat-bed receiver with spatial agreement in Nepal."""
    from matplotlib.figure import Figure
    from matplotlib import rc_context

    with rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig = Figure(figsize=(6.55, 2.64), layout="constrained")
        ring, nepal = fig.subplots(1, 2)
        for name, label, colour, style, values in zip(
                ("off", "on"), ("Without limiter", "With limiter"),
                ("#AE4C13", "#00658A"), ("--", "-"), scores, strict=True):
            thickness = report[name]["flat_bed"]["ring_receiver_m"]
            options = dict(color=colour, ls=style, lw=1.6, label=label)
            ring.plot(range(len(thickness)), thickness, marker="o", ms=3, **options)
            nepal.plot(times / 3600, values, **options)
        ring.set(xlabel="Time step", ylabel="Central cell thickness (m)",
                 xticks=range(0, 11, 2), yticks=range(0, 601, 150))
        nepal.set(xlabel="Time since release (h)", ylabel="Whole-area IoU",
                  xticks=range(5), ylim=(0, 0.7))
        for ax, title in ((ring, "A   Six donors on a flat bed"),
                          (nepal, "B   Nepal reconstruction")):
            ax.set_title(title, fontsize=10, loc="left", weight="bold", pad=7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", color="#DAE1E5", lw=0.6)
            ax.set_axisbelow(True)
        ring.legend(frameon=False, loc="upper right", fontsize=8)
        fig.savefig(directory / "limiter_comparison.png", dpi=600)


def compare(directory):
    settings, scene, geo = inputs()
    verify(settings, scene, geo)
    grid = square_comparison_grid(scene, geo, SOURCE)
    with np.load(directory / "off/frames.npz") as control, np.load(directory / "on/frames.npz") as limited:
        for field in ("frame_indices", "frame_depth"):
            np.testing.assert_array_equal(control[field][:control["frame_offsets"][1]],
                                          limited[field][:limited["frame_offsets"][1]])
    report = dict(simulated_time_s=settings["simulated_time_s"],
                  step_s=settings["model_parameters"]["pt"],
                  threshold_m=FOOTPRINT_THRESHOLD, frame_interval_s=120)
    scores = []
    for name in ("off", "on"):
        report[name], times, series = assess(directory / name, settings, scene, grid, name == "on")
        scores.append(series)
    if report["off"]["volume_balance"]["initial_m3"] != report["on"]["volume_balance"]["initial_m3"]:
        raise ValueError("Runs have different initial volumes")
    save_json(directory / "comparison.json", report)
    with (directory / "iou.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_s", "iou_off", "iou_on"])
        writer.writerows(zip(times, *scores, strict=True))
    plot(directory, report, times, scores)
    print(directory / "comparison.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("on", "off", "compare"))
    parser.add_argument("directory", type=Path, help="Parent directory for both runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.action == "compare":
        compare(args.directory)
    else:
        run(args.directory / args.action, args.action == "on")


if __name__ == "__main__":
    main()
