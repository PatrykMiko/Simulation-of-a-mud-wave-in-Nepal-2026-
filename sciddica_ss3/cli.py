"""Run the SCIDDICA-SS3 simulation on a synthetic or converted scenario."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from . import make_albano_like, run_headless, animate, plot_summary
from .automaton import SciddicaSS3
from .geometry import cell_centres
from .state import ModelParameters
from .visualize import inspect_height_map, save_height_map


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "source",
        nargs="?",
        help="path to converted SS3 data (.npz or directory with ss3_arrays.npz)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without opening a window",
    )
    parser.add_argument(
        "--save",
        metavar="FILE.gif",
        help="save animation as a GIF",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=80,
        help="grid width and height (default: 80)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="number of steps for --headless, --summary, --height-map-out and --mask-out (default: 300)",
    )
    parser.add_argument(
        "--report-every",
        type=int,
        default=50,
        help="headless report interval",
    )
    parser.add_argument(
        "--mask-out",
        metavar="FILE",
        help="save final debris mask (thickness>0.1) to .npy or .tif",
    )
    parser.add_argument(
        "--summary",
        metavar="FILE.png",
        help="run --steps steps and save the two-panel summary figure",
    )
    parser.add_argument(
        "--height-map-out",
        metavar="FILE.npz",
        help="save maximum and final mud thickness plus terrain data for later inspection",
    )
    parser.add_argument(
        "--inspect-height-map",
        metavar="FILE.npz",
        help="open a saved height map and click cells to read exact values",
    )
    parser.add_argument(
        "--alpha-scale",
        type=float,
        default=0.07245151314959081,
        help="momentum elevation correction scale (0 disables it)",
    )
    parser.add_argument(
        "--release-scale",
        type=float,
        metavar="F",
        help="multiply the initial debris thickness by F",
    )
    parser.add_argument(
        "--release-volume",
        type=float,
        metavar="M3",
        help="rescale the initial debris to this volume in m³ (hexagon cell area)",
    )
    parser.add_argument(
        "--observed-impact",
        metavar="FILE",
        help="actual impact area mask (.npy/.tif/.npz) to compare against the simulated impact",
    )
    parser.add_argument(
        "--impact-threshold",
        type=float,
        default=0.05,
        help="debris thickness above which a cell counts as impacted (default: 0.05)",
    )
    parser.add_argument("--use-float32", action="store_true", help="use float32 compute dtype")
    parser.add_argument("--use-numba", action="store_true", default=None, help="require Numba shift kernels")
    parser.add_argument("--cpp-threads", "--n-cores", dest="cpp_threads", type=int, default=None, help="Native threads per trial (calibration default: 1)")
    parser.add_argument("--use-cpp", action="store_true", default=None, help="require the C++ backend")
    parser.add_argument("--trials", type=int, default=200, help="number of additional optuna trials")
    parser.add_argument("--n-jobs", type=int, default=1, help="number of parallel Optuna workers")
    parser.add_argument("--data-dir", help="override converted scene directory")
    parser.add_argument("--optimize", action="store_true", help="run optuna optimization instead of simulation")
    parser.add_argument("--study-name", default="sciddica_ss3_nepal_peak_v3", help="Optuna study name")
    parser.add_argument("--storage", default="journal://sciddica_ss3_nepal_peak_v3.journal", help="Optuna storage URL")
    parser.add_argument("--output-dir", default="best_results_peak_v3", help="Calibration comparison maps")
    parser.add_argument("--optimize-steps", type=int, default=None, help="steps per trial (default: run to stability)")
    parser.add_argument("--optimize-max-steps", type=int, default=50000, help="hard step cap per trial (default: 50000)")
    parser.add_argument("--check-every", type=int, default=300, help="interval (steps) for early-stopping check and logging (default: 300)")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--startup-trials", type=int, default=40)
    parser.add_argument("--stable-tolerance", type=float, default=1e-4)
    parser.add_argument("--stable-window", type=int, default=5)
    parser.add_argument("--no-early-stop", action="store_true")
    return parser.parse_args(argv)


def save_mask(mask: np.ndarray, path: str) -> None:
    """Save a boolean mask as .npy (default) or .tif/.tiff (via Pillow)."""
    target = Path(path)

    if target.suffix.lower() in {".tif", ".tiff"}:
        from PIL import Image

        Image.fromarray(mask.astype(np.uint8) * 255).save(target)
    else:
        if target.suffix.lower() != ".npy":
            target = target.with_suffix(".npy")
        np.save(target, mask)

    print(f"saved mask to {target}")


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)

    if args.inspect_height_map:
        if args.source or args.optimize or args.summary or args.height_map_out:
            raise SystemExit("--inspect-height-map cannot be combined with simulation options")
        import matplotlib.pyplot as plt

        figure = inspect_height_map(args.inspect_height_map)
        plt.show()
        plt.close(figure)
        return 0

    if args.release_scale is not None and args.release_volume is not None:
        raise SystemExit("use --release-scale or --release-volume, not both")

    if args.optimize:
        import logging
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        from .optimize import optimize_nepal
        root = args.source or "data/nepal"
        study = optimize_nepal(root, study_name=args.study_name, storage=args.storage, output_dir=args.output_dir, data_dir=args.data_dir, steps=args.optimize_steps, max_steps=args.optimize_max_steps, n_trials=args.trials, n_jobs=args.n_jobs, use_float32=args.use_float32, use_numba=args.use_numba, use_cpp=args.use_cpp, cpp_threads=args.cpp_threads, check_every=args.check_every, stable_tolerance=None if args.no_early_stop else args.stable_tolerance, stable_window=args.stable_window, seed=args.seed, startup_trials=args.startup_trials)
        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        if completed:
            print("best:", study.best_params, study.best_value)
        else:
            print("No trials completed successfully")
        return 0

    if args.headless or args.save or args.summary or args.mask_out:
        import matplotlib

        matplotlib.use("Agg")

    keep_surface = args.source is None
    if args.source:
        p = Path(args.source)
        if p.is_dir():
            p = p / "ss3_arrays.npz"
        data = np.load(p)
        meta_path = p.parent / "ss3_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        side = float(meta.get("cellsize", 12.0))
        params = ModelParameters(
            pc=side,
            alpha_scale=args.alpha_scale,
        )
        model = SciddicaSS3(
            data["altitude"],
            data["thickness"],
            data["soil_depth"],
            params,
            domain=data["domain"] if "domain" in data else None,
            outlet=data["outlet"] if "outlet" in data else None,
            water_level=meta.get("water_level"),
            use_float32=args.use_float32,
            use_numba=args.use_numba,
            use_cpp=args.use_cpp, cpp_threads=args.cpp_threads,
        )
        domain = data["domain"] if "domain" in data else np.ones(model.altitude.shape, dtype=bool)
        x, y = cell_centres(model.height, model.width, side)
    else:
        params = ModelParameters(alpha_scale=args.alpha_scale)
        model, x, y = make_albano_like(args.n, params=params, use_float32=args.use_float32, use_numba=args.use_numba, use_cpp=args.use_cpp, cpp_threads=args.cpp_threads)
        domain = np.ones(model.altitude.shape, dtype=bool)

    if args.release_scale is not None:
        factor = model.scale_release(factor=args.release_scale, keep_surface=keep_surface)
        print(f"release scaled by {factor:.4g}; volume = {model.total_volume():.4g} m³")
    elif args.release_volume is not None:
        factor = model.scale_release(volume=args.release_volume, keep_surface=keep_surface)
        print(f"release scaled by {factor:.4g}; volume = {model.total_volume():.4g} m³")

    if args.summary or args.height_map_out:
        initial = model.thickness.copy()
        terrain = model.altitude + initial          # pre-event surface
        max_thickness = initial.copy()

        def track(m: SciddicaSS3, _i: int) -> None:
            np.maximum(max_thickness, m.thickness, out=max_thickness)

        model.run(args.steps, callback=track)
        if args.summary:
            plot_summary(model, x, y, max_thickness, initial, terrain, save=args.summary)
            print(f"saved summary figure to {args.summary}")
        if args.height_map_out:
            save_height_map(args.height_map_out, model, max_thickness, domain)

    elif args.headless:
        run_headless(model, steps=args.steps, report_every=args.report_every)

    elif args.save:
        animate(model, x, y, save=args.save, steps=args.steps)

    elif args.mask_out:
        # Only a mask was requested: just run the model, no window.
        model.run(args.steps)

    else:
        animate(model, x, y)

    if args.mask_out:
        save_mask(model.thickness > 0.1, args.mask_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())