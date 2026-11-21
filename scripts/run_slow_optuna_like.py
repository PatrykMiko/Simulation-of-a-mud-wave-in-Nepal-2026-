#!/usr/bin/env python3
"""Run a Nepal simulation with Optuna-sampled (wide-spread/aggressive) params.

This reproduces the per-trial cost seen during --optimize: some sampled
parameter sets spread much farther (thousands of active cells) and take far
longer per step than a default-parameter run.

Usage:
  .venv/bin/python scripts/run_slow_optuna_like.py
  .venv/bin/python scripts/run_slow_optuna_like.py --data-dir data/nepal_ss3/alos --steps 300 --seed 1
  .venv/bin/python scripts/run_slow_optuna_like.py --steps 300 --stable   # run to stability (optimize default)
"""
from __future__ import annotations

import argparse
import time

import optuna

from sciddica_ss3.constants import MIN_THICKNESS
from sciddica_ss3.optimize import jaccard_fitness, load_nepal_scene, params_from_trial, run_model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/nepal_ss3/alos", help="SS3 scene directory (ss3_arrays.npz + ss3_meta.json)")
    ap.add_argument("--root", default="data/nepal")
    ap.add_argument("--source", default="alos")
    ap.add_argument("--steps", type=int, default=300, help="fixed steps (ignored with --stable)")
    ap.add_argument("--stable", action="store_true", help="run to stability like optimize default (steps=None)")
    ap.add_argument("--seed", type=int, default=1, help="Optuna sampler seed (1 = wide spread / slow example)")
    ap.add_argument("--check-every", type=int, default=300)
    ap.add_argument("--no-cpp", action="store_true", help="disable C++ backend")
    args = ap.parse_args()

    scene = load_nepal_scene(args.root, args.source, data_dir=args.data_dir)
    trial = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed)).ask()
    params = params_from_trial(trial, pc=scene.pc)
    print(f"scene pc={scene.pc} shape={scene.altitude.shape} seed={args.seed}")
    print(f"params: adh={params.air.adh:.4f} pf={params.air.pf:.4f} pmt={params.air.pmt:.4f} "
          f"per={params.air.per:.4f} ptd={params.air.ptd:.4f} ped={params.air.ped:.4f} "
          f"shift_friction={params.air.shift_friction:.4f} pml={params.pml:.4f} pwr={params.pwr:.4f} "
          f"alpha_scale={params.alpha_scale:.4f}")

    steps = None if args.stable else args.steps
    t0 = time.perf_counter()
    model = run_model(
        scene, params, steps=steps,
        stable_tolerance=1e-4,
        use_float32=True, use_cpp=not args.no_cpp, check_every=args.check_every,
    )
    dt = time.perf_counter() - t0
    sim = model.thickness > MIN_THICKNESS
    iou = jaccard_fitness(scene.reference, sim)
    print(f"done in {dt:.2f}s steps={model.steps_completed} active={int(sim.sum())} iou={iou:.6f} "
          f"max_th={float(model.thickness.max()):.3f} mass={float(model.total_volume()):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
