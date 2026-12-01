"""Optuna-based hyperparameter optimization for SCIDDICA-SS3 on Nepal data."""

import json
import hashlib
import os
import signal
import tempfile
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from .automaton import SciddicaSS3
from .constants import GRAVITY
from .scenario import jaccard_fitness
from .state import MediumParameters, ModelParameters

logger = logging.getLogger(__name__)
_PLOT_LOCK = threading.Lock()
FOOTPRINT_THRESHOLD = 0.1
DEFAULT_MAX_STEPS = 50000
DEFAULT_STORAGE = "journal://sciddica_ss3_nepal_peak_v3.journal"
CALIBRATION_VERSION = "peak-footprint-0.1-distance-consistent-head-v3"
PARAMETER_RANGES = {
    "adh": (0.015, 0.025),
    "pf": (0.0, 0.5),
    "pmt": (0.0, 5.0),
    "per": (0.0, 0.2),
    "ptd": (0.1, 0.7),
    "ped": (0.0, 0.5),
    "shift_friction": (0.02, 0.3),
    "release_scale": (0.5, 2.0),
    "alpha_scale": (0.0, 2.0),
    "pml": (0.0, 0.5),
    "pwr": (0.0, 1.0),
}


def _trial_callback(study: optuna.Study, trial: optuna.Trial) -> None:
    value = trial.value if trial.value is not None else float("nan")
    try:
        best_value = study.best_value
    except ValueError:  # No completed trials yet.
        best_value = float("nan")
    logger.info(
        "trial=%d value=%.6f best=%.6f params=%s",
        trial.number,
        value,
        best_value,
        trial.params,
    )


@dataclass(frozen=True)
class NepalScene:
    altitude: np.ndarray
    thickness: np.ndarray
    soil_depth: np.ndarray
    domain: np.ndarray
    reference: np.ndarray
    pc: float
    water_level: float | None
    source_cellsize: float
    source_dir: str
    evaluation_mask: np.ndarray | None = None
    outlet: np.ndarray | None = None

    def __post_init__(self) -> None:
        shapes = [
            np.asarray(self.altitude).shape,
            np.asarray(self.thickness).shape,
            np.asarray(self.soil_depth).shape,
            np.asarray(self.domain).shape,
            np.asarray(self.reference).shape,
        ]
        if len({s for s in shapes}) != 1:
            raise ValueError("altitude, thickness, soil_depth, domain, reference must share shape")
        if not np.isfinite(self.pc) or self.pc <= 0:
            raise ValueError("pc must be finite and > 0")
        if self.evaluation_mask is None:
            object.__setattr__(self, "evaluation_mask", np.asarray(self.domain, dtype=bool).copy())
        if self.outlet is None:
            object.__setattr__(self, "outlet", np.zeros(shapes[0], dtype=bool))
        for name in ("evaluation_mask", "outlet"):
            if np.asarray(getattr(self, name)).shape != shapes[0]:
                raise ValueError(f"{name} must match scene shape")
        if np.any(self.evaluation_mask & ~self.domain) or not np.any(self.evaluation_mask):
            raise ValueError("evaluation_mask must be a nonempty subset of domain")
        if np.any(self.outlet & self.domain):
            raise ValueError("outlet must be outside domain")
        if np.any((self.thickness > 0) & ~self.domain) or np.any((self.soil_depth > 0) & ~self.domain):
            raise ValueError("release and soil must be inside domain")
        ref_arr = np.asarray(self.reference)
        dom_arr = np.asarray(self.domain)
        if np.any(ref_arr & ~self.evaluation_mask):
            raise ValueError("reference must be a subset of evaluation_mask")
        if np.any(ref_arr & ~dom_arr):
            raise ValueError("reference must be a subset of domain")


@dataclass(frozen=True)
class TrialConfig:
    """Sampled Optuna configuration: model parameters plus release-volume DOF."""
    params: ModelParameters
    release_scale: float


def validate_ss3_conversion(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    if not out_dir.exists() or not out_dir.is_dir():
        raise FileNotFoundError(f"{out_dir} does not exist or is not a directory; run ravaflow_tools.to_ss3 first")

    npz_path = out_dir / "ss3_arrays.npz"
    meta_path = out_dir / "ss3_meta.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"missing {npz_path}; run ravaflow_tools.to_ss3 first")
    if not meta_path.exists():
        raise FileNotFoundError(f"missing {meta_path}; run ravaflow_tools.to_ss3 first")

    try:
        with np.load(npz_path) as archive:
            data = {key: archive[key] for key in archive.files}
    except Exception as exc:
        raise ValueError(f"failed to load {npz_path}: {exc}") from exc

    required = ["altitude", "thickness", "soil_depth", "domain", "reference", "evaluation_mask", "outlet"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"missing keys in {npz_path}: {missing}; reconvert with ravaflow_tools.to_ss3 to preserve evaluation and boundary masks")

    altitude = np.asarray(data["altitude"])
    thickness = np.asarray(data["thickness"])
    soil_depth_arr = np.asarray(data["soil_depth"])
    domain = np.asarray(data["domain"])
    reference = np.asarray(data["reference"])

    shapes = [altitude.shape, thickness.shape, soil_depth_arr.shape, domain.shape, reference.shape]
    if len({s for s in shapes}) != 1 or len(shapes[0]) != 2:
        raise ValueError(f"arrays must share the same 2-D shape; got {[s for s in shapes]}")

    if not np.all(np.isfinite(altitude)):
        raise ValueError("altitude must be finite")
    if altitude.size == 0:
        raise ValueError("altitude must be non-empty")
    if not np.all(np.isfinite(thickness)) or np.any(thickness < 0):
        raise ValueError("thickness must be finite and >= 0")
    if not np.all(np.isfinite(soil_depth_arr)) or np.any(soil_depth_arr < 0):
        raise ValueError("soil_depth must be finite and >= 0")

    domain_bool = domain.astype(bool)
    reference_bool = reference.astype(bool)
    if np.any(reference_bool & ~domain_bool):
        raise ValueError("reference must be a subset of domain")
    if not np.any(domain_bool):
        raise ValueError("domain contains no cells")

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except Exception as exc:
        raise ValueError(f"failed to load {meta_path}: {exc}") from exc

    if "cellsize" not in meta:
        raise ValueError(f"missing 'cellsize' in {meta_path}")
    pc = float(meta["cellsize"])
    if not np.isfinite(pc) or pc <= 0:
        raise ValueError("cellsize must be finite and > 0")
    water_level = meta.get("water_level")
    if water_level is not None:
        water_level = float(water_level)
        if not np.isfinite(water_level):
            raise ValueError("water_level must be finite or None")
    source_cellsize = float(meta.get("source_cellsize", np.nan))
    source_dir = str(meta.get("source_dir", ""))

    return {
        "altitude": altitude.astype(np.float64),
        "thickness": thickness.astype(np.float64),
        "soil_depth": soil_depth_arr.astype(np.float64),
        "evaluation_mask": np.asarray(data["evaluation_mask"], dtype=bool),
        "outlet": np.asarray(data["outlet"], dtype=bool),
        "domain": domain_bool,
        "reference": reference_bool,
        "pc": pc,
        "water_level": water_level,
        "source_cellsize": source_cellsize,
        "source_dir": source_dir,
    }


def load_nepal_scene(root: Path | str = "data/nepal", source: str = "alos", data_dir: Path | str | None = None) -> NepalScene:
    if data_dir is not None:
        out_dir = Path(data_dir)
    else:
        root_p = Path(root)
        # If root is already an SS3 output directory, use it directly.
        if root_p.is_dir() and (root_p / "ss3_arrays.npz").exists():
            out_dir = root_p
        else:
            out_dir = root_p.parent / f"{root_p.name}_ss3" / source
    data = validate_ss3_conversion(out_dir)
    logger.info("loaded SS3 scene from %s (shape=%s, pc=%.3f)", out_dir, data["altitude"].shape, data["pc"])
    return NepalScene(
        altitude=data["altitude"],
        thickness=data["thickness"],
        soil_depth=data["soil_depth"],
        domain=data["domain"],
        reference=data["reference"],
        evaluation_mask=data["evaluation_mask"],
        outlet=data["outlet"],
        pc=data["pc"],
        water_level=data["water_level"],
        source_cellsize=data["source_cellsize"],
        source_dir=data["source_dir"],
    )


def params_from_trial(
    trial: optuna.trial.BaseTrial,
    pc: float,
    *,
    wet: bool = False,
    local_bounds: dict[str, tuple[float, float]] | None = None,
) -> TrialConfig:
    pt = 2.0
    rho = 2000.0

    def suggest(name: str) -> float:
        low, high = (local_bounds or {}).get(name, PARAMETER_RANGES[name])
        return trial.suggest_float(name, low, high)

    air = MediumParameters(
        adh=suggest("adh"),
        pf=suggest("pf"),
        pmt=suggest("pmt"),
        per=suggest("per"),
        ptd=suggest("ptd"),
        ped=suggest("ped"),
        shift_friction=suggest("shift_friction"),
    )

    release_scale = suggest("release_scale")

    return TrialConfig(
        params=ModelParameters(
            pc=pc,
            pt=pt,
            rho=rho,
            air=air,
            water=MediumParameters(),
            pml=suggest("pml") if wet else ModelParameters().pml,
            pwr=suggest("pwr") if wet else ModelParameters().pwr,
            alpha_scale=suggest("alpha_scale"),
        ),
        release_scale=release_scale,
    )


def load_local_search(
    path: Path | str,
    *,
    wet: bool,
    data_sha256: str,
    neighborhood_fraction: float,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    if not np.isfinite(neighborhood_fraction) or not 0 < neighborhood_fraction <= 1:
        raise ValueError("neighborhood_fraction must be > 0 and <= 1")
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read local-search parameters from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")

    center = payload.get("sampled_parameters")
    if not isinstance(center, dict):
        raise ValueError(f"{path} does not contain sampled_parameters")
    source_contract = payload.get("calibration_contract")
    if not isinstance(source_contract, dict) or source_contract.get("data_sha256") != data_sha256:
        raise ValueError("local-search parameters must come from the same input scene")

    expected_names = set(PARAMETER_RANGES)
    if not wet:
        expected_names.difference_update(("pml", "pwr"))
    if set(center) != expected_names:
        missing = sorted(expected_names - set(center))
        extra = sorted(set(center) - expected_names)
        raise ValueError(f"invalid sampled_parameters (missing={missing}, extra={extra})")

    validated_center: dict[str, float] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name in sorted(expected_names):
        value = center[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"local-search center {name} must be a finite number")
        global_low, global_high = PARAMETER_RANGES[name]
        value = float(value)
        if not global_low <= value <= global_high:
            raise ValueError(f"local-search center {name} is outside [{global_low}, {global_high}]")
        radius = (global_high - global_low) * neighborhood_fraction
        validated_center[name] = value
        bounds[name] = (max(global_low, value - radius), min(global_high, value + radius))
    return validated_center, bounds


def run_model(
    scene: NepalScene,
    params: ModelParameters,
    steps: int | None = None,
    soil_depth: float = 1.0,
    stable_tolerance: float | None = 1e-4,
    stable_window: int = 5,
    max_steps: int | None = None,
    release_scale: float | None = None,
    keep_surface: bool = False,
    log_every: int = 100,
    check_every: int = 100,
    use_float32: bool = False,
    use_numba: bool | None = None,
    use_cpp: bool | None = None,
    trial_number: int | None = None,
    *,
    cpp_threads: int | None = None,
    stop_event: threading.Event | None = None,
) -> SciddicaSS3:
    from .dtypes import compute_dtype
    if steps is not None and (not isinstance(steps, int) or steps < 0):
        raise ValueError("steps must be a nonnegative integer or None")
    if max_steps is not None and (not isinstance(max_steps, int) or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer or None")
    if check_every <= 0 or stable_window <= 0:
        raise ValueError("check_every and stable_window must be positive")
    if stable_tolerance is not None and (not np.isfinite(stable_tolerance) or stable_tolerance <= 0):
        raise ValueError("stable_tolerance must be positive and finite, or None")
    # A bounded default prevents slow creep from occupying an Optuna worker forever.
    cap = max_steps if max_steps is not None else DEFAULT_MAX_STEPS
    limit = min(steps, cap) if steps is not None else cap
    dtype = compute_dtype(use_float32)
    model = SciddicaSS3(
        altitude=np.asarray(scene.altitude, dtype=dtype),
        thickness=np.asarray(scene.thickness, dtype=dtype),
        soil_depth=np.asarray(scene.soil_depth, dtype=dtype),
        params=params, water_level=scene.water_level,
        use_float32=use_float32, use_numba=use_numba, use_cpp=use_cpp,
        cpp_threads=cpp_threads, domain=scene.domain, outlet=scene.outlet,
    )
    if release_scale is not None:
        model.scale_release(factor=release_scale, keep_surface=keep_surface)

    model.max_thickness = model.thickness.copy()  # Includes the initial release.
    previous_thickness = model.thickness.copy()
    previous_mass = model.total_volume()
    previous_energy = model.kinetic_energy()
    previous_escaped = 0.0
    previous_mask = model.max_thickness >= FOOTPRINT_THRESHOLD
    stable_count = 0
    history = []
    reason = "steps" if steps is not None and steps <= cap else "max_steps"
    initial_mass = model.total_volume()

    for step in range(1, limit + 1):
        if stop_event is not None and stop_event.is_set():
            reason = "interrupted"
            break
        model.step()
        np.maximum(model.max_thickness, model.thickness, out=model.max_thickness)
        if step % check_every != 0 and step != limit:
            continue
        mass = model.total_volume()
        energy = model.kinetic_energy()
        mask = model.max_thickness >= FOOTPRINT_THRESHOLD
        mass_change = abs(mass - previous_mass) / max(previous_mass, 1e-12)
        thickness_change = float(np.abs(model.thickness - previous_thickness).sum(dtype=np.float64)
                                 / max(previous_thickness.sum(dtype=np.float64), 1e-12))
        extent_change = 1.0 - jaccard_fitness(previous_mask, mask)
        energy_change = abs(energy - previous_energy) / max(abs(energy), abs(previous_energy), 1.0)
        escaped_change = (model.escaped_volume - previous_escaped) / max(initial_mass, 1e-12)
        # Specific kinetic head prevents stable, circulating flow from counting as rest.
        mean_head = energy / max(params.rho * GRAVITY * mass, 1e-12)
        record = dict(steps=step, time_s=float(model.time), volume_m3=mass,
                      escaped_volume_m3=model.escaped_volume, kinetic_energy_j=energy,
                      mean_kinetic_head_m=mean_head, mass_change=mass_change,
                      thickness_change=thickness_change, extent_change=extent_change,
                      energy_change=energy_change, escaped_change=escaped_change,
                      iou=score_footprint(scene, mask))
        history.append(record)
        if log_every and (step % log_every == 0 or step == limit):
            logger.info("trial=%s step=%d iou=%.6f thickness_change=%.3e mean_head=%.3e escaped_m3=%.3f",
                        trial_number, step, record["iou"], thickness_change, mean_head, model.escaped_volume)
        # Only full check intervals count toward consecutive stable observations.
        stable = (stable_tolerance is not None and step % check_every == 0
                  and max(mass_change, thickness_change, extent_change, energy_change, escaped_change) < stable_tolerance
                  and mean_head < 1e-4)
        stable_count = stable_count + 1 if stable else 0
        if stable_count >= stable_window:
            reason = "converged"
            break
        previous_mass, previous_energy, previous_escaped = mass, energy, model.escaped_volume
        np.copyto(previous_thickness, model.thickness)
        previous_mask = mask

    model.run_diagnostics = dict(
        steps_completed=model.steps_completed, simulated_time_s=float(model.time),
        termination_reason=reason, converged=reason == "converged",
        escaped_volume_m3=model.escaped_volume, water_loss_volume_m3=model.mass_lost,
        checks=history,
    )
    return model


def score_footprint(scene: NepalScene, footprint: np.ndarray) -> float:
    """IoU only where the observed extent is known."""
    return jaccard_fitness(scene.reference[scene.evaluation_mask], footprint[scene.evaluation_mask])


def peak_footprint(model: SciddicaSS3) -> np.ndarray:
    return model.max_thickness >= FOOTPRINT_THRESHOLD


def run_simulation(*args, **kwargs) -> np.ndarray:
    model = run_model(*args, **kwargs)
    return peak_footprint(model)


def iou_for_params(
    scene: NepalScene,
    params: ModelParameters,
    steps: int | None = None,
    stable_tolerance: float | None = 1e-4,
    release_scale: float | None = None,
    keep_surface: bool = False,
    max_steps: int | None = None,
    use_float32: bool = True,
    use_numba: bool | None = True,
    use_cpp: bool | None = None,
    *,
    cpp_threads: int | None = None,
) -> float:
    simulated = run_simulation(
        scene,
        params,
        steps,
        stable_tolerance=stable_tolerance,
        release_scale=release_scale,
        keep_surface=keep_surface,
        max_steps=max_steps,
        use_float32=use_float32,
        use_numba=use_numba,
        use_cpp=use_cpp,
        cpp_threads=cpp_threads,
    )
    return score_footprint(scene, simulated)


def save_best_visualization(scene: NepalScene, model: SciddicaSS3, trial: optuna.Trial, output_dir: Path | str = "best_results_peak_v3") -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"best_trial_{trial.number:04d}_iou.png"

    ref = np.asarray(scene.reference, dtype=bool) & scene.evaluation_mask
    views = (
        (model.thickness >= FOOTPRINT_THRESHOLD, "Mud present at final step (≥0.1 m)"),
        (peak_footprint(model), "Ever reached ≥0.1 m — calibration footprint"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (mask, label) in zip(axes, views):
        sim = mask & scene.evaluation_mask
        comp = np.ones(ref.shape + (3,), dtype=float)
        comp[ref & sim] = [0.0, 0.8, 0.0]
        comp[~ref & sim] = [1.0, 0.0, 0.0]
        comp[ref & ~sim] = [0.0, 0.4, 1.0]
        comp[~scene.evaluation_mask] = [0.85, 0.85, 0.85]
        ax.imshow(comp, interpolation="nearest")
        ax.set_title(f"{label}\nIoU={score_footprint(scene, mask):.3f}")
        ax.axis("off")
    diagnostics = model.run_diagnostics
    fig.suptitle(f"Trial {trial.number}, step {model.steps_completed} — {diagnostics['termination_reason']}")
    legend_elements = [
        Patch(facecolor="0.85", label="Unknown / excluded"),
        Patch(facecolor="green", label="Overlap"),
        Patch(facecolor="red", label="Simulated only"),
        Patch(facecolor="blue", label="Observed only"),
    ]
    axes[1].legend(handles=legend_elements, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("saved best comparison map: %s", path)
    return path


def make_objective(
    scene: NepalScene,
    steps: int | None = None,
    stable_tolerance: float | None = 1e-4,
    output_dir: Path | str = "best_results_peak_v3",
    use_float32: bool = True,
    use_numba: bool | None = True,
    use_cpp: bool | None = None,
    check_every: int = 100,
    release_scale: float | None = None,
    keep_surface: bool = False,
    max_steps: int | None = None,
    *,
    cpp_threads: int | None = None,
    stable_window: int = 5,
    stop_event: threading.Event | None = None,
    local_bounds: dict[str, tuple[float, float]] | None = None,
):
    if cpp_threads is None:
        cpp_threads = 1
    best = {"value": -1.0}
    best_lock = threading.Lock()

    def objective(trial: optuna.Trial) -> float:
        if stop_event is not None and stop_event.is_set():
            raise optuna.TrialPruned("Calibration interrupted")
        config = params_from_trial(trial, pc=scene.pc, wet=scene.water_level is not None,
                                   local_bounds=local_bounds)
        params = config.params
        effective_release_scale = config.release_scale if release_scale is None else release_scale
        try:
            model = run_model(
                scene,
                params,
                steps,
                stable_tolerance=stable_tolerance,
                stable_window=stable_window,
                stop_event=stop_event,
                release_scale=effective_release_scale,
                keep_surface=keep_surface,
                max_steps=max_steps,
                use_float32=use_float32,
                use_numba=use_numba,
                use_cpp=use_cpp,
                cpp_threads=cpp_threads,
                check_every=check_every,
                trial_number=trial.number,
            )
            if model.run_diagnostics["termination_reason"] == "interrupted":
                for key, value in model.run_diagnostics.items():
                    trial.set_user_attr(key, value)
                raise optuna.TrialPruned("Calibration interrupted; partial result not scored")
            simulated = peak_footprint(model)
            iou = score_footprint(scene, simulated)
            for key, value in model.run_diagnostics.items():
                trial.set_user_attr(key, value)
            observed = scene.reference[scene.evaluation_mask]
            predicted = simulated[scene.evaluation_mask]
            tp = int(np.count_nonzero(observed & predicted))
            fp = int(np.count_nonzero(~observed & predicted))
            fn = int(np.count_nonzero(observed & ~predicted))
            trial.set_user_attr("precision", tp / max(tp + fp, 1))
            trial.set_user_attr("recall", tp / max(tp + fn, 1))
            trial.set_user_attr("false_positive_cells", fp)
            trial.set_user_attr("false_negative_cells", fn)
            trial.set_user_attr("false_positive_area_m2", fp * params.cell_area)
            trial.set_user_attr("iou", iou)
            trial.set_user_attr("release_scale", float(effective_release_scale))
            base_volume = float(np.asarray(scene.thickness).sum() * params.cell_area)
            trial.set_user_attr("initial_mass_m3", float(base_volume * effective_release_scale))
            trial.set_user_attr("final_mass_m3", float(model.total_volume()))
            with best_lock:
                if iou > best["value"]:
                    with _PLOT_LOCK:
                        save_best_visualization(scene, model, trial, output_dir)
                    best["value"] = iou
            return iou
        except FloatingPointError as exc:
            trial.set_user_attr("error", str(exc))
            raise

    return objective


def resolve_storage(storage: str | optuna.storages.BaseStorage | None, n_jobs: int):
    """Journal storage supports parallel queued trials without SQLite row-lock races."""
    if isinstance(storage, str) and storage.startswith("journal://"):
        path_text = storage[len("journal://"):]
        if not path_text:
            raise ValueError("journal:// requires a file path")
        path = Path(path_text).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(path)))
    if isinstance(storage, str) and storage.startswith("sqlite:") and n_jobs > 1:
        raise ValueError("Parallel trials require journal:// or a server database; use --n-jobs 1 with SQLite")
    return storage


def export_best_parameters(study, scene, output_dir, contract):
    """Write a replayable configuration from completed trials only."""
    try:
        best = study.best_trial
    except ValueError:
        return None
    config = params_from_trial(optuna.trial.FixedTrial(best.params), scene.pc,
                               wet=scene.water_level is not None)
    payload = dict(study_name=study.study_name, trial_number=best.number, value=best.value,
                   model_parameters=asdict(config.params),
                   release_scale=best.user_attrs.get("release_scale", config.release_scale),
                   sampled_parameters=best.params, diagnostics=best.user_attrs,
                   calibration_contract=contract)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out,
                                     prefix="best_parameters.", suffix=".tmp", delete=False) as f:
        json.dump(payload, f, indent=2)
        temporary = f.name
    target = out / "best_parameters.json"
    os.replace(temporary, target)
    return target


def optimize_nepal(
    data_root: Path | str = "data/nepal",
    source: str = "alos",
    data_dir: Path | str | None = None,
    steps: int | None = None,
    n_trials: int = 200,
    n_jobs: int = 1,
    study_name: str = "sciddica_ss3_nepal_peak_v3",
    stable_tolerance: float | None = 1e-4,
    storage: str | optuna.storages.BaseStorage | None = DEFAULT_STORAGE,
    callbacks: bool = True,
    output_dir: Path | str = "best_results_peak_v3",
    use_float32: bool = True,
    use_numba: bool | None = None,
    use_cpp: bool | None = None,
    check_every: int = 300,
    max_steps: int | None = None,
    *,
    cpp_threads: int | None = None,
    stable_window: int = 5,
    seed: int = 42,
    startup_trials: int = 40,
    local_search_from: Path | str | None = None,
    neighborhood_fraction: float = 0.1,
) -> optuna.Study:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if cpp_threads is None:
        cpp_threads = 1  # Trial-level parallelism is the calibration default.
    if n_jobs < 1 or n_trials < 0 or cpp_threads < 1:
        raise ValueError("n_jobs and cpp_threads must be positive; n_trials must be nonnegative")
    if startup_trials < 1 or check_every < 1 or stable_window < 1:
        raise ValueError("startup_trials, check_every and stable_window must be positive")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    if steps is not None and steps < 0:
        raise ValueError("steps must be nonnegative")
    if stable_tolerance is not None and (not np.isfinite(stable_tolerance) or stable_tolerance <= 0):
        raise ValueError("stable_tolerance must be positive and finite")
    storage = resolve_storage(storage, n_jobs)
    logger.info("Calibration: %d parallel trials × %d native threads per trial; step cap %d",
                n_jobs, cpp_threads, max_steps or DEFAULT_MAX_STEPS)
    scene = load_nepal_scene(data_root, source, data_dir=data_dir)
    from .dtypes import resolve_cpp_flag, resolve_numba_flag
    use_cpp = resolve_cpp_flag(use_cpp)
    use_numba = resolve_numba_flag(use_numba) if not use_cpp else False
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials,
                                         multivariate=True, constant_liar=n_jobs > 1),
        storage=storage,
        load_if_exists=True,
    )
    # Historical scores use different masks/stopping rules and cannot be resumed.
    digest = hashlib.sha256()
    for array in (scene.altitude, scene.thickness, scene.soil_depth, scene.domain,
                  scene.reference, scene.evaluation_mask, scene.outlet):
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    contract = dict(version=CALIBRATION_VERSION, data_sha256=digest.hexdigest(), pc=scene.pc,
                    water_level=scene.water_level, use_float32=use_float32,
                    use_cpp=use_cpp, use_numba=use_numba, steps=steps,
                    max_steps=max_steps or DEFAULT_MAX_STEPS, check_every=check_every,
                    stable_tolerance=stable_tolerance, stable_window=stable_window)
    local_center = None
    local_bounds = None
    if local_search_from is not None:
        local_center, local_bounds = load_local_search(
            local_search_from,
            wet=scene.water_level is not None,
            data_sha256=contract["data_sha256"],
            neighborhood_fraction=neighborhood_fraction,
        )
        contract["local_search"] = dict(
            center=local_center,
            neighborhood_fraction=neighborhood_fraction,
        )
    existing = study.user_attrs.get("calibration_contract")
    if (existing is not None and existing != contract) or (existing is None and study.trials):
        raise ValueError("Study uses a different or unknown calibration contract; select a new study_name/storage")
    study.set_user_attr("calibration_contract", contract)
    study.set_user_attr("sampler_configuration", dict(seed=seed, startup_trials=startup_trials,
                         multivariate=True, constant_liar=n_jobs > 1))
    if local_center is not None and not study.trials:
        study.enqueue_trial(local_center)
    stop_event = threading.Event()

    def stop_callback(study, trial):
        if stop_event.is_set():
            study.stop()

    def request_stop(signum, frame):
        stop_event.set()
        logger.info("Stopping calibration: active trials will stop at their next step; partial results are not scored")

    callback_list = [stop_callback] + ([_trial_callback] if callbacks else [])
    previous_handler = None
    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        study.optimize(
            make_objective(
                scene, steps, stable_tolerance, output_dir,
                use_float32=use_float32, use_numba=use_numba, use_cpp=use_cpp,
                cpp_threads=cpp_threads, check_every=check_every, max_steps=max_steps,
                stable_window=stable_window, stop_event=stop_event, local_bounds=local_bounds,
            ),
            n_trials=n_trials, n_jobs=n_jobs, callbacks=callback_list,
            catch=(FloatingPointError,),
        )
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        path = export_best_parameters(study, scene, output_dir, contract)
        if path is not None:
            logger.info("Saved best completed trial to %s", path)
    return study


def main(argv=None) -> int:
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Optimize SCIDDICA-SS3 parameters on Nepal data")
    p.add_argument("root", nargs="?", default="data/nepal", help="Root directory containing <source>_ss3/")
    p.add_argument("--data-root", default=None, help="Root directory containing <source>_ss3/ (alias)")
    p.add_argument("--data-dir", default=None, help="Direct path to SS3 directory")
    p.add_argument("--source", default="alos", help="Source name")
    p.add_argument("--trials", "--n-trials", dest="trials", type=int, default=200, help="Number of optuna trials")
    p.add_argument("--n-jobs", type=int, default=1, help="Number of parallel Optuna workers")
    p.add_argument("--steps", type=int, default=None, help="Steps per trial (default: run to stability)")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Hard step cap per trial (default: 50000; capped trials are marked unconverged)")
    p.add_argument(
        "--use-float32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use float32 compute dtype (default: enabled)",
    )

    p.add_argument(
        "--use-numba",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use numba kernels when available (default: enabled)",
    )
    p.add_argument(
        "--use-cpp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use C++ kernels when available (default: enabled)",
    )
    p.add_argument("--cpp-threads", "--n-cores", dest="cpp_threads", type=int, default=1, help="Native CPU threads per trial, not a total budget (default: 1)")
    p.add_argument("--check-every", type=int, default=300, help="Interval for early-stopping check/logging")
    p.add_argument("--study-name", default="sciddica_ss3_nepal_peak_v3", help="Optuna study name")
    p.add_argument("--storage", default=DEFAULT_STORAGE, help="journal://path (parallel default), or Optuna database URL")
    p.add_argument("--output-dir", default="best_results_peak_v3", help="Directory for best-trial visualizations")
    p.add_argument("--seed", type=int, default=42, help="Sampler seed; parallel completion order still affects suggestions")
    p.add_argument("--startup-trials", type=int, default=40, help="Initial random exploration before multivariate TPE (default: 40)")
    p.add_argument("--local-search-from", default=None, metavar="BEST_PARAMETERS_JSON",
                   help="Search near sampled parameters in a best_parameters.json from the same scene")
    p.add_argument("--neighborhood-fraction", type=float, default=0.1,
                   help="Half-width of local bounds as a fraction of each full search range (default: 0.1)")
    p.add_argument("--stable-tolerance", type=float, default=1e-4)
    p.add_argument("--stable-window", type=int, default=5, help="Consecutive stable checks before stopping")
    p.add_argument("--no-early-stop", action="store_true", help="Disable convergence stopping and use the entire step budget")
    a = p.parse_args(argv)

    data_root = a.data_root if a.data_root is not None else a.root
    study = optimize_nepal(
        data_root=data_root,
        source=a.source,
        data_dir=a.data_dir,
        steps=a.steps,
        max_steps=a.max_steps,
        n_trials=a.trials,
        n_jobs=a.n_jobs,
        study_name=a.study_name,
        storage=a.storage,
        output_dir=a.output_dir,
        use_float32=a.use_float32,
        use_numba=a.use_numba,
        use_cpp=a.use_cpp,
        cpp_threads=a.cpp_threads,
        local_search_from=a.local_search_from,
        neighborhood_fraction=a.neighborhood_fraction,
        check_every=a.check_every,
        stable_tolerance=None if a.no_early_stop else a.stable_tolerance,
        stable_window=a.stable_window, seed=a.seed, startup_trials=a.startup_trials,
    )
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print("best:", study.best_params, study.best_value)
    else:
        print("No trials completed successfully")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
