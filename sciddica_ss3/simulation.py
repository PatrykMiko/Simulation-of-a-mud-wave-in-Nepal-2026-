"""Scene loading, time integration and native-grid diagnostics for SCIDDICA-SS3."""
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .automaton import SciddicaSS3
from .constants import GRAVITY
from .scenario import jaccard_fitness
from .state import ModelParameters

logger = logging.getLogger(__name__)
FOOTPRINT_THRESHOLD = 0.1
DEFAULT_MAX_STEPS = 50000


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


def load_nepal_scene(data_dir: Path | str) -> NepalScene:
    scene = NepalScene(**validate_ss3_conversion(Path(data_dir)))
    logger.info("loaded SS3 scene from %s (shape=%s, pc=%.3f)", data_dir, scene.altitude.shape, scene.pc)
    return scene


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
    *,
    cpp_threads: int | None = None,
    compact: bool = False,
    stop_event: threading.Event | None = None,
    observe: Callable[[SciddicaSS3], None] | None = None,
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
    cap = max_steps if max_steps is not None else DEFAULT_MAX_STEPS
    limit = min(steps, cap) if steps is not None else cap
    dtype = compute_dtype(use_float32)
    model = SciddicaSS3(
        altitude=np.asarray(scene.altitude, dtype=dtype),
        thickness=np.asarray(scene.thickness, dtype=dtype),
        soil_depth=np.asarray(scene.soil_depth, dtype=dtype),
        params=params, water_level=scene.water_level,
        use_float32=use_float32, use_numba=use_numba, use_cpp=use_cpp,
        compact=compact, cpp_threads=cpp_threads, domain=scene.domain, outlet=scene.outlet,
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
    initial_bed = model.soil_depth.sum(dtype=np.float64)
    if observe is not None:
        observe(model)

    for step in range(1, limit + 1):
        if stop_event is not None and stop_event.is_set():
            reason = "interrupted"
            break
        model.step()
        if model.active_indices is None:
            np.maximum(model.max_thickness, model.thickness, out=model.max_thickness)
        else:
            ids = model.active_indices
            peak = model.max_thickness.ravel()
            peak[ids] = np.maximum(peak[ids], model.thickness.ravel()[ids])
        if observe is not None:
            observe(model)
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
            logger.info("step=%d time_s=%.2f native_iou=%.6f thickness_change=%.3e mean_head=%.3e escaped_m3=%.3f",
                        step, model.time, record["iou"], thickness_change, mean_head, model.escaped_volume)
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

    eroded = float((initial_bed - model.soil_depth.sum(dtype=np.float64)) * params.cell_area)
    remaining = model.total_volume()
    residual = remaining + model.escaped_volume + model.mass_lost - initial_mass - eroded
    model.run_diagnostics = dict(
        volume_balance=dict(initial_m3=initial_mass, eroded_m3=eroded, remaining_m3=remaining,
                            escaped_m3=model.escaped_volume, water_loss_m3=model.mass_lost,
                            residual_m3=residual),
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
