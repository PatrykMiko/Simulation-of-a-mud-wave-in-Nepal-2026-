#!/usr/bin/env python3
"""Core SCIDDICA-SS3 cellular automaton."""

from __future__ import annotations

import numpy as np

from .constants import GRAVITY, MIN_THICKNESS, DIRECTION_X, DIRECTION_Y, NEIGHBOUR_OFFSETS
from .dtypes import compute_eps, resolve_cpp_flag, resolve_numba_flag
from .geometry import neighbour_stack, shifted
from .flow import minimization_algorithm, momentum_elevation_correction
from .shift import _shift_fraction, _external_flow_after_water_loss, _internal_barycentre, _medium_arrays
from .state import FlowState, ModelParameters, OutflowPhase

try:  # optional C++ backend
    from sciddica_ss3_cpp import step_full as _cpp_step_full
    from sciddica_ss3_cpp import record_impact as _cpp_record_impact
except Exception:  # pragma: no cover - C++ backend unavailable
    _cpp_step_full = None
    _cpp_record_impact = None

# Debris thickness above which a cell counts as impacted. Matches the impact
# threshold used by the visualization (`max_thickness > 0.05`).
IMPACT_THRESHOLD = 0.05


class SciddicaSS3:
    """Synchronous SCIDDICA-SS3 cellular automaton on a hexagonal grid."""

    def __init__(
        self,
        altitude: np.ndarray,
        thickness: np.ndarray,
        soil_depth: np.ndarray,
        params: ModelParameters | None = None,
        water_level: float | None = None,
        use_float32: bool = False,
        use_numba: bool | None = None,
        use_cpp: bool | None = None,
        cpp_threads: int | None = None,
        *,
        compact: bool = False,
        domain: np.ndarray | None = None,
        outlet: np.ndarray | None = None,
    ) -> None:
        self.params = params or ModelParameters()
        self.use_float32 = bool(use_float32)
        self.use_numba = resolve_numba_flag(use_numba)
        self.use_cpp = resolve_cpp_flag(use_cpp)
        self._active = None
        self.active_indices = None
        if compact:
            if not self.use_cpp:
                raise ValueError("compact mode requires the native backend")
            from sciddica_ss3_cpp import ActiveSet
            self._active = ActiveSet()
        if cpp_threads is not None and (isinstance(cpp_threads, bool) or not isinstance(cpp_threads, int) or cpp_threads < 1):
            raise ValueError("cpp_threads must be a positive integer or None")
        self.cpp_threads = cpp_threads
        if self.use_cpp and _cpp_step_full is None:
            raise ImportError("C++ extension is incompatible; rebuild sciddica_ss3_cpp")
        if self.use_numba and not self.use_cpp:
            from .shift import njit
            if njit is None:
                raise ImportError("Numba was requested but is unavailable")
        self._dtype = np.float32 if self.use_float32 else float
        self._eps = compute_eps(self._dtype)

        p = self.params
        # C++ backend parameters (mirrors ModelParameters / MediumParameters).
        self._cpp_pc = float(p.pc)
        self._cpp_pt = float(p.pt)
        self._cpp_rho = float(p.rho)
        self._cpp_alpha_scale = float(p.alpha_scale)
        self._cpp_pml = float(p.pml)
        self._cpp_pwr = float(p.pwr)
        self._cpp_rho_water = float(p.rho_water)
        self._cpp_adh_air = float(p.air.adh)
        self._cpp_pf_air = float(p.air.pf)
        self._cpp_pmt_air = float(p.air.pmt)
        self._cpp_per_air = float(p.air.per)
        self._cpp_ptd_air = float(p.air.ptd)
        self._cpp_ped_air = float(p.air.ped)
        self._cpp_shift_friction_air = float(p.air.shift_friction)
        self._cpp_adh_w = float(p.water.adh)
        self._cpp_pf_w = float(p.water.pf)
        self._cpp_pmt_w = float(p.water.pmt)
        self._cpp_per_w = float(p.water.per)
        self._cpp_ptd_w = float(p.water.ptd)
        self._cpp_ped_w = float(p.water.ped)
        self._cpp_shift_friction_w = float(p.water.shift_friction)
        self._cpp_impact_threshold = float(IMPACT_THRESHOLD)

        # Pre-build the (6, H, W) inside mask as unsigned char for the C++ backend.
        self._inside_uc: np.ndarray | None = None

        if water_level is not None and not np.isfinite(water_level):
            raise ValueError("water_level must be finite or None")

        self.water_level = water_level

        a = np.asarray(altitude, dtype=self._dtype)
        th = np.asarray(thickness, dtype=self._dtype)
        soil = np.asarray(soil_depth, dtype=self._dtype)

        if a.ndim != 2 or th.shape != a.shape or soil.shape != a.shape:
            raise ValueError(
                "altitude, thickness and soil_depth must share a 2-D shape"
            )

        if a.size == 0 or not np.all(np.isfinite(a)):
            raise ValueError("altitude must be a non-empty finite array")

        if not np.all(np.isfinite(th)) or not np.all(np.isfinite(soil)):
            raise ValueError("thickness and soil_depth must be finite")

        if np.any(th < 0) or np.any(soil < 0):
            raise ValueError("thickness and soil_depth cannot be negative")

        zeros = np.zeros_like(a)

        self.state = FlowState(
            altitude=a.copy(),
            thickness=th.copy(),
            soil_depth=soil.copy(),
            kinetic_head=zeros.copy(),
            momentum_x=zeros.copy(),
            momentum_y=zeros.copy(),
            barycentre_x=zeros.copy(),
            barycentre_y=zeros.copy(),
        )

        self.height, self.width = a.shape
        self.time = 0.0
        self.mass_lost = 0.0
        self.steps_completed = 0

        terrain = np.ones(a.shape, dtype=bool) if domain is None else np.asarray(domain, dtype=bool)
        exits = np.zeros(a.shape, dtype=bool) if outlet is None else np.asarray(outlet, dtype=bool)
        if terrain.shape != a.shape or exits.shape != a.shape:
            raise ValueError("domain and outlet must match the state shape")
        if np.any(terrain & exits):
            raise ValueError("domain and outlet must be disjoint")
        if np.any((th > 0) & ~terrain) or np.any((soil > 0) & ~terrain):
            raise ValueError("release and soil must be inside domain")
        self.escaped_volume = 0.0
        # Only outlet cells adjacent to terrain can receive debris.
        adjacent = neighbour_stack(terrain, fill_value=False).any(axis=0)
        self._outlet_indices = np.flatnonzero(exits & adjacent)
        self._inside = (neighbour_stack(terrain | exits, fill_value=False)
                        & terrain[None, :, :])
        self._inside_uc = self._inside.astype(np.uint8)
        self._max_impact_mask = np.zeros((self.height, self.width), dtype=bool)

    @property
    def altitude(self) -> np.ndarray:
        return self.state.altitude

    @property
    def thickness(self) -> np.ndarray:
        return self.state.thickness

    @property
    def soil_depth(self) -> np.ndarray:
        return self.state.soil_depth

    @property
    def kinetic_head(self) -> np.ndarray:
        return self.state.kinetic_head

    @property
    def momentum_x(self) -> np.ndarray:
        return self.state.momentum_x

    @property
    def momentum_y(self) -> np.ndarray:
        return self.state.momentum_y

    def submerged(self, altitude: np.ndarray | None = None) -> np.ndarray:
        """Return the mask of cells below the configured water level."""
        a = self.altitude if altitude is None else altitude

        if self.water_level is None:
            return np.zeros_like(a, dtype=bool)

        return a < self.water_level

    def total_volume(self) -> float:
        """Current debris volume [m³], excluding uneroded soil."""
        return float(self.thickness.sum(dtype=np.float64) * self.params.cell_area)

    def kinetic_energy(self) -> float:
        """Kinetic energy implied by Qkh [J]."""
        return float(
            self.params.rho
            * GRAVITY
            * self.params.cell_area
            * np.sum(self.thickness * self.kinetic_head, dtype=np.float64)
        )

    def total_energy(self) -> float:
        """Reconstruct total debris energy."""
        cell_energy = (
            self.thickness * (0.5 * self.thickness + self.altitude + self.kinetic_head)
        )

        return float(
            self.params.rho * GRAVITY * self.params.cell_area * cell_energy.sum(dtype=np.float64)
        )

    def _mobilize_soil(self) -> tuple[np.ndarray, ...]:
        """Apply progressive soil mobilization and the SS2 erosion head loss."""
        st = self.state

        old_thickness = st.thickness
        submerged = self.submerged(st.altitude)

        (
            adh,
            pf,
            pmt,
            per,
            ptd,
            ped,
            friction,
        ) = _medium_arrays(submerged, self.params)

        above_threshold = np.maximum(st.kinetic_head - pmt, 0.0)

        erosion = np.minimum(per * above_threshold, st.soil_depth)
        erosion = np.where(old_thickness > self._eps, erosion, 0.0)
        erosion = np.maximum(erosion, 0.0)
        active_erosion = erosion > self._eps

        head_after_erosion_loss = np.maximum(st.kinetic_head - ped * above_threshold, 0.0)

        dilution = np.divide(
            old_thickness,
            old_thickness + erosion,
            out=np.ones_like(old_thickness),
            where=(old_thickness + erosion) > self._eps,
        )

        new_head = np.where(
            active_erosion,
            head_after_erosion_loss * dilution,
            st.kinetic_head,
        )

        mass_ratio = np.divide(
            old_thickness + erosion,
            old_thickness,
            out=np.ones_like(old_thickness),
            where=old_thickness > self._eps,
        )

        velocity_scale = np.sqrt(
            np.divide(
                new_head,
                st.kinetic_head,
                out=np.ones_like(new_head),
                where=st.kinetic_head > self._eps,
            )
        )

        momentum_scale = mass_ratio * velocity_scale

        st.altitude = st.altitude - erosion
        st.soil_depth = np.maximum(st.soil_depth - erosion, 0.0)
        st.thickness = st.thickness + erosion
        st.kinetic_head = new_head

        st.momentum_x = st.momentum_x * momentum_scale
        st.momentum_y = st.momentum_y * momentum_scale

        submerged = self.submerged(st.altitude)

        (
            adh,
            pf,
            pmt,
            per,
            ptd,
            ped,
            friction,
        ) = _medium_arrays(submerged, self.params)

        return submerged, adh, pf, ptd, friction

    def _make_phase(
        self,
        requested: np.ndarray,
        kinetic_head: np.ndarray,
        source_surface_for_shift: np.ndarray,
        neighbour_surface_for_shift: np.ndarray,
        submerged: np.ndarray,
        neighbour_submerged: np.ndarray,
        friction: np.ndarray,
        barycentre_x: np.ndarray | None = None,
        barycentre_y: np.ndarray | None = None,
        correction: np.ndarray | None = None,
    ) -> OutflowPhase:
        """Apply SS2 shifting and the SS3 air–water matter-loss rule."""
        st = self.state

        shifted_result = _shift_fraction(
            kinetic_head=kinetic_head,
            source_surface=source_surface_for_shift,
            neighbour_surface=neighbour_surface_for_shift,
            barycentre_x=st.barycentre_x if barycentre_x is None else barycentre_x,
            barycentre_y=st.barycentre_y if barycentre_y is None else barycentre_y,
            shift_friction=friction,
            submerged=submerged,
            params=self.params,
            use_numba=self.use_numba,
        )

        external = requested * shifted_result.external_fraction

        received, _lost_depth = _external_flow_after_water_loss(
            external,
            submerged,
            neighbour_submerged,
            self.params,
        )

        if self.params.limit_transfers:
            # Use frozen totals so all donors see the same incoming load.
            # The first pass has a directional bias, the second uses the
            # actual intermediate surface. Reject whole requests, preserving
            # the split between shifted and retained material.
            incoming = np.zeros_like(kinetic_head)
            for d, (dq, dr) in enumerate(NEIGHBOUR_OFFSETS):
                incoming += shifted(received[d], -dq, -dr, 0.0)
            jump = external.sum(axis=0) + neighbour_stack(incoming, fill_value=0.0)
            drop = source_surface_for_shift - neighbour_surface_for_shift
            if correction is not None:
                drop -= correction
            scale = np.ones_like(external)
            np.divide(np.maximum(drop, 0.0), jump, out=scale,
                      where=(external > 0) & (jump > drop))
            requested = requested * scale
            external *= scale
            received *= scale

        (
            _adh,
            _pf,
            _pmt,
            _per,
            ptd,
            _ped,
            _fc,
        ) = _medium_arrays(submerged, self.params)

        external_head = shifted_result.kinetic_head * (1.0 - ptd)[None, :, :]
        external_head = np.where(external > self._eps, external_head, 0.0)

        internal = np.maximum(requested - external, 0.0)

        return OutflowPhase(
            requested=requested,
            external=external,
            received=received,
            kinetic_head=external_head,
            shifted_kinetic_head=shifted_result.kinetic_head,
            fraction=shifted_result.external_fraction,
            travelled=shifted_result.travelled,
            internal=internal,
            internal_barycentre_x=shifted_result.internal_barycentre_x,
            internal_barycentre_y=shifted_result.internal_barycentre_y,
            external_barycentre_x=shifted_result.external_barycentre_x,
            external_barycentre_y=shifted_result.external_barycentre_y,
        )

    def _inflows(self, phase1: OutflowPhase, phase2: OutflowPhase) -> tuple[np.ndarray, ...]:
        """Compose incoming mass, kinetic-energy proxy, momentum and centroids."""
        st = self.state
        shape = st.altitude.shape

        incoming_mass = np.zeros(shape, dtype=float)
        incoming_head_mass = np.zeros(shape, dtype=float)
        incoming_px = np.zeros(shape, dtype=float)
        incoming_py = np.zeros(shape, dtype=float)

        incoming_bx_mass = np.zeros(shape, dtype=float)
        incoming_by_mass = np.zeros(shape, dtype=float)

        for direction, (dq, dr) in enumerate(NEIGHBOUR_OFFSETS):
            mass1 = shifted(phase1.received[direction], -dq, -dr, 0.0)
            mass2 = shifted(phase2.received[direction], -dq, -dr, 0.0)

            head_mass1 = shifted(
                phase1.received[direction] * phase1.kinetic_head[direction],
                -dq,
                -dr,
                0.0,
            )
            head_mass2 = shifted(
                phase2.received[direction] * phase2.kinetic_head[direction],
                -dq,
                -dr,
                0.0,
            )

            mass_k = mass1 + mass2
            head_mass_k = head_mass1 + head_mass2

            incoming_mass += mass_k
            incoming_head_mass += head_mass_k

            mean_head = np.divide(
                head_mass_k,
                mass_k,
                out=np.zeros_like(mass_k),
                where=mass_k > self._eps,
            )

            speed_k = np.sqrt(2.0 * GRAVITY * mean_head)
            momentum_k = (
                self.params.rho * self.params.cell_area * mass_k * speed_k
            )

            incoming_px += momentum_k * DIRECTION_X[direction]
            incoming_py += momentum_k * DIRECTION_Y[direction]

            source_bx_mass = (
                phase1.received[direction] * phase1.external_barycentre_x[direction]
                + phase2.received[direction] * phase2.external_barycentre_x[direction]
            )
            source_by_mass = (
                phase1.received[direction] * phase1.external_barycentre_y[direction]
                + phase2.received[direction] * phase2.external_barycentre_y[direction]
            )

            incoming_bx_mass += shifted(source_bx_mass, -dq, -dr, 0.0)
            incoming_by_mass += shifted(source_by_mass, -dq, -dr, 0.0)

        return (
            incoming_mass,
            incoming_head_mass,
            incoming_px,
            incoming_py,
            incoming_bx_mass,
            incoming_by_mass,
        )


    def scale_release(
        self,
        factor: float | None = None,
        volume: float | None = None,
        keep_surface: bool = True,
    ) -> float:
        """Scale the initial debris thickness by `factor`, or to a target `volume` [m³].

        keep_surface=True keeps altitude + thickness unchanged (the release was cut
        out of the terrain, as in make_albano_like). Use False when the release sits
        on top of the terrain (converted Ravaflow data). Returns the factor applied.
        Must be called before the first step.
        """
        if self.steps_completed:
            raise RuntimeError("scale_release must be called before the first step")
        if (factor is None) == (volume is None):
            raise ValueError("give exactly one of factor or volume")

        current = self.total_volume()
        if volume is not None:
            if current <= 0:
                raise ValueError("no release thickness to scale")
            factor = volume / current
        assert factor is not None
        if not np.isfinite(factor) or factor < 0:
            raise ValueError("scale factor must be finite and non-negative")

        old = self.state.thickness
        # Match the archived release regardless of NumPy's scalar promotion
        # rules. Round the product to the solver precision only after scaling.
        new = np.multiply(old, factor, dtype=np.float64).astype(self._dtype, copy=False)
        if keep_surface:
            self.state.altitude = (self.state.altitude + old - new).astype(self._dtype)
        self.state.thickness = new
        return float(factor)


    def _record_impact(self) -> None:
        """Extend the maximum impact mask with the currently impacted cells."""
        if self.use_cpp and _cpp_record_impact is not None:
            _cpp_record_impact(
                self.state.thickness,
                self._max_impact_mask,
                IMPACT_THRESHOLD,
            )
            return
        np.logical_or(self._max_impact_mask, self.thickness > IMPACT_THRESHOLD, out=self._max_impact_mask)

    def _drain_outlets(self) -> None:
        indices = self._outlet_indices
        if not indices.size:
            return
        self.escaped_volume += float(self.thickness.flat[indices].sum(dtype=np.float64) * self.params.cell_area)
        for name in ("thickness", "kinetic_head", "momentum_x", "momentum_y", "barycentre_x", "barycentre_y"):
            getattr(self.state, name).flat[indices] = 0

    def step(self) -> None:
        """Advance one step, computing only on a window around the debris."""
        if self._active is not None:
            self._step_full()
            self._drain_outlets()
            cells = self.active_indices
            self._max_impact_mask.ravel()[cells] |= self.thickness.ravel()[cells] > IMPACT_THRESHOLD
            return
        full_state = self.state
        full_inside = self._inside
        full_inside_uc = self._inside_uc

        occupied = full_state.thickness > 0.0
        rows = np.flatnonzero(occupied.any(axis=1))

        if rows.size == 0:
            self._step_full()
            self._drain_outlets()
            self._record_impact()
            return

        cols = np.flatnonzero(occupied.any(axis=0))
        margin = 3                     # >= 2 is required; 3 leaves headroom
        r0 = max(int(rows[0]) - margin, 0)
        r1 = min(int(rows[-1]) + margin + 1, self.height)
        q0 = max(int(cols[0]) - margin, 0)
        q1 = min(int(cols[-1]) + margin + 1, self.width)

        # Window covers most of the grid: slicing would only add copies.
        if (r1 - r0) * (q1 - q0) > 0.6 * self.height * self.width:
            self._step_full()
            self._drain_outlets()
            self._record_impact()
            return

        window = (slice(r0, r1), slice(q0, q1))

        self.state = FlowState(
            **{name: value[window].copy() for name, value in vars(full_state).items()}
        )
        self._inside = full_inside[:, window[0], window[1]]
        self._inside_uc = np.ascontiguousarray(full_inside_uc[:, window[0], window[1]])

        try:
            self._step_full()
            for name, value in vars(self.state).items():
                getattr(full_state, name)[window] = value
        finally:
            self.state = full_state
            self._inside = full_inside
            self._inside_uc = full_inside_uc

        self._drain_outlets()
        np.logical_or(self._max_impact_mask[window], self.thickness[window] > IMPACT_THRESHOLD, out=self._max_impact_mask[window])

    def _step_full(self) -> None:
        """Advance the grid by one synchronous cellular-automaton step."""
        st = self.state
        p = self.params

        if self.use_cpp and _cpp_step_full is not None:
            water_level = 0.0 if self.water_level is None else float(self.water_level)
            mass_lost = _cpp_step_full(
                st.altitude,
                st.thickness,
                st.soil_depth,
                st.kinetic_head,
                st.momentum_x,
                st.momentum_y,
                st.barycentre_x,
                st.barycentre_y,
                self._inside_uc,
                self._cpp_pc,
                self._cpp_pt,
                self._cpp_rho,
                self._cpp_alpha_scale,
                self._cpp_pml,
                self._cpp_pwr,
                self._cpp_adh_air,
                self._cpp_pf_air,
                self._cpp_pmt_air,
                self._cpp_per_air,
                self._cpp_ptd_air,
                self._cpp_ped_air,
                self._cpp_shift_friction_air,
                self._cpp_adh_w,
                self._cpp_pf_w,
                self._cpp_pmt_w,
                self._cpp_per_w,
                self._cpp_ptd_w,
                self._cpp_ped_w,
                self._cpp_shift_friction_w,
                self._cpp_rho_water,
                water_level,
                1 if self.water_level is not None else 0,
                0 if self.cpp_threads is None else self.cpp_threads,
                p.limit_transfers,
                self._active,
            )
            if self._active is not None:
                self.active_indices = self._active.indices()
            self.mass_lost += float(mass_lost)
            self.time += p.pt
            self.steps_completed += 1
            self._assert_finite_state()
            return

        submerged, adh, pf, ptd, friction = self._mobilize_soil()

        a = st.altitude
        th = st.thickness
        kh = st.kinetic_head

        # Active set: cells with thickness above threshold or in neighborhood of active cells
        active_mask = th > (MIN_THICKNESS * 10.0)
        if np.any(active_mask):
            # Expand to include neighbors (1-ring)
            active_nb = neighbour_stack(active_mask.astype(float), fill_value=0.0)
            active_region = active_mask | (np.any(active_nb > 0.5, axis=0))
        else:
            active_region = np.zeros_like(th, dtype=bool)

        sub_nb = neighbour_stack(submerged.astype(float), fill_value=0.0) > 0.5
        a_nb = neighbour_stack(a, fill_value=np.inf)
        th_nb = neighbour_stack(th, fill_value=0.0)

        bed_surface = a + th
        neighbour_bed_surface = a_nb + th_nb

        # Phase 1
        correction = momentum_elevation_correction(
            thickness=th,
            momentum_x=st.momentum_x,
            momentum_y=st.momentum_y,
            kinetic_head=kh,
            barycentre_x=st.barycentre_x,
            barycentre_y=st.barycentre_y,
            params=p,
        )
        phase1_neighbour_heights = neighbour_bed_surface + correction

        allowed1 = self._inside & ((bed_surface[None, :, :] - phase1_neighbour_heights) > pf[None, :, :])
        if np.any(active_region):
            allowed1 = allowed1 & active_region[None, :, :]

        requested1 = minimization_algorithm(
            movable_mass=np.maximum(th - adh, 0.0),
            central_unmovable_height=a + adh + kh,
            neighbour_heights=phase1_neighbour_heights,
            allowed=allowed1,
        )

        phase1 = self._make_phase(
            requested=requested1,
            kinetic_head=kh,
            source_surface_for_shift=bed_surface,
            neighbour_surface_for_shift=neighbour_bed_surface,
            correction=correction,
            submerged=submerged,
            neighbour_submerged=sub_nb,
            friction=friction,
        )

        th_after1 = np.maximum(th - phase1.external.sum(axis=0), 0.0)

        bx1, by1, _ = _internal_barycentre(
            mass_before=th,
            barycentre_x=st.barycentre_x,
            barycentre_y=st.barycentre_y,
            requested=phase1.requested,
            external=phase1.external,
            internal_barycentre_x=phase1.internal_barycentre_x,
            internal_barycentre_y=phase1.internal_barycentre_y,
        )

        head1 = self._head_after_internal_flow(
            mass_before=th,
            mass_after=th_after1,
            kinetic_head=kh,
            phase=phase1,
            ptd=ptd,
            apply_turbulence=False,
        )

        px1, py1 = self._momentum_after_internal_flow(
            mass_before=th,
            momentum_x=st.momentum_x,
            momentum_y=st.momentum_y,
            phase=phase1,
        )

        # Phase 2: reconstruct the intermediate surface after Phase 1.
        phase1_inflow = np.zeros_like(th)

        for direction, (dq, dr) in enumerate(NEIGHBOUR_OFFSETS):
            phase1_inflow += shifted(
                phase1.received[direction],
                -dq,
                -dr,
                0.0,
            )

        surface_after1 = a + th_after1 + phase1_inflow

        neighbour_surface_after1 = neighbour_stack(
            surface_after1,
            fill_value=np.inf,
        )

        allowed2 = self._inside & ((surface_after1[None, :, :] - neighbour_surface_after1) > pf[None, :, :])
        if np.any(active_region):
            allowed2 = allowed2 & active_region[None, :, :]

        residual_mass_after1 = np.maximum(th - phase1.requested.sum(axis=0), 0.0)

        requested2 = minimization_algorithm(
            movable_mass=np.maximum(residual_mass_after1 - adh, 0.0),
            central_unmovable_height=a + adh + head1,
            neighbour_heights=neighbour_surface_after1,
            allowed=allowed2,
        )

        phase2 = self._make_phase(
            requested=requested2,
            kinetic_head=head1,
            source_surface_for_shift=surface_after1,
            neighbour_surface_for_shift=neighbour_surface_after1,
            submerged=submerged,
            neighbour_submerged=sub_nb,
            friction=friction,
            barycentre_x=bx1,
            barycentre_y=by1,
        )

        retained = np.maximum(th_after1 - phase2.external.sum(axis=0), 0.0)

        retained_head = self._head_after_internal_flow(
            mass_before=th_after1,
            mass_after=retained,
            kinetic_head=head1,
            phase=phase2,
            ptd=ptd,
            apply_turbulence=True,
        )

        px_retained, py_retained = self._momentum_after_internal_flow(
            mass_before=th_after1,
            momentum_x=px1,
            momentum_y=py1,
            phase=phase2,
            keep_stationary=False,
        )

        turbulence_momentum_scale = np.sqrt(np.maximum(1.0 - ptd, 0.0))
        px_retained *= turbulence_momentum_scale
        py_retained *= turbulence_momentum_scale

        (
            incoming_mass,
            incoming_head_mass,
            incoming_px,
            incoming_py,
            incoming_barycentre_x_mass,
            incoming_barycentre_y_mass,
        ) = self._inflows(phase1, phase2)

        new_thickness = retained + incoming_mass

        new_head = np.divide(
            retained * retained_head + incoming_head_mass,
            new_thickness,
            out=np.zeros_like(new_thickness),
            where=new_thickness > self._eps,
        )
        new_head = np.maximum(new_head, 0.0)

        new_px = px_retained + incoming_px
        new_py = py_retained + incoming_py

        bx2, by2, retained_barycentre_mass = _internal_barycentre(
            mass_before=th_after1,
            barycentre_x=bx1,
            barycentre_y=by1,
            requested=phase2.requested,
            external=phase2.external,
            internal_barycentre_x=phase2.internal_barycentre_x,
            internal_barycentre_y=phase2.internal_barycentre_y,
        )

        bary_x_sum = retained_barycentre_mass * bx2 + incoming_barycentre_x_mass
        bary_y_sum = retained_barycentre_mass * by2 + incoming_barycentre_y_mass

        new_bx = np.divide(
            bary_x_sum,
            new_thickness,
            out=np.zeros_like(new_thickness),
            where=new_thickness > self._eps,
        )
        new_by = np.divide(
            bary_y_sum,
            new_thickness,
            out=np.zeros_like(new_thickness),
            where=new_thickness > self._eps,
        )

        lost_depth = (phase1.external - phase1.received).sum() + (phase2.external - phase2.received).sum()
        self.mass_lost += float(lost_depth * p.cell_area)

        dead = new_thickness < MIN_THICKNESS

        st.thickness = np.where(dead, 0.0, np.maximum(new_thickness, 0.0))
        st.kinetic_head = np.where(dead, 0.0, new_head)
        st.momentum_x = np.where(dead, 0.0, new_px)
        st.momentum_y = np.where(dead, 0.0, new_py)
        st.barycentre_x = np.where(dead, 0.0, new_bx)
        st.barycentre_y = np.where(dead, 0.0, new_by)

        self.time += p.pt
        self.steps_completed += 1

        for name, value in vars(st).items():
            setattr(st, name, np.ascontiguousarray(value, dtype=self._dtype))
        self._assert_finite_state()

    def _head_after_internal_flow(
        self,
        mass_before: np.ndarray,
        mass_after: np.ndarray,
        kinetic_head: np.ndarray,
        phase: OutflowPhase,
        ptd: np.ndarray,
        apply_turbulence: bool,
    ) -> np.ndarray:
        """Energy-weight stationary and internal shifted material."""
        stationary = np.maximum(mass_before - phase.requested.sum(axis=0), 0.0)

        energy_proxy = stationary * np.maximum(kinetic_head, 0.0)

        for direction in range(6):
            energy_proxy += phase.internal[direction] * phase.shifted_kinetic_head[direction]

        result = np.divide(
            energy_proxy,
            mass_after,
            out=np.maximum(kinetic_head, 0.0).copy(),
            where=mass_after > self._eps,
        )

        if apply_turbulence:
            result *= 1.0 - ptd

        return np.maximum(result, 0.0)

    def _momentum_after_internal_flow(
        self,
        mass_before: np.ndarray,
        momentum_x: np.ndarray,
        momentum_y: np.ndarray,
        phase: OutflowPhase,
        keep_stationary: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compose retained momentum with directional internal-flow momentum.

        keep_stationary=False models the paper's phase 2: debris that cannot
        overcome obstacles hits and bounces, so its momentum disappears.
        """
        stationary = np.maximum(mass_before - phase.requested.sum(axis=0), 0.0)

        stationary_fraction = np.divide(
            stationary,
            mass_before,
            out=np.zeros_like(stationary),
            where=mass_before > self._eps,
        )

        if keep_stationary:
            px = momentum_x * stationary_fraction
            py = momentum_y * stationary_fraction
        else:
            px = np.zeros_like(momentum_x)
            py = np.zeros_like(momentum_y)

        for direction in range(6):
            speed = np.sqrt(
                2.0 * GRAVITY
                * np.maximum(phase.shifted_kinetic_head[direction], 0.0)
            )

            internal_momentum = (
                self.params.rho
                * self.params.cell_area
                * phase.internal[direction]
                * speed
            )

            # Do not create directional momentum when the cylinder
            # did not actually shift in this direction.
            moved = phase.travelled[direction] > self._eps
            internal_momentum = np.where(
                moved,
                internal_momentum,
                0.0,
            )

            px += internal_momentum * DIRECTION_X[direction]
            py += internal_momentum * DIRECTION_Y[direction]

        return px, py

    def run(self, steps: int, callback=None, progress: bool = True) -> None:
        """Run a number of transitions, optionally calling callback(model, i).

        When ``progress`` is true and ``tqdm`` is available, a progress bar is
        shown.  Pass ``progress=False`` to silence it (e.g. in tests).
        """
        if steps < 0:
            raise ValueError("steps must be non-negative")

        iterator = range(steps)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(range(steps), desc="steps", unit="step")
            except ImportError:
                pass

        for i in iterator:
            self.step()
            if callback is not None:
                callback(self, i)

    def _assert_finite_state(self) -> None:
        """Fail early if state substates contain invalid numerical values."""
        for name, value in vars(self.state).items():
            if self.active_indices is not None:
                value = value.ravel()[self.active_indices]
            if not np.all(np.isfinite(value)):
                raise FloatingPointError(f"Non-finite values in state substate {name}")

            if name in ("thickness", "soil_depth") and np.any(value < -self._eps):
                raise FloatingPointError("Negative thickness or soil depth detected")
