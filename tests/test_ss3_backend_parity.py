"""Backend parity test: C++ vs NumPy reference (no Numba, no CUDA)."""

import numpy as np
import pytest

# Skip if C++ extension not available
pytest.importorskip("sciddica_ss3_cpp")

from sciddica_ss3 import SciddicaSS3, ModelParameters, MediumParameters


def _make_identical_models(
    altitude: np.ndarray,
    thickness: np.ndarray,
    soil_depth: np.ndarray,
    params: ModelParameters,
    water_level: float | None = None,
) -> tuple[SciddicaSS3, SciddicaSS3]:
    """Build C++ and NumPy reference models from identical arrays/params."""
    cpp_model = SciddicaSS3(
        altitude=altitude.copy(),
        thickness=thickness.copy(),
        soil_depth=soil_depth.copy(),
        params=params,
        water_level=water_level,
        use_float32=False,
        use_numba=False,
        use_cpp=True,
    )
    ref_model = SciddicaSS3(
        altitude=altitude.copy(),
        thickness=thickness.copy(),
        soil_depth=soil_depth.copy(),
        params=params,
        water_level=water_level,
        use_float32=False,
        use_numba=False,
        use_cpp=False,
    )
    return cpp_model, ref_model


def _assert_states_close(
    cpp: SciddicaSS3,
    ref: SciddicaSS3,
    rtol: float,
    atol: float,
    step: int | None = None,
) -> None:
    """Assert all state substates are close between backends."""
    state_names = [
        "altitude",
        "thickness",
        "soil_depth",
        "kinetic_head",
        "momentum_x",
        "momentum_y",
        "barycentre_x",
        "barycentre_y",
    ]
    for name in state_names:
        cpp_val = getattr(cpp.state, name)
        ref_val = getattr(ref.state, name)
        np.testing.assert_allclose(
            cpp_val,
            ref_val,
            rtol=rtol,
            atol=atol,
            err_msg=f"{name} diverged at step {step}",
        )
    # Also check aggregate metrics
    np.testing.assert_allclose(
        cpp.total_volume(),
        ref.total_volume(),
        rtol=rtol,
        atol=atol,
        err_msg=f"total_volume diverged at step {step}",
    )
    np.testing.assert_allclose(
        cpp.mass_lost,
        ref.mass_lost,
        rtol=rtol,
        atol=atol,
        err_msg=f"mass_lost diverged at step {step}",
    )


class TestBackendParity:
    """Parity between C++ and pure-NumPy reference."""

    @pytest.fixture
    def params(self) -> ModelParameters:
        """Fixed parameters for deterministic testing."""
        return ModelParameters(
            pc=10.0,
            pt=2.0,
            rho=2000.0,
            alpha_scale=0.5,
            pml=0.25,
            pwr=0.10,
            rho_water=1000.0,
            air=MediumParameters(
                adh=0.02,
                pf=0.05,
                pmt=2.0,
                per=0.05,
                ptd=0.50,
                ped=0.30,
                shift_friction=0.05,
            ),
            water=MediumParameters(
                adh=0.02,
                pf=0.05,
                pmt=2.0,
                per=0.02,
                ptd=0.70,
                ped=0.30,
                shift_friction=0.10,
            ),
        )

    @pytest.fixture
    def grid_32x32(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic 32x32 grid (below OMP_GATE 64x64).
        
        Tilted plane altitude + Gaussian release blob + soil depth 0.5.
        """
        H, W = 32, 32
        q = np.arange(W, dtype=float)
        r = np.arange(H, dtype=float)
        Q, R = np.meshgrid(q, r)
        
        # Tilted plane altitude
        altitude = 100.0 - 0.5 * Q + 0.3 * R
        
        # Gaussian release blob at center
        cx, cy = W / 2.0, H / 2.0
        dist2 = (Q - cx) ** 2 + (R - cy) ** 2
        thickness = 2.0 * np.exp(-dist2 / 18.0)
        
        # Uniform soil depth
        soil_depth = 0.5 * np.ones_like(altitude)
        
        return altitude, thickness, soil_depth

    def test_dry_1_step(self, params, grid_32x32):
        """Dry run (water_level=None): 1 step parity at rtol=1e-9, atol=1e-9."""
        altitude, thickness, soil_depth = grid_32x32
        cpp, ref = _make_identical_models(altitude, thickness, soil_depth, params, water_level=None)
        
        cpp.step()
        ref.step()
        
        _assert_states_close(cpp, ref, rtol=1e-9, atol=1e-9, step=1)

    def test_dry_30_steps(self, params, grid_32x32):
        """Dry run: 30 steps parity at rtol=1e-7, atol=1e-8."""
        altitude, thickness, soil_depth = grid_32x32
        cpp, ref = _make_identical_models(altitude, thickness, soil_depth, params, water_level=None)
        
        for step in range(1, 31):
            cpp.step()
            ref.step()
        
        _assert_states_close(cpp, ref, rtol=1e-7, atol=1e-8, step=30)

    def test_submerged_1_step(self, params, grid_32x32):
        """Submerged run (water_level=95.0): 1 step parity."""
        altitude, thickness, soil_depth = grid_32x32
        water_level = 95.0  # Floods part of the grid
        cpp, ref = _make_identical_models(altitude, thickness, soil_depth, params, water_level=water_level)
        
        cpp.step()
        ref.step()
        
        _assert_states_close(cpp, ref, rtol=1e-9, atol=1e-9, step=1)

    def test_submerged_30_steps(self, params, grid_32x32):
        """Submerged run: 30 steps parity."""
        altitude, thickness, soil_depth = grid_32x32
        water_level = 95.0
        cpp, ref = _make_identical_models(altitude, thickness, soil_depth, params, water_level=water_level)
        
        for step in range(1, 31):
            cpp.step()
            ref.step()
        
        _assert_states_close(cpp, ref, rtol=1e-7, atol=1e-8, step=30)

    def test_numba_vs_numpy_sanity(self, params, grid_32x32):
        """Sanity check: Numba vs NumPy should match (expected to pass)."""
        altitude, thickness, soil_depth = grid_32x32
        pytest.importorskip("numba")
        numba_model = SciddicaSS3(
            altitude=altitude.copy(),
            thickness=thickness.copy(),
            soil_depth=soil_depth.copy(),
            params=params,
            water_level=None,
            use_float32=False,
            use_numba=True,
            use_cpp=False,
        )
        numpy_model = SciddicaSS3(
            altitude=altitude.copy(),
            thickness=thickness.copy(),
            soil_depth=soil_depth.copy(),
            params=params,
            water_level=None,
            use_float32=False,
            use_numba=False,
            use_cpp=False,
        )
        
        for step in range(1, 31):
            numba_model.step()
            numpy_model.step()
        
        _assert_states_close(numba_model, numpy_model, rtol=1e-7, atol=1e-8, step=30)


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-q"])