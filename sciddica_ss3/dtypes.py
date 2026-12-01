"""Dtype/backend helpers for SCIDDICA-SS3."""

from __future__ import annotations

import os

import numpy as np

EPS64 = 1.0e-9
EPS32 = np.float32(1e-12)


def compute_dtype(use_float32: bool) -> np.dtype:
    return np.dtype(np.float32) if use_float32 else np.dtype(np.float64)


def compute_eps(dtype) -> float:
    dt = np.dtype(dtype)
    if dt == np.float32:
        return float(EPS32)
    return float(EPS64)


def as_compute_array(arr, dtype, copy: bool = False) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == dtype and not copy:
        return arr
    return np.asarray(arr, dtype=dtype).copy() if copy else np.asarray(arr, dtype=dtype)


def resolve_numba_flag(value, env=None) -> bool:
    if value is not None:
        return bool(value)
    if env is None:
        env = os.environ
    raw = env.get("SCIDDICA_USE_NUMBA")
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _cpp_available() -> bool:
    try:
        import sciddica_ss3_cpp

        return getattr(sciddica_ss3_cpp, "ABI_VERSION", 0) >= 4
    except ImportError:
        return False


def resolve_cpp_flag(value, env=None) -> bool:
    if value is not None:
        if value and not _cpp_available():
            raise ImportError("C++ backend unavailable or outdated (requires ABI >=4); rebuild sciddica_ss3_cpp")
        return bool(value)
    if env is None:
        env = os.environ
    raw = env.get("SCIDDICA_USE_CPP")
    if raw is not None:
        requested = str(raw).strip().lower() in {"1", "true", "yes", "on"}
        if requested and not _cpp_available():
            raise ImportError("SCIDDICA_USE_CPP requires an available C++ backend with ABI >=4")
        return requested
    return False


def _cuda_available() -> bool:
    try:
        from .cuda_backend import is_available

        return bool(is_available())
    except Exception:
        return False


def resolve_backend(backend: str | None = None, *, use_cpp: bool | None = None, env=None) -> str:
    if env is None:
        env = os.environ
    if backend is not None:
        b = str(backend).strip().lower()
        if b not in {"cpu", "cuda"}:
            raise ValueError("backend must be 'cpu' or 'cuda'")
        return b
    raw = env.get("SCIDDICA_BACKEND")
    if raw is not None and str(raw).strip():
        b = str(raw).strip().lower()
        if b not in {"cpu", "cuda"}:
            raise ValueError("SCIDDICA_BACKEND must be 'cpu' or 'cuda'")
        return b
    # Explicit use_cpp does not imply CUDA; CPU remains default.
    return "cpu"


def resolve_dtype(dtype=None, *, use_float32: bool | None = None) -> np.dtype:
    if dtype is not None and use_float32 is not None:
        dt = np.dtype(dtype)
        requested = compute_dtype(bool(use_float32))
        if dt != requested:
            raise ValueError("dtype and use_float32 conflict")
    if dtype is not None:
        dt = np.dtype(dtype)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64")
        return dt
    return compute_dtype(bool(use_float32))


def cuda_available() -> bool:
    return _cuda_available()
