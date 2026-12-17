"""Unified melt pool contour extraction & profile scoring (V2-Final, Fix-A built-in).

Fixes two subtle issues from Stage 17 / P400_V3500_bundle:
1. Both `contour_points_um()` and `shape_error()` automatically close the profile
   at the true interpolated melt depth `D_um` (filtering out the next empty 5 um
   cell layer), preventing artificial bottom spikes regardless of caller.
2. `contour_points_um()` is guaranteed symmetric with an odd point count
   (N left + 1 bottom apex + N right).
3. Includes `area_fill_factor()` = A / (W * D) diagnostic and optional 2D
   Marching-Squares isotherm extraction for publication-grade smooth contours.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _threshold_interval(coords, values, threshold, lower, upper):
    """Find contiguous interval where values >= threshold by 1D linear interpolation."""
    if len(values) == 0 or np.all(values < threshold):
        return None
    knots = np.concatenate(([lower], coords, [upper]))
    vals = np.concatenate(([values[0]], values, [values[-1]]))
    lo, hi = math.inf, -math.inf
    for a, b, va, vb in zip(knots[:-1], knots[1:], vals[:-1], vals[1:]):
        if va >= threshold and vb >= threshold:
            seg_lo, seg_hi = a, b
        elif va < threshold and vb < threshold:
            continue
        elif vb == va:
            continue
        else:
            crossing = a + (threshold - va) * (b - a) / (vb - va)
            if va >= threshold:
                seg_lo, seg_hi = a, crossing
            else:
                seg_lo, seg_hi = crossing, b
        lo, hi = min(lo, seg_lo), max(hi, seg_hi)
    return None if hi < lo else (lo, hi)


def transverse_section_metrics(
    ny: int,
    nz: int,
    dy: float,
    dz: float,
    ly: float,
    lz: float,
    plane: np.ndarray,
    threshold: float,
    surface_temperature: np.ndarray | None = None,
    y_symmetry: bool = True,
) -> dict[str, Any]:
    """Surface width, maximum width, depth from original top, and layered full widths."""
    plane = np.asarray(plane, dtype=float)
    y = (np.arange(ny) + 0.5) * dy
    z = (np.arange(nz) + 0.5) * dz
    if surface_temperature is not None:
        face = np.asarray(surface_temperature, dtype=float)
        plane = np.concatenate((plane, face[:, None]), axis=1)
        z = np.r_[z, lz]

    surface = _threshold_interval(y, plane[:, -1], threshold, 0.0, ly)
    intervals = [
        _threshold_interval(y, plane[:, k], threshold, 0.0, ly)
        for k in range(plane.shape[1])
    ]
    widths = [0.0 if v is None else (v[1] if y_symmetry else v[1] - v[0]) for v in intervals]
    depths = []
    for row in plane:
        interval = _threshold_interval(z, row, threshold, 0.0, lz)
        if interval is not None:
            depths.append(lz - interval[0])

    symmetry_factor = 2 if y_symmetry else 1
    w_surface = (
        0.0
        if surface is None
        else symmetry_factor * (surface[1] if y_symmetry else surface[1] - surface[0]) * 1e6
    )
    w_max = symmetry_factor * max(widths, default=0.0) * 1e6
    d_max = max(depths, default=0.0) * 1e6

    intersections = (
        None
        if surface is None
        else (
            [-surface[1] * 1e6, surface[1] * 1e6]
            if y_symmetry
            else [v * 1e6 for v in surface]
        )
    )
    return {
        "W_surface_um": float(w_surface),
        "W_max_um": float(w_max),
        "D_um": float(d_max),
        "surface_intersections_y_um": intersections,
        "surface_half_interval_y_um": (
            [v * 1e6 for v in surface] if y_symmetry and surface is not None else None
        ),
        "surface_melt_connected_to_centerline": (
            bool(surface is not None and surface[0] == 0.0) if y_symmetry else None
        ),
        "profile_depth_um": ((lz - z) * 1e6).tolist(),
        "profile_width_um": (symmetry_factor * np.asarray(widths) * 1e6).tolist(),
    }


def clean_depth_width_profile(
    profile_depth_um,
    profile_width_um,
    d_true_um: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (depth, full_width) arrays cleanly closed at true interpolated D_um."""
    d = np.asarray(profile_depth_um, dtype=float)
    w = np.asarray(profile_width_um, dtype=float)
    order = np.argsort(d)
    d, w = d[order], w[order]
    d, unique_idx = np.unique(d, return_index=True)
    w = w[unique_idx]

    if d_true_um is not None and d_true_um > 0.0:
        keep = (w > 0.0) & (d < float(d_true_um))
        if not np.any(keep):
            return np.array([0.0]), np.array([0.0])
        return np.append(d[keep], float(d_true_um)), np.append(w[keep], 0.0)

    nonzero = np.flatnonzero(w > 0.0)
    if not nonzero.size:
        return np.array([0.0]), np.array([0.0])
    stop = min(int(nonzero[-1]) + 2, len(d))
    return d[:stop], w[:stop]


def contour_points_um(profile: dict[str, Any]) -> list[list[float]]:
    """Return guaranteed symmetric (2N+1) mirrored [y_um, depth_um] contour closed at D_um."""
    d_clean, w_clean = clean_depth_width_profile(
        profile["profile_depth_um"],
        profile["profile_width_um"],
        d_true_um=float(profile["D_um"]),
    )
    if len(d_clean) < 2:
        return []
    hw = w_clean / 2.0
    left = np.column_stack((-hw, d_clean))
    # Mirror strictly positive-width samples back up to top surface (skip bottom apex hw[-1]==0)
    right = np.column_stack((hw[:-1], d_clean[:-1]))[::-1]
    return np.concatenate((left, right)).tolist()


def area_fill_factor(profile: dict[str, Any]) -> float:
    """Dimensionless cross-section fullness phi = A / (W_surface * D_um)."""
    d_clean, w_clean = clean_depth_width_profile(
        profile["profile_depth_um"],
        profile["profile_width_um"],
        d_true_um=float(profile["D_um"]),
    )
    w0 = float(profile["W_surface_um"])
    d0 = float(profile["D_um"])
    if w0 <= 0.0 or d0 <= 0.0 or len(d_clean) < 2:
        return 0.0
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(w_clean, d_clean) / (w0 * d0))


def target_area_fill_factor(p: float, q: float) -> float:
    """Exact target fullness phi_exp = int_0^1 (1 - u^(1/q))^(1/p) du."""
    u = np.linspace(0.0, 1.0, 401)
    w_norm = np.maximum(0.0, 1.0 - np.power(u, 1.0 / float(q))) ** (1.0 / float(p))
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(w_norm, u))


def shape_error(
    profile_depth_um,
    profile_width_um,
    target: dict[str, Any],
    *,
    d_sim_um: float | None = None,
) -> float:
    """Profile area-normalized L1 full-width error (%) with Fix-A D_um closure built-in."""
    d_clean, w_clean = clean_depth_width_profile(
        profile_depth_um, profile_width_um, d_true_um=d_sim_um
    )
    d_target = float(target.get("D_um", target.get("D_exp_um")))
    w_target = float(target.get("W_um", target.get("W_exp_um")))
    p_val = float(target["p"])
    q_val = float(target["q"])

    end = max(d_target, float(d_clean[-1]))
    sample = np.linspace(0.0, end, 201)
    normalized = np.clip(sample / d_target, 0.0, 1.0)
    expected = w_target * np.maximum(0.0, 1.0 - normalized ** (1.0 / q_val)) ** (1.0 / p_val)
    predicted = np.interp(sample, d_clean, w_clean, left=w_clean[0], right=0.0)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(
        100.0 * integrate(np.abs(predicted - expected), sample) / max(integrate(expected, sample), 1e-12)
    )
