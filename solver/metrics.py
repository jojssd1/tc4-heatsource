"""
Melt pool envelope metrics extraction matching phase3_solver.py exactly.
"""
from __future__ import annotations
import math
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
    ny: int, nz: int, dy: float, dz: float, ly: float, lz: float,
    plane: np.ndarray,
    threshold: float,
    surface_temperature: np.ndarray | None = None,
    y_symmetry: bool = True
) -> dict:
    """
    Surface intersection width, largest width, and depth from original top.
    Matches transverse_section_metrics from phase3_solver.py bit-for-bit.
    """
    plane = np.asarray(plane, dtype=float)
    y = (np.arange(ny) + 0.5) * dy
    z = (np.arange(nz) + 0.5) * dz
    if surface_temperature is not None:
        face = np.asarray(surface_temperature, dtype=float)
        plane = np.concatenate((plane, face[:, None]), axis=1)
        z = np.r_[z, lz]

    surface = _threshold_interval(y, plane[:, -1], threshold, 0.0, ly)
    intervals = [_threshold_interval(y, plane[:, k], threshold, 0.0, ly)
                 for k in range(plane.shape[1])]
    widths = [0.0 if v is None else (v[1] if y_symmetry else v[1] - v[0]) for v in intervals]
    depths = []
    for row in plane:
        interval = _threshold_interval(z, row, threshold, 0.0, lz)
        if interval is not None:
            depths.append(lz - interval[0])

    symmetry_factor = 2 if y_symmetry else 1
    w_surface = 0.0 if surface is None else symmetry_factor * (surface[1] if y_symmetry else surface[1] - surface[0]) * 1e6
    w_max = symmetry_factor * max(widths, default=0.0) * 1e6
    d_max = max(depths, default=0.0) * 1e6

    intersections = (None if surface is None else
                     ([-surface[1] * 1e6, surface[1] * 1e6] if y_symmetry else
                      [v * 1e6 for v in surface]))

    return {
        "W_surface_um": float(w_surface),
        "W_max_um": float(w_max),
        "D_um": float(d_max),
        "surface_intersections_y_um": intersections,
        "surface_half_interval_y_um": [v * 1e6 for v in surface] if y_symmetry and surface is not None else None,
        "surface_melt_connected_to_centerline": bool(surface is not None and surface[0] == 0.0) if y_symmetry else None,
        "profile_depth_um": ((lz - z) * 1e6).tolist(),
        "profile_width_um": (symmetry_factor * np.asarray(widths) * 1e6).tolist()
    }
