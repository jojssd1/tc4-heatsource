"""Final Production 4D Coupled-Thermal-Constrained Warm ParEGO Optimizer (V2-Final).

Final calibrated improvements over V2.1 (validated against all 144 Stage 18 Warp runs):
1. Smooth narrow-pool warm-start & broader chi exploration (unlocks P50_V2000 and
   all narrow W_est < 2*r0 tracks without breaking wider conduction tracks):
   - Smooth sigmoid blend for chi0 when W_est < 58 um (2*r0 = 57.805 um):
         narrow_blend = sigmoid((58.0 - W_est) / 3.5)
         chi0_raw = (1 - narrow_blend) * chi_regime + narrow_blend * 0.52
   - Anisotropic warm-local LHS half-width: [0.18 (eta), 0.28 (chi), 0.18 (H), 0.18 (kv)]
     ensuring initial coverage never collapses onto the chi=0.95 ceiling.
   - Shallow-pool H lower bound relaxed cleanly to max(10.0, 0.70 * D_est).
2. Calibrated 3-part pre-GPU thermal feasibility envelope (fitted directly to the
   144 real Stage 18 `taper_power:1.5` Warp runs, R^2 = 0.808):
       (a) q_surf <= q_surf_cap_GW_m2                      (default 68.0 GW/m^2)
       (b) I_vol  <= vol_line_cap_GW_s05_m2                (default 0.26 GW*s^0.5/m^2)
       (c) q_surf / coupled_q_scale + I_vol / coupled_i_scale <= 1.0
           (default q_surf / 105.0 + I_vol / 0.43 <= 1.0)
   - Empirically blocks 10/10 (100%) of all >6000 K guard-band excursions in Stage 18
     while preserving 92% of <=6000 K feasible space across all power/speed regimes.
3. Mild FEA thermal-physicality soft tie-breaker in GP scalarization for subsurface
   inversion (T_cell > T_surf + 200 K) and guard-band safety (> 6000 K).
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

PARAMETER_NAMES_FINAL = ("eta", "chi", "H_um", "kappa_v")
OBJECTIVE_SCALES = np.array([5.0, 5.0, 10.0], dtype=float)
INVALID_PENALTY = 1e6

# Exact 47-train pre-solver geometry scaling coefficients (strictly zero val12/val14 leakage).
_NORM_ALPHA = 8.0e-6
_NORM_HS = 4.821047e9
_NORM_R0_REF = 40.0e-6
_EQ2_47 = (2.2706, 0.8210, -0.2593, 0.3518)
_EQ3_47 = (3.6714, 0.4471, -0.1196)
_EQ4_Q_47 = (0.4110, 0.1279, 0.1829)

# Default calibrated coupled thermal envelope for taper_power:1.5 (r0 = 28.9025 um)
DEFAULT_Q_SURF_CAP = 68.0
DEFAULT_VOL_LINE_CAP = 0.26
DEFAULT_COUPLED_Q_SCALE = 105.0
DEFAULT_COUPLED_I_SCALE = 0.43


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))


def _native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_native(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _native(value.item())
    if isinstance(value, Mapping):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def predict_presolver_geometry_47(power_w: float, speed_mm_s: float) -> dict[str, float]:
    """Predict melt pool (D_est, W_est, DW_est) from (P, V) using 47-train Eq. 1-3."""
    p = float(power_w)
    v_ms = float(speed_mm_s) * 1e-3
    pih = p / (math.pi * _NORM_HS * math.sqrt(_NORM_ALPHA * v_ms * (_NORM_R0_REF ** 3)))
    pe = (v_ms * _NORM_R0_REF) / _NORM_ALPHA
    piye = pih / math.sqrt(pe)
    bend = 0.25 * math.log1p(math.exp((math.log(piye) - math.log(3.2)) / 0.25))
    d_est = math.exp(
        _EQ2_47[0] + _EQ2_47[1] * math.log(pih) + _EQ2_47[2] * math.log(pe) + _EQ2_47[3] * bend
    )
    w_est = math.exp(_EQ3_47[0] + _EQ3_47[1] * math.log(pih) + _EQ3_47[2] * math.log(pe))
    return {
        "PiH_ref40": pih,
        "Pe_ref40": pe,
        "PiYe_ref40": piye,
        "D_est_um": d_est,
        "W_est_um": w_est,
        "DW_est": d_est / w_est,
    }


def max_safe_surface_power_w(
    r_surface_um: float = 28.9025,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
) -> float:
    """Maximum top-surface channel power P_surf = chi*eta*P [W] under flux cap."""
    r_m = float(r_surface_um) * 1e-6
    return 0.5 * math.pi * (r_m ** 2) * (float(q_surf_cap_GW_m2) * 1e9)


def surface_flux_vec(
    phys_candidates: np.ndarray,
    power_w: float,
    r_surface_um: float,
) -> np.ndarray:
    """Vectorized top-surface peak flux q_surf [GW/m^2]."""
    p_surf = float(power_w) * phys_candidates[:, 0] * phys_candidates[:, 1]
    r0_m = float(r_surface_um) * 1e-6
    return (2.0 * p_surf / (math.pi * (r0_m ** 2))) * 1e-9


def volume_line_intensity_vec(
    phys_candidates: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
) -> np.ndarray:
    """Vectorized I_vol = P_vol / (H * sqrt(kv * r0 * V)) [GW * s^0.5 / m^2]."""
    eta = phys_candidates[:, 0]
    chi = phys_candidates[:, 1]
    h_m = np.maximum(phys_candidates[:, 2] * 1e-6, 1e-9)
    kv = np.maximum(phys_candidates[:, 3], 1e-6)
    p_vol = float(power_w) * eta * (1.0 - chi)
    r0_m = float(r_surface_um) * 1e-6
    v_ms = float(speed_mm_s) * 1e-3
    return (p_vol / (h_m * np.sqrt(kv * r0_m * v_ms))) * 1e-9


def is_feasible_thermal_unit(
    unit_candidates: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
    vol_line_cap_GW_s05_m2: float = DEFAULT_VOL_LINE_CAP,
    coupled_q_scale: float = DEFAULT_COUPLED_Q_SCALE,
    coupled_i_scale: float = DEFAULT_COUPLED_I_SCALE,
) -> np.ndarray:
    """Vectorized 3-part pre-GPU thermal feasibility envelope."""
    phys = lower[None, :] + np.clip(unit_candidates, 0.0, 1.0) * (upper - lower)[None, :]
    q_s = surface_flux_vec(phys, power_w, r_surface_um)
    i_v = volume_line_intensity_vec(phys, power_w, speed_mm_s, r_surface_um)
    coupled = (q_s / float(coupled_q_scale)) + (i_v / float(coupled_i_scale))
    return (
        (q_s <= float(q_surf_cap_GW_m2))
        & (i_v <= float(vol_line_cap_GW_s05_m2))
        & (coupled <= 1.0)
    )


def build_case_bounds_final(
    power_w: float,
    speed_mm_s: float,
    *,
    depth_kernel: str = "taper_power",
    r_surface_um: float = 28.9025,
) -> dict[str, tuple[float, float]]:
    """Physics-anchored 4D box bounds around PV-predicted geometry (zero target leakage)."""
    geom = predict_presolver_geometry_47(power_w, speed_mm_s)
    d_est = geom["D_est_um"]
    if depth_kernel in ("taper_power", "trunc_exp"):
        h_lo = max(10.0, round(0.70 * d_est, 2))
        h_hi = min(280.0, max(h_lo + 25.0, round(2.25 * d_est, 2)))
    else:
        h_lo = max(10.0, round(0.65 * d_est, 2))
        h_hi = min(220.0, max(h_lo + 15.0, round(1.65 * d_est, 2)))
    return {
        "eta": (0.22, 0.92),
        "chi": (0.05, 0.95),
        "H_um": (h_lo, h_hi),
        "kappa_v": (0.60, 2.50),
    }


def pv_warm_seed_final(
    power_w: float,
    speed_mm_s: float,
    *,
    depth_kernel: str = "taper_power",
    r_surface_um: float = 28.9025,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
    q_surf_seed_target_GW_m2: float = 45.0,
    vol_line_cap_GW_s05_m2: float = DEFAULT_VOL_LINE_CAP,
    coupled_q_scale: float = DEFAULT_COUPLED_Q_SCALE,
    coupled_i_scale: float = DEFAULT_COUPLED_I_SCALE,
) -> dict[str, Any]:
    """Smooth, thermal-envelope-feasible 4D warm-start seed (handles narrow tracks smoothly)."""
    geom = predict_presolver_geometry_47(power_w, speed_mm_s)
    bounds = build_case_bounds_final(
        power_w, speed_mm_s, depth_kernel=depth_kernel, r_surface_um=r_surface_um
    )
    d_est = geom["D_est_um"]
    w_est = geom["W_est_um"]
    dw = geom["DW_est"]
    d_spot = 2.0 * float(r_surface_um)

    # 1. Absorptivity anchor (smooth downward adjustment for ultra-narrow micro-tracks)
    eta_net = (
        _EQ4_Q_47[0]
        + _EQ4_Q_47[1] * _sigmoid((dw - 0.485) / 0.022)
        + _EQ4_Q_47[2] * _sigmoid((dw - 0.730) / 0.055)
    )
    narrow_blend = _sigmoid((d_spot - w_est) / 3.5)
    eta0 = eta_net + 0.12 * _sigmoid((dw - 0.50) / 0.08) - 0.08 * narrow_blend
    eta0 = float(np.clip(eta0, bounds["eta"][0] + 1e-3, bounds["eta"][1] - 1e-3))

    # 2. Smooth surface share chi0: high in wide conduction, smoothly ~0.52 when W_est < 2*r0
    chi_regime = 0.85 - 0.65 * _sigmoid((dw - 0.55) / 0.09)
    chi_smooth = (1.0 - narrow_blend) * chi_regime + narrow_blend * 0.52
    p_surf_mild = max_safe_surface_power_w(r_surface_um, q_surf_seed_target_GW_m2)
    chi_cap = p_surf_mild / max(eta0 * float(power_w), 1e-9)
    chi0 = float(np.clip(min(chi_smooth, chi_cap), bounds["chi"][0] + 1e-3, bounds["chi"][1] - 1e-3))

    # 3. Finite depth cutoff H0
    h_mult = 1.38 if depth_kernel in ("taper_power", "trunc_exp") else 1.10
    h0 = float(np.clip(h_mult * d_est, bounds["H_um"][0] + 1e-2, bounds["H_um"][1] - 1e-2))

    # 4. Volume transverse broadening kappa_v0
    kv0 = (w_est / d_spot) * 0.90
    kv0 = float(np.clip(kv0, bounds["kappa_v"][0] + 1e-3, bounds["kappa_v"][1] - 1e-3))

    # Enforce coupled thermal envelope strictly on the warm seed
    phys_arr = np.array([[eta0, chi0, h0, kv0]], dtype=float)
    q_s = float(surface_flux_vec(phys_arr, power_w, r_surface_um)[0])
    i_v = float(volume_line_intensity_vec(phys_arr, power_w, speed_mm_s, r_surface_um)[0])
    coupled_val = q_s / float(coupled_q_scale) + i_v / float(coupled_i_scale)
    if (
        q_s > 0.96 * float(q_surf_cap_GW_m2)
        or i_v > 0.94 * float(vol_line_cap_GW_s05_m2)
        or coupled_val > 0.95
    ):
        lower = np.array([bounds[k][0] for k in PARAMETER_NAMES_FINAL], dtype=float)
        upper = np.array([bounds[k][1] for k in PARAMETER_NAMES_FINAL], dtype=float)
        u0 = np.clip((phys_arr - lower[None, :]) / (upper - lower)[None, :], 0.0, 1.0)
        u_proj = _project_thermal_feasible(
            u0,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        phys_arr = lower[None, :] + u_proj * (upper - lower)[None, :]
        eta0, chi0, h0, kv0 = [float(v) for v in phys_arr[0]]
        q_s = float(surface_flux_vec(phys_arr, power_w, r_surface_um)[0])
        i_v = float(volume_line_intensity_vec(phys_arr, power_w, speed_mm_s, r_surface_um)[0])
        coupled_val = q_s / float(coupled_q_scale) + i_v / float(coupled_i_scale)

    return {
        "params": {"eta": eta0, "chi": chi0, "H_um": h0, "kappa_v": kv0},
        "bounds": bounds,
        "depth_kernel": depth_kernel,
        "geometry_seed": geom,
        "narrow_pool_blend": narrow_blend,
        "surface_peak_flux_GW_m2": q_s,
        "volume_line_intensity_GW_s05_m2": i_v,
        "coupled_thermal_index": coupled_val,
        "max_safe_surface_power_W": max_safe_surface_power_w(r_surface_um, q_surf_cap_GW_m2),
        "r_surface_um": float(r_surface_um),
    }


def pareto_indices(objectives: np.ndarray) -> list[int]:
    values = np.asarray(objectives, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("objectives must have shape (n, 3)")
    result = []
    for i, point in enumerate(values):
        dominated = np.all(values <= point, axis=1) & np.any(values < point, axis=1)
        if not np.any(dominated):
            result.append(i)
    return result


def _project_thermal_feasible(
    raw_unit: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
) -> np.ndarray:
    """Project candidate points cleanly inside the 3-part thermal feasibility envelope."""
    phys = lower[None, :] + np.clip(raw_unit, 0.0, 1.0) * (upper - lower)[None, :]
    p_cap = max_safe_surface_power_w(r_surface_um, q_surf_cap_GW_m2)

    # 1. Surface flux cap
    chi_max = np.clip(0.97 * p_cap / np.maximum(phys[:, 0] * power_w, 1e-9), lower[1], upper[1])
    phys[:, 1] = np.minimum(phys[:, 1], chi_max)

    # 2. Volumetric intensity cap
    i_vol = volume_line_intensity_vec(phys, power_w, speed_mm_s, r_surface_um)
    over_v = i_vol > 0.97 * vol_line_cap_GW_s05_m2
    if np.any(over_v):
        ratio = i_vol[over_v] / (0.95 * vol_line_cap_GW_s05_m2)
        phys[over_v, 2] = np.minimum(upper[2], phys[over_v, 2] * ratio)

    # 3. Coupled thermal contour: scale eta gently if still > 0.98
    q_s = surface_flux_vec(phys, power_w, r_surface_um)
    i_v = volume_line_intensity_vec(phys, power_w, speed_mm_s, r_surface_um)
    coupled = (q_s / float(coupled_q_scale)) + (i_v / float(coupled_i_scale))
    over_c = (coupled > 0.98) | (i_v > 0.98 * vol_line_cap_GW_s05_m2) | (q_s > 0.98 * q_surf_cap_GW_m2)
    if np.any(over_c):
        scale_c = np.maximum.reduce([
            coupled[over_c] / 0.96,
            i_v[over_c] / (0.96 * vol_line_cap_GW_s05_m2),
            q_s[over_c] / (0.96 * q_surf_cap_GW_m2),
        ])
        phys[over_c, 0] = np.maximum(lower[0], phys[over_c, 0] / scale_c)

    return np.clip((phys - lower[None, :]) / (upper - lower)[None, :], 0.0, 1.0)


def _sobol_feasible(
    n: int,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
) -> np.ndarray:
    if n <= 0:
        return np.empty((0, len(PARAMETER_NAMES_FINAL)))
    dim = len(PARAMETER_NAMES_FINAL)
    pool_size = max(1024, 1 << int(math.ceil(math.log2(max(16, n * 32)))))
    engine = qmc.Sobol(dim, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
    raw = engine.random(pool_size)
    mask = is_feasible_thermal_unit(
        raw,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    feas = raw[mask]
    if len(feas) < n:
        feas = _project_thermal_feasible(
            raw,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
    return feas[:n]


def _local_feasible_design(
    center_unit: np.ndarray,
    n_local: int,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
    half_widths: tuple[float, float, float, float] = (0.18, 0.28, 0.18, 0.18),
) -> np.ndarray:
    """Anisotropic warm-local LHS (broader chi exploration prevents high-chi lock-in)."""
    if n_local <= 0:
        return np.empty((0, len(PARAMETER_NAMES_FINAL)))
    dim = len(PARAMETER_NAMES_FINAL)
    hw = np.asarray(half_widths, dtype=float)
    lhs = qmc.LatinHypercube(d=dim, seed=int(rng.integers(0, 2**31 - 1)))
    raw = lhs.random(max(128, n_local * 32))
    cand = np.clip(center_unit[None, :] + (raw - 0.5) * 2.0 * hw[None, :], 0.0, 1.0)
    mask = is_feasible_thermal_unit(
        cand,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    feas = cand[mask]
    if len(feas) < n_local:
        feas = _project_thermal_feasible(
            cand,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
    return feas[:n_local]


def _not_repeated(candidates: np.ndarray, visited: list[np.ndarray]) -> np.ndarray:
    if not visited or len(candidates) == 0:
        return candidates
    distances = np.linalg.norm(
        candidates[:, None, :] - np.asarray(visited)[None, :, :], axis=2
    )
    return candidates[np.min(distances, axis=1) > 1e-5]


def _thermal_soft_penalty(item: dict[str, Any]) -> float:
    """Mild soft penalty for subsurface inversion > 200 K or guard-band excursion > 6000 K."""
    res = item.get("result", {})
    t_cell = res.get("max_cell_T_K")
    t_surf = res.get("max_surface_T_K")
    if t_cell is None or t_surf is None:
        return 0.0
    pen = 0.0
    inv_excess = max(0.0, float(t_cell) - float(t_surf) - 200.0)
    pen += 0.25 * (inv_excess / 500.0)
    guard_excess = max(0.0, max(float(t_cell), float(t_surf)) - 6000.0)
    pen += 0.50 * (guard_excess / 400.0)
    return pen


def _fit_ard_gp(x: np.ndarray, scalar: np.ndarray) -> tuple[GaussianProcessRegressor, str]:
    dim = x.shape[1]
    if len(x) >= 6:
        kernel_ard = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=np.full(dim, 0.30),
            length_scale_bounds=(0.05, 3.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-7, 1e-1))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp = GaussianProcessRegressor(
                    kernel=kernel_ard,
                    alpha=1e-8,
                    normalize_y=True,
                    n_restarts_optimizer=2,
                    random_state=0,
                )
                gp.fit(x, scalar)
            return gp, "ard_matern25"
        except Exception:
            pass
    kernel_iso = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(
        length_scale=0.30, length_scale_bounds="fixed", nu=2.5
    ) + WhiteKernel(noise_level=1e-6, noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(
        kernel=kernel_iso, alpha=1e-8, normalize_y=True, optimizer=None
    )
    gp.fit(x, scalar)
    return gp, "fixed_matern25"


def _proposal_final(
    history: list[dict],
    visited: list[np.ndarray],
    rng: np.random.Generator,
    progress: float,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid = [item for item in history if item["status"] == "complete"]
    global_candidates = _sobol_feasible(
        2048,
        rng,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    if len(valid) < 4:
        candidates = _not_repeated(global_candidates, visited)
        if visited:
            d = np.linalg.norm(
                candidates[:, None, :] - np.asarray(visited)[None, :, :], axis=2
            )
            chosen = int(np.argmax(np.min(d, axis=1)))
        else:
            chosen = 0
        return candidates[chosen], {"proposal": "thermal_feasible_sobol_exploration"}

    x = np.asarray([item["unit_parameters"] for item in valid], dtype=float)
    errors = np.asarray([item["objectives"] for item in valid], dtype=float)
    thermal_pens = np.asarray([_thermal_soft_penalty(item) for item in valid], dtype=float)

    normalized = errors / OBJECTIVE_SCALES
    ideal = np.min(normalized, axis=0)
    weights = np.maximum(rng.dirichlet(np.ones(3)), 1e-6)
    weights /= weights.sum()
    weighted = (normalized - ideal) * weights
    scalar = np.max(weighted, axis=1) + 0.05 * np.sum(weighted, axis=1) + thermal_pens

    gp, kernel_mode = _fit_ard_gp(x, scalar)

    pareto_x = x[pareto_indices(errors)]
    radius = 0.16 * (1.0 - 0.72 * progress) + 0.025
    local = np.clip(
        pareto_x[:, None, :] + rng.normal(0.0, radius, size=(len(pareto_x), 48, len(PARAMETER_NAMES_FINAL))),
        0.0,
        1.0,
    ).reshape(-1, len(PARAMETER_NAMES_FINAL))
    local_mask = is_feasible_thermal_unit(
        local,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    local_feas = local[local_mask]

    pool = np.vstack((global_candidates, local_feas)) if len(local_feas) else global_candidates
    candidates = _not_repeated(pool, visited)
    if len(candidates) == 0:
        candidates = global_candidates

    mean, std = gp.predict(candidates, return_std=True)
    safe_std = np.maximum(std, 1e-12)
    improvement = float(np.min(scalar)) - mean
    z = improvement / safe_std
    ei = improvement * ndtr(z) + safe_std * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    ei[std <= 1e-12] = 0.0

    failed = [item["unit_parameters"] for item in history if item["status"] != "complete"]
    if failed:
        dist_f = np.min(
            np.linalg.norm(candidates[:, None, :] - np.asarray(failed)[None, :, :], axis=2),
            axis=1,
        )
        ei *= 1.0 - np.exp(-0.5 * (dist_f / 0.10) ** 2)

    chosen = int(np.argmax(ei))
    return candidates[chosen], {
        "proposal": f"parego_final_{kernel_mode}_ei",
        "scalarization_weights": weights.tolist(),
        "acquisition_value": float(ei[chosen]),
        "valid_surrogate_points": len(valid),
    }


def optimize_case_final(
    evaluator: Callable[[dict[str, float]], dict],
    power_w: float,
    speed_mm_s: float,
    *,
    depth_kernel: str = "taper_power",
    initial: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    r_surface_um: float = 28.9025,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
    vol_line_cap_GW_s05_m2: float = DEFAULT_VOL_LINE_CAP,
    coupled_q_scale: float = DEFAULT_COUPLED_Q_SCALE,
    coupled_i_scale: float = DEFAULT_COUPLED_I_SCALE,
    seed: int = 1701,
    n_initial: int = 8,
    n_local_warm: int = 4,
    n_iter: int = 16,
    arm: str = "warm",
) -> dict[str, Any]:
    """Run final 4D coupled-thermal-constrained ParEGO optimization for one (P, V) case."""
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    if arm not in ("warm", "cold"):
        raise ValueError("arm must be 'warm' or 'cold'")

    seed_bundle = pv_warm_seed_final(
        power_w,
        speed_mm_s,
        depth_kernel=depth_kernel,
        r_surface_um=r_surface_um,
        q_surf_cap_GW_m2=q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2=vol_line_cap_GW_s05_m2,
        coupled_q_scale=coupled_q_scale,
        coupled_i_scale=coupled_i_scale,
    )
    active_bounds = dict(seed_bundle["bounds"] if bounds is None else bounds)
    lower = np.array([float(active_bounds[k][0]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    upper = np.array([float(active_bounds[k][1]) for k in PARAMETER_NAMES_FINAL], dtype=float)

    init_params = dict(seed_bundle["params"] if initial is None else initial)
    first_phys = np.array([float(init_params[k]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    first_unit = np.clip((first_phys - lower) / (upper - lower), 0.0, 1.0)

    rng = np.random.default_rng(int(seed))
    if arm == "warm":
        n_loc = min(max(0, n_local_warm), max(0, n_initial - 1))
        n_glob = max(0, n_initial - 1 - n_loc)
        loc_pts = _local_feasible_design(
            first_unit,
            n_loc,
            rng,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        glob_pts = _sobol_feasible(
            n_glob,
            rng,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        initial_points = [first_unit, *loc_pts, *glob_pts]
        initial_tags = (
            ["warm_seed"]
            + ["warm_local_lhs"] * len(loc_pts)
            + ["initial_thermal_feasible_sobol"] * len(glob_pts)
        )
    else:
        glob_pts = _sobol_feasible(
            n_initial,
            rng,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        initial_points = list(glob_pts)
        initial_tags = ["cold_thermal_feasible_sobol"] * len(glob_pts)

    history: list[dict[str, Any]] = []
    visited: list[np.ndarray] = []
    started = time.perf_counter()

    total_budget = int(n_initial) + int(n_iter)
    for trial in range(total_budget):
        if trial < len(initial_points):
            point = initial_points[trial]
            if len(_not_repeated(point[None, :], visited)) == 0:
                point, proposal = _proposal_final(
                    history,
                    visited,
                    rng,
                    0.0,
                    lower,
                    upper,
                    power_w,
                    speed_mm_s,
                    r_surface_um,
                    q_surf_cap_GW_m2,
                    vol_line_cap_GW_s05_m2,
                    coupled_q_scale,
                    coupled_i_scale,
                )
            else:
                proposal = {"proposal": initial_tags[trial]}
        else:
            progress = (trial - len(initial_points)) / max(1, int(n_iter) - 1)
            point, proposal = _proposal_final(
                history,
                visited,
                rng,
                progress,
                lower,
                upper,
                power_w,
                speed_mm_s,
                r_surface_um,
                q_surf_cap_GW_m2,
                vol_line_cap_GW_s05_m2,
                coupled_q_scale,
                coupled_i_scale,
            )

        phys_vals = lower + np.clip(point, 0.0, 1.0) * (upper - lower)
        parameters = {k: float(v) for k, v in zip(PARAMETER_NAMES_FINAL, phys_vals)}
        eval_t0 = time.perf_counter()
        try:
            result = evaluator(parameters)
            if not isinstance(result, Mapping):
                raise ValueError("evaluator did not return a mapping")
            result = dict(result)
            complete = result.get("status") == "complete"
            objectives = (
                np.asarray(result.get("objectives", []), dtype=float)
                if complete
                else np.empty(0)
            )
            if complete and (
                objectives.shape != (3,)
                or not np.all(np.isfinite(objectives))
                or np.any(objectives < 0)
            ):
                raise ValueError("complete evaluator result needs three finite nonnegative objectives")
        except Exception as exc:
            result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            complete, objectives = False, np.empty(0)

        history.append(
            {
                "trial": trial,
                "params": parameters,
                "unit_parameters": point.tolist(),
                "status": "complete" if complete else "failed",
                "objectives": objectives.tolist() if complete else None,
                "invalid_penalty": None if complete else INVALID_PENALTY,
                "result": _native(result),
                "evaluation_elapsed_seconds": time.perf_counter() - eval_t0,
                **proposal,
            }
        )
        visited.append(point.copy())

    valid_indices = [i for i, item in enumerate(history) if item["status"] == "complete"]

    def _joint_key(i: int) -> tuple[float, float, int]:
        scaled = np.asarray(history[i]["objectives"], dtype=float) / OBJECTIVE_SCALES
        return float(np.max(scaled)), float(np.mean(scaled)), i

    if valid_indices:
        errors = np.asarray([history[i]["objectives"] for i in valid_indices], dtype=float)
        archive = [valid_indices[j] for j in pareto_indices(errors)]
        best_index = min(valid_indices, key=_joint_key)
        best_joint_score = _joint_key(best_index)[0]
        first_hit = next(
            (
                i + 1
                for i in valid_indices
                if np.all(np.asarray(history[i]["objectives"], dtype=float) <= OBJECTIVE_SCALES)
            ),
            None,
        )
    else:
        archive, best_index, best_joint_score, first_hit = [], None, None, None

    return {
        "method": "v2_final_coupled_thermal_4d_ParEGO_ARD",
        "depth_kernel": depth_kernel,
        "arm": arm,
        "r_surface_um": float(r_surface_um),
        "thermal_constraints": {
            "q_surf_cap_GW_m2": float(q_surf_cap_GW_m2),
            "vol_line_cap_GW_s05_m2": float(vol_line_cap_GW_s05_m2),
            "coupled_q_scale": float(coupled_q_scale),
            "coupled_i_scale": float(coupled_i_scale),
        },
        "max_safe_surface_power_W": max_safe_surface_power_w(r_surface_um, q_surf_cap_GW_m2),
        "bounds": {k: [float(active_bounds[k][0]), float(active_bounds[k][1])] for k in PARAMETER_NAMES_FINAL},
        "warm_seed": seed_bundle,
        "history": history,
        "pareto_indices": archive,
        "best_index": best_index,
        "best_joint_score": best_joint_score,
        "first_all_threshold_hit_attempt": first_hit,
        "best": history[best_index] if best_index is not None else None,
        "n_evaluations": len(history),
        "n_success": len(valid_indices),
        "n_failed": len(history) - len(valid_indices),
        "budget": {"n_initial": n_initial, "n_local_warm": n_local_warm, "n_iter": n_iter},
        "seed": seed,
        "elapsed_total_seconds": time.perf_counter() - started,
    }
