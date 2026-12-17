"""Composite Forward-GP Bayesian Optimizer for Single-Track Calibration (V2-Final).

Replaces black-box scalar ParEGO with 8 smooth ARD Matern-2.5 GPs modeling
physical forward observables:
    (logW, logD, r25, r50, r75, r90, T_c, T_s)
and evaluates exact vectorized Monte-Carlo Expected Improvement (MC-EI) on the
strict triple-gate composite score:
    S(x) = max(|eW|/5%, |eD|/5%, errProf_6slice/10%) + 0.05*mean + thermal_pen
strictly inside the 3-part pre-GPU thermal feasibility envelope.

Option 2 protocol: Calibration enforces strict 5%/5%/10% targets with sharp
early stopping (S <= 0.85 after n_initial=8, or S <= 0.98 after trial 12,
primary budget 16 with automatic extension up to 24 if S > 1.0).
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from pilot_optimizer_final import (
    DEFAULT_COUPLED_I_SCALE,
    DEFAULT_COUPLED_Q_SCALE,
    DEFAULT_Q_SURF_CAP,
    DEFAULT_VOL_LINE_CAP,
    INVALID_PENALTY,
    OBJECTIVE_SCALES,
    PARAMETER_NAMES_FINAL,
    _local_feasible_design,
    _native,
    _not_repeated,
    _sobol_feasible,
    _thermal_soft_penalty,
    is_feasible_thermal_unit,
    pareto_indices,
    pv_warm_seed_final,
)

_INTEGRATE = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _fit_forward_gp(x: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    dim = x.shape[1]
    if len(x) >= 6:
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=np.full(dim, 0.35),
            length_scale_bounds=(0.06, 4.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-7, 5e-2))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-8,
                    normalize_y=True,
                    n_restarts_optimizer=1,
                    random_state=0,
                )
                gp.fit(x, y)
            return gp
        except Exception:
            pass
    kernel_iso = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(
        length_scale=0.35, length_scale_bounds="fixed", nu=2.5
    ) + WhiteKernel(noise_level=1e-6, noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(kernel=kernel_iso, alpha=1e-8, normalize_y=True, optimizer=None)
    gp.fit(x, y)
    return gp


def _vectorized_6slice_profile_err_pct(
    W: np.ndarray,
    D: np.ndarray,
    r25: np.ndarray,
    r50: np.ndarray,
    r75: np.ndarray,
    r90: np.ndarray,
    w_exp: float,
    d_exp: float,
    p_exp: float,
    q_exp: float,
) -> np.ndarray:
    """Vectorized 6-slice L1 contour error (%) for arrays of shape (N, S)."""
    # Fixed integration grid [0, 1.30 * d_exp] (33 quadrature nodes)
    s_max = 1.30 * float(d_exp)
    s = np.linspace(0.0, s_max, 33)
    wt = np.full(len(s), s_max / (len(s) - 1), dtype=float)
    wt[0] *= 0.5
    wt[-1] *= 0.5

    u_e = np.clip(s / float(d_exp), 0.0, 1.0)
    exp_w = float(w_exp) * np.power(
        np.maximum(0.0, 1.0 - np.power(u_e, 1.0 / float(q_exp))),
        1.0 / float(p_exp),
    )  # (K,)
    area_exp = max(float(np.dot(exp_w, wt)), 1e-12)

    # Broadcast to (N, S, K)
    u = s[None, None, :] / np.maximum(D[:, :, None], 1.0)
    r25_e = r25[:, :, None]
    r50_e = r50[:, :, None]
    r75_e = r75[:, :, None]
    r90_e = r90[:, :, None]

    r_pred = np.zeros_like(u)
    m1 = u <= 0.25
    m2 = (u > 0.25) & (u <= 0.50)
    m3 = (u > 0.50) & (u <= 0.75)
    m4 = (u > 0.75) & (u <= 0.90)
    m5 = (u > 0.90) & (u < 1.00)

    r_pred = np.where(m1, 1.0 + (r25_e - 1.0) * (u / 0.25), r_pred)
    r_pred = np.where(m2, r25_e + (r50_e - r25_e) * ((u - 0.25) / 0.25), r_pred)
    r_pred = np.where(m3, r50_e + (r75_e - r50_e) * ((u - 0.50) / 0.25), r_pred)
    r_pred = np.where(m4, r75_e + (r90_e - r75_e) * ((u - 0.75) / 0.15), r_pred)
    r_pred = np.where(m5, r90_e * (1.0 - (u - 0.90) / 0.10), r_pred)

    pred_w = W[:, :, None] * r_pred
    l1_area = np.tensordot(np.abs(pred_w - exp_w[None, None, :]), wt, axes=([2], [0]))
    return 100.0 * l1_area / area_exp


def _propose_composite_forward(
    history: list[dict[str, Any]],
    visited: list[np.ndarray],
    target_row: dict[str, Any],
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
    n_mc: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid = [item for item in history if item["status"] == "complete" and item.get("forward_observables")]
    global_cands = _sobol_feasible(
        1024, rng, lower, upper, power_w, speed_mm_s, r_surface_um,
        q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
    )
    if len(valid) < 4:
        cands = _not_repeated(global_cands, visited)
        if visited and len(cands):
            d = np.linalg.norm(cands[:, None, :] - np.asarray(visited)[None, :, :], axis=2)
            idx = int(np.argmax(np.min(d, axis=1)))
        else:
            idx = 0
            cands = global_cands
        return cands[idx], {"proposal": "composite_initial_sobol"}

    x = np.asarray([item["unit_parameters"] for item in valid], dtype=float)
    obs = [item["forward_observables"] for item in valid]
    w_arr = np.array([float(o["W"]) for o in obs], dtype=float)
    d_arr = np.array([float(o["D"]) for o in obs], dtype=float)
    y_map = {
        "logW": np.log(np.maximum(w_arr, 1.0)),
        "logD": np.log(np.maximum(d_arr, 1.0)),
        "r25": np.clip(np.array([float(o["w25"]) for o in obs]) / np.maximum(w_arr, 1.0), 0.0, 1.15),
        "r50": np.clip(np.array([float(o["w50"]) for o in obs]) / np.maximum(w_arr, 1.0), 0.0, 1.15),
        "r75": np.clip(np.array([float(o["w75"]) for o in obs]) / np.maximum(w_arr, 1.0), 0.0, 1.15),
        "r90": np.clip(np.array([float(o["w90"]) for o in obs]) / np.maximum(w_arr, 1.0), 0.0, 1.15),
        "T_c": np.array([float(o["T_c"]) for o in obs], dtype=float),
        "T_s": np.array([float(o["T_s"]) for o in obs], dtype=float),
    }
    gps = {k: _fit_forward_gp(x, y) for k, y in y_map.items()}

    # Compute incumbent best composite scalar score
    inc_scores = []
    for item in valid:
        sc = np.asarray(item["objectives"], dtype=float) / OBJECTIVE_SCALES
        inc_scores.append(float(np.max(sc) + 0.05 * np.mean(sc) + _thermal_soft_penalty(item)))
    best_inc = float(min(inc_scores))
    best_order = np.argsort(inc_scores)
    top_x = x[best_order[: min(3, len(x))]]

    # Build local trust-region candidates around top-3 points + global Sobol
    radius = 0.14 * (1.0 - 0.72 * progress) + 0.020
    local = np.clip(
        top_x[:, None, :] + rng.normal(0.0, radius, size=(len(top_x), 96, len(PARAMETER_NAMES_FINAL))),
        0.0,
        1.0,
    ).reshape(-1, len(PARAMETER_NAMES_FINAL))
    local_mask = is_feasible_thermal_unit(
        local, lower, upper, power_w, speed_mm_s, r_surface_um,
        q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
    )
    pool = np.vstack((global_cands, local[local_mask])) if np.any(local_mask) else global_cands
    cands = _not_repeated(pool, visited)
    if len(cands) == 0:
        cands = global_cands

    # Posterior predictions across candidate pool
    mu_lW, sd_lW = gps["logW"].predict(cands, return_std=True)
    mu_lD, sd_lD = gps["logD"].predict(cands, return_std=True)
    mu_r25 = np.clip(gps["r25"].predict(cands), 0.0, 1.10)
    mu_r50, sd_r50 = gps["r50"].predict(cands, return_std=True)
    mu_r75, sd_r75 = gps["r75"].predict(cands, return_std=True)
    mu_r90 = np.clip(gps["r90"].predict(cands), 0.0, 1.05)
    mu_tc = gps["T_c"].predict(cands)
    mu_ts = gps["T_s"].predict(cands)

    # Vectorized MC sampling (N_cands, n_mc)
    z_W = rng.standard_normal((len(cands), n_mc))
    z_D = rng.standard_normal((len(cands), n_mc))
    z_50 = rng.standard_normal((len(cands), n_mc))
    z_75 = rng.standard_normal((len(cands), n_mc))

    W_s = np.exp(np.clip(mu_lW[:, None] + sd_lW[:, None] * z_W, 1.0, 6.5))
    D_s = np.exp(np.clip(mu_lD[:, None] + sd_lD[:, None] * z_D, 1.0, 6.5))
    r25_s = np.broadcast_to(mu_r25[:, None], W_s.shape)
    r50_s = np.clip(mu_r50[:, None] + sd_r50[:, None] * z_50, 0.20, 1.05)
    r75_s = np.clip(mu_r75[:, None] + sd_r75[:, None] * z_75, 0.10, 1.00)
    r90_s = np.broadcast_to(mu_r90[:, None], W_s.shape)

    w_exp = float(target_row["W_um"])
    d_exp = float(target_row["D_um"])
    p_exp = float(target_row["p"])
    q_exp = float(target_row["q"])

    ew_s = np.abs(W_s / w_exp - 1.0) * 100.0 / 5.0
    ed_s = np.abs(D_s / d_exp - 1.0) * 100.0 / 5.0
    ep_s = _vectorized_6slice_profile_err_pct(W_s, D_s, r25_s, r50_s, r75_s, r90_s, w_exp, d_exp, p_exp, q_exp) / 10.0

    t_pen = (
        0.25 * np.maximum(0.0, mu_tc - mu_ts - 200.0) / 500.0
        + 0.50 * np.maximum(0.0, np.maximum(mu_tc, mu_ts) - 6000.0) / 400.0
    )
    comp_s = np.maximum.reduce([ew_s, ed_s, ep_s]) + 0.05 * (ew_s + ed_s + ep_s) / 3.0 + t_pen[:, None]

    # MC Expected Improvement (with tiny tie-breaker on negative expected score)
    mc_ei = np.mean(np.maximum(0.0, best_inc - comp_s), axis=1)
    if float(np.max(mc_ei)) <= 1e-10:
        # Pure exploitation fallback if posterior already saturates below incumbent
        chosen = int(np.argmin(np.mean(comp_s, axis=1)))
        acq_val = float(-np.mean(comp_s[chosen]))
    else:
        failed = [item["unit_parameters"] for item in history if item["status"] != "complete"]
        if failed:
            dist_f = np.min(
                np.linalg.norm(cands[:, None, :] - np.asarray(failed)[None, :, :], axis=2),
                axis=1,
            )
            mc_ei *= 1.0 - np.exp(-0.5 * (dist_f / 0.10) ** 2)
        chosen = int(np.argmax(mc_ei))
        acq_val = float(mc_ei[chosen])

    return cands[chosen], {
        "proposal": "composite_forward_gp_mcei",
        "acquisition_value": acq_val,
        "valid_surrogate_points": len(valid),
    }


def calibrate_case_composite_forward(
    evaluator: Callable[[dict[str, float]], dict[str, Any]],
    target_row: dict[str, Any],
    *,
    r_surface_um: float = 28.9025,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
    vol_line_cap_GW_s05_m2: float = DEFAULT_VOL_LINE_CAP,
    coupled_q_scale: float = DEFAULT_COUPLED_Q_SCALE,
    coupled_i_scale: float = DEFAULT_COUPLED_I_SCALE,
    seed: int = 2101,
    n_initial: int = 8,
    n_local_warm: int = 4,
    primary_budget: int = 16,
    max_budget: int = 24,
    early_stop_strict: float = 0.85,
    early_stop_after12: float = 0.98,
    existing_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run strict 5%/5%/10% Composite Forward-GP calibration with adaptive 16->24 budget."""
    power_w = float(target_row["P_W"])
    speed_mm_s = float(target_row["V_mm_s"])

    seed_bundle = pv_warm_seed_final(
        power_w,
        speed_mm_s,
        depth_kernel="taper_power",
        r_surface_um=r_surface_um,
        q_surf_cap_GW_m2=q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2=vol_line_cap_GW_s05_m2,
        coupled_q_scale=coupled_q_scale,
        coupled_i_scale=coupled_i_scale,
    )
    active_bounds = dict(seed_bundle["bounds"])
    lower = np.array([float(active_bounds[k][0]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    upper = np.array([float(active_bounds[k][1]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    first_phys = np.array([float(seed_bundle["params"][k]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    first_unit = np.clip((first_phys - lower) / (upper - lower), 0.0, 1.0)

    rng = np.random.default_rng(int(seed))
    n_loc = min(max(0, n_local_warm), max(0, n_initial - 1))
    n_glob = max(0, n_initial - 1 - n_loc)
    loc_pts = _local_feasible_design(
        first_unit, n_loc, rng, lower, upper, power_w, speed_mm_s, r_surface_um,
        q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
    )
    glob_pts = _sobol_feasible(
        n_glob, rng, lower, upper, power_w, speed_mm_s, r_surface_um,
        q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
    )
    initial_points = [first_unit, *loc_pts, *glob_pts]
    initial_tags = (
        ["warm_seed"]
        + ["warm_local_lhs"] * len(loc_pts)
        + ["initial_thermal_feasible_sobol"] * len(glob_pts)
    )

    history: list[dict[str, Any]] = list(existing_history) if existing_history else []
    visited: list[np.ndarray] = [np.asarray(h["unit_parameters"], dtype=float) for h in history]
    started = time.perf_counter()

    def _current_best_safe() -> tuple[int | None, float]:
        val_idx = [i for i, h in enumerate(history) if h["status"] == "complete"]
        if not val_idx:
            return None, math.inf
        def _k(i: int) -> tuple[int, float, float, int]:
            res = history[i].get("result", {})
            unsafe = 1 if (res.get("over_6000K") or float(res.get("inversion_K", 0.0)) > 200.0) else 0
            sc = np.asarray(history[i]["objectives"], dtype=float) / OBJECTIVE_SCALES
            return unsafe, float(np.max(sc)), float(np.mean(sc)), i
        bi = min(val_idx, key=_k)
        sc_b = np.asarray(history[bi]["objectives"], dtype=float) / OBJECTIVE_SCALES
        return bi, float(np.max(sc_b))

    stopped_reason = "budget_exhausted"
    for trial in range(len(history), int(max_budget)):
        bi, bs = _current_best_safe()
        if bi is not None:
            res_b = history[bi].get("result", {})
            is_safe = (not res_b.get("over_6000K", False)) and (float(res_b.get("inversion_K", 0.0)) <= 200.0)
            if is_safe and trial >= n_initial and bs <= early_stop_strict:
                stopped_reason = f"early_stop_S<={early_stop_strict}"
                break
            if is_safe and trial >= 12 and bs <= early_stop_after12:
                stopped_reason = f"early_stop_after12_S<={early_stop_after12}"
                break
            if is_safe and trial >= primary_budget and bs <= 1.0:
                stopped_reason = "primary_budget_passed"
                break

        if trial < len(initial_points):
            point = initial_points[trial]
            if len(_not_repeated(point[None, :], visited)) == 0:
                point, proposal = _propose_composite_forward(
                    history, visited, target_row, rng, 0.0, lower, upper, power_w, speed_mm_s,
                    r_surface_um, q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
                )
            else:
                proposal = {"proposal": initial_tags[trial]}
        else:
            progress = (trial - len(initial_points)) / max(1, int(max_budget) - len(initial_points) - 1)
            point, proposal = _propose_composite_forward(
                history, visited, target_row, rng, progress, lower, upper, power_w, speed_mm_s,
                r_surface_um, q_surf_cap_GW_m2, vol_line_cap_GW_s05_m2, coupled_q_scale, coupled_i_scale,
            )

        phys_vals = lower + np.clip(point, 0.0, 1.0) * (upper - lower)
        parameters = {k: float(v) for k, v in zip(PARAMETER_NAMES_FINAL, phys_vals)}
        eval_t0 = time.perf_counter()
        try:
            result = dict(evaluator(parameters))
            complete = result.get("status") == "complete"
            objectives = np.asarray(result.get("objectives", []), dtype=float) if complete else np.empty(0)
            fwd_obs = result.get("forward_observables") if complete else None
        except Exception as exc:
            result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            complete, objectives, fwd_obs = False, np.empty(0), None

        history.append({
            "trial": trial,
            "params": parameters,
            "unit_parameters": point.tolist(),
            "status": "complete" if complete else "failed",
            "objectives": objectives.tolist() if complete else None,
            "forward_observables": _native(fwd_obs) if fwd_obs is not None else None,
            "invalid_penalty": None if complete else INVALID_PENALTY,
            "result": _native(result),
            "evaluation_elapsed_seconds": time.perf_counter() - eval_t0,
            **proposal,
        })
        visited.append(point.copy())

    valid_indices = [i for i, h in enumerate(history) if h["status"] == "complete"]
    best_idx, best_score = _current_best_safe()
    first_hit = next(
        (
            i + 1
            for i in valid_indices
            if np.all(np.asarray(history[i]["objectives"], dtype=float) <= OBJECTIVE_SCALES)
        ),
        None,
    )
    archive = (
        [valid_indices[j] for j in pareto_indices(np.asarray([history[i]["objectives"] for i in valid_indices]))]
        if valid_indices
        else []
    )

    return {
        "method": "v2_final_composite_forward_gp_clean73",
        "case_id": target_row["case_id"],
        "stopped_reason": stopped_reason,
        "bounds": {k: [float(active_bounds[k][0]), float(active_bounds[k][1])] for k in PARAMETER_NAMES_FINAL},
        "warm_seed": seed_bundle,
        "history": history,
        "pareto_indices": archive,
        "best_index": best_idx,
        "best_joint_score": best_score if best_idx is not None else None,
        "first_all_threshold_hit_attempt": first_hit,
        "best": history[best_idx] if best_idx is not None else None,
        "n_evaluations": len(history),
        "n_success": len(valid_indices),
        "n_failed": len(history) - len(valid_indices),
        "elapsed_total_seconds": time.perf_counter() - started,
    }
