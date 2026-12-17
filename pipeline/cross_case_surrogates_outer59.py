"""Stage 22 Cross-Case Surrogate Models & Evaporation-Ridge Alignment (Train-47 Only).

Implements four directly comparable zero-GPU-iteration parameter predictors
(P_W, V_mm_s) -> (eta, chi, H_um, kappa_v), trained STRICTLY on Stage 21
inner_train_47 calibration archives (zero val12 / val14 leakage):

  M0_indep_4gp       : 4 independent ARD Matern-2.5 GPs on raw 47 optima.
  M1_coupled_4gp     : Evaporation-coupled GP predicting eta_eff = eta*(1 - c*chi)
                       on raw 47 optima, analytically recovering eta.
  M2_ridge_aligned_gp: Uses 526+ Stage 21 trajectory evaluations to train a 6D
                       Global Forward Physics Surrogate, aligns all 47 training
                       cases along their individual eta-chi evaporation ridge
                       toward the smooth macro manifold (with thermal safety
                       T <= 5850 K and inversion <= 150 K), then fits the
                       evaporation-coupled GP.
  M3_fwd6d_zeroshot  : (V2 GP-Guided Zero-Shot Inversion) Trains 4 smooth 2D
                       geometry-prior GPs strictly on inner_train_47 experimental
                       targets: (log P, log V) -> (log W, log D, r50, r75), then
                       inverts the 6D Global Forward Physics Surrogate on CPU
                       (~0.1 s/case) to simultaneously match (W, D, r50, r75)
                       with M2 evaporation-ridge regularization & thermal guards.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from contour_metrics_final import clean_depth_width_profile
from pilot_optimizer_final import (
    DEFAULT_COUPLED_I_SCALE,
    DEFAULT_COUPLED_Q_SCALE,
    DEFAULT_Q_SURF_CAP,
    DEFAULT_VOL_LINE_CAP,
    PARAMETER_NAMES_FINAL,
    _project_thermal_feasible,
    build_case_bounds_final,
    is_feasible_thermal_unit,
    predict_presolver_geometry_47,
    surface_flux_vec,
    volume_line_intensity_vec,
)

DEFAULT_EVAP_COUPLING_C = 0.45
FWD6D_TARGETS = ("logW", "logD", "r25", "r50", "r75", "r90", "T_c", "T_s")



def compute_dimless_coords(p_w: np.ndarray, v_mms: np.ndarray) -> np.ndarray:
    """Exact dimensionless physics coordinates (log PiH, log Pe) for axis-aligned ARD GPs."""
    p = np.maximum(np.asarray(p_w, dtype=float), 1.0)
    v_ms = np.maximum(np.asarray(v_mms, dtype=float), 10.0) * 1e-3
    alpha = 8.0e-6
    h_s = 4.821047e9
    r0_ref = 40.0e-6
    pih = p / (math.pi * h_s * np.sqrt(alpha * v_ms * (r0_ref ** 3)))
    pe = (v_ms * r0_ref) / alpha
    return np.column_stack([np.log(pih), np.log(pe)])


def load_multi_archive_training_data(
    archive_dirs: list[str | Path],
    allowed_ids: set[str],
    targets_by_id: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge multiple calibration directories (e.g., Train-47 + Val-12 -> Outer Train-59).

    Enforces a strict data-leakage firewall: raises ValueError if ANY case outside
    `allowed_ids` appears, or if fewer than `len(allowed_ids)` optima are assembled.
    """
    optima_by_id: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple] = set()
    trajectory_rows: list[dict[str, Any]] = []

    for adir in archive_dirs:
        sdir = Path(adir).resolve()
        sum_csv = sdir / "calibration_summary.csv"
        if not sum_csv.exists():
            raise FileNotFoundError(f"Missing calibration_summary.csv in {sdir}")
        with sum_csv.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cid = r["case_id"].strip()
                if cid not in allowed_ids:
                    raise ValueError(f"Data leakage firewall triggered in {sum_csv}: '{cid}' not in allowed_ids!")
                tgt = targets_by_id[cid]
                optima_by_id[cid] = {
                    "case_id": cid,
                    "P_W": float(r["P_W"]),
                    "V_mm_s": float(r["V_mm_s"]),
                    "W_target_um": float(tgt["W_um"]),
                    "D_target_um": float(tgt["D_um"]),
                    "p_target": float(tgt["p"]),
                    "q_target": float(tgt["q"]),
                    "eta": float(r["eta"]),
                    "chi": float(r["chi"]),
                    "H_um": float(r["H_um"]),
                    "kappa_v": float(r["kappa_v"]),
                    "best_joint_score": float(r["best_joint_score"]),
                    "T_cell_K": float(r["T_cell_K"]),
                    "T_surf_K": float(r["T_surf_K"]),
                    "inversion_K": float(r["inversion_K"]),
                }

        json_dirs = [
            sdir / "cases",
            sdir / "budget24" / "cases",
            sdir / "budget16_original" / "cases",
        ]
        for jdir in json_dirs:
            if not jdir.exists():
                continue
            for jpath in sorted(jdir.glob("*.json")):
                data = json.loads(jpath.read_text(encoding="utf-8"))
                for h in data.get("history", []):
                    if h.get("status") != "complete":
                        continue
                    res = h.get("result", {})
                    cid = str(res.get("case_id", "")).strip()
                    if cid not in allowed_ids:
                        raise ValueError(f"Data leakage firewall triggered in {jpath}: '{cid}' not in allowed_ids!")
                    prm = h["params"]
                    key = (
                        cid,
                        round(float(prm["eta"]), 6),
                        round(float(prm["chi"]), 6),
                        round(float(prm["H_um"]), 4),
                        round(float(prm["kappa_v"]), 5),
                    )
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)

                    w_pred = float(res["W_pred_um"])
                    d_pred = float(res["D_pred_um"])
                    if w_pred <= 1.0 or d_pred <= 1.0:
                        continue
                    fwd = h.get("forward_observables")
                    if fwd is not None and all(k in fwd for k in ("w25", "w50", "w75", "w90")):
                        w25, w50, w75, w90 = float(fwd["w25"]), float(fwd["w50"]), float(fwd["w75"]), float(fwd["w90"])
                    elif "profile" in res and res["profile"] is not None:
                        dc, wc = clean_depth_width_profile(
                            res["profile"]["profile_depth_um"],
                            res["profile"]["profile_width_um"],
                            d_true_um=d_pred,
                        )
                        w25 = float(np.interp(0.25 * d_pred, dc, wc))
                        w50 = float(np.interp(0.50 * d_pred, dc, wc))
                        w75 = float(np.interp(0.75 * d_pred, dc, wc))
                        w90 = float(np.interp(0.90 * d_pred, dc, wc))
                    else:
                        continue

                    tgt = targets_by_id[cid]
                    trajectory_rows.append(
                        {
                            "case_id": cid,
                            "P_W": float(tgt["P_W"]),
                            "V_mm_s": float(tgt["V_mm_s"]),
                            "eta": float(prm["eta"]),
                            "chi": float(prm["chi"]),
                            "H_um": float(prm["H_um"]),
                            "kappa_v": float(prm["kappa_v"]),
                            "W_pred_um": w_pred,
                            "D_pred_um": d_pred,
                            "r25": float(np.clip(w25 / w_pred, 0.0, 1.15)),
                            "r50": float(np.clip(w50 / w_pred, 0.0, 1.15)),
                            "r75": float(np.clip(w75 / w_pred, 0.0, 1.15)),
                            "r90": float(np.clip(w90 / w_pred, 0.0, 1.15)),
                            "T_cell_K": float(res["max_cell_T_K"]),
                            "T_surf_K": float(res["max_surface_T_K"]),
                        }
                    )

    missing = allowed_ids - set(optima_by_id.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} required calibrated cases: {sorted(missing)}")

    # Preserve deterministic sorted ordering by (P_W, V_mm_s)
    optima_rows = sorted(optima_by_id.values(), key=lambda r: (r["P_W"], r["V_mm_s"], r["case_id"]))
    return optima_rows, trajectory_rows


def _logit(p: np.ndarray | float, eps: float = 0.02) -> np.ndarray | float:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _inv_logit(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))


def _fit_2d_gp(
    x_scaled: np.ndarray,
    y: np.ndarray,
    *,
    smooth_trend: bool = False,
) -> GaussianProcessRegressor:
    """Fit 2D ARD Matern-2.5 GP on standardized (log P, log V)."""
    if smooth_trend:
        # Regularized macro trend: longer length-scales & higher nugget to ignore local ridge jumps
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=[1.8, 1.8],
            length_scale_bounds=(0.75, 12.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=0.25, noise_level_bounds=(0.05, 4.0))
    else:
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=[1.0, 1.0],
            length_scale_bounds=(0.20, 10.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 2.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=0,
        )
        gp.fit(x_scaled, y)
    return gp


def _enforce_case_feasibility(
    power_w: float,
    speed_mm_s: float,
    eta: float,
    chi: float,
    h_um: float,
    kappa_v: float,
    *,
    r_surface_um: float = 28.9025,
) -> dict[str, float]:
    """Clip into physical box bounds and project inside the 3-part thermal envelope."""
    bnds = build_case_bounds_final(power_w, speed_mm_s, depth_kernel="taper_power", r_surface_um=r_surface_um)
    lo = np.array([bnds[k][0] for k in PARAMETER_NAMES_FINAL], dtype=float)
    hi = np.array([bnds[k][1] for k in PARAMETER_NAMES_FINAL], dtype=float)
    phys = np.array(
        [
            float(np.clip(eta, lo[0], hi[0])),
            float(np.clip(chi, lo[1], hi[1])),
            float(np.clip(h_um, lo[2], hi[2])),
            float(np.clip(kappa_v, lo[3], hi[3])),
        ],
        dtype=float,
    )
    u = np.clip((phys - lo) / (hi - lo), 0.0, 1.0)
    if not is_feasible_thermal_unit(
        u[None, :],
        lo,
        hi,
        power_w,
        speed_mm_s,
        r_surface_um,
        DEFAULT_Q_SURF_CAP,
        DEFAULT_VOL_LINE_CAP,
        DEFAULT_COUPLED_Q_SCALE,
        DEFAULT_COUPLED_I_SCALE,
    )[0]:
        u = _project_thermal_feasible(
            u[None, :],
            lo,
            hi,
            power_w,
            speed_mm_s,
            r_surface_um,
            DEFAULT_Q_SURF_CAP,
            DEFAULT_VOL_LINE_CAP,
            DEFAULT_COUPLED_Q_SCALE,
            DEFAULT_COUPLED_I_SCALE,
        )[0]
        phys = lo + u * (hi - lo)
    return {k: float(v) for k, v in zip(PARAMETER_NAMES_FINAL, phys)}


def load_stage21_training_archive(
    stage21_dir: str | Path,
    allowed_train47_ids: set[str],
    train47_targets_by_id: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load Stage 21 calibration_summary.csv (47 optima) & deduplicated Warp trajectories.

    Enforces a strict data-leakage firewall: raises ValueError if any case outside
    `allowed_train47_ids` appears in the training directory.
    """
    s21 = Path(stage21_dir).resolve()
    sum_csv = s21 / "calibration_summary.csv"
    if not sum_csv.exists():
        raise FileNotFoundError(f"Missing Stage 21 summary CSV: {sum_csv}")

    optima_rows: list[dict[str, Any]] = []
    with sum_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cid = r["case_id"].strip()
            if cid not in allowed_train47_ids:
                raise ValueError(f"Data leakage firewall triggered: '{cid}' is not in inner_train_47!")
            tgt = train47_targets_by_id[cid]
            optima_rows.append(
                {
                    "case_id": cid,
                    "P_W": float(r["P_W"]),
                    "V_mm_s": float(r["V_mm_s"]),
                    "W_target_um": float(tgt["W_um"]),
                    "D_target_um": float(tgt["D_um"]),
                    "p_target": float(tgt["p"]),
                    "q_target": float(tgt["q"]),
                    "eta": float(r["eta"]),
                    "chi": float(r["chi"]),
                    "H_um": float(r["H_um"]),
                    "kappa_v": float(r["kappa_v"]),
                    "best_joint_score": float(r["best_joint_score"]),
                    "T_cell_K": float(r["T_cell_K"]),
                    "T_surf_K": float(r["T_surf_K"]),
                    "inversion_K": float(r["inversion_K"]),
                }
            )
    if len(optima_rows) != len(allowed_train47_ids):
        raise ValueError(
            f"Expected {len(allowed_train47_ids)} train47 optima, found {len(optima_rows)}"
        )

    # Scan Stage 21 cases/ (plus budget24/cases and budget16_original/cases if archived)
    json_dirs = [
        s21 / "cases",
        s21 / "budget24" / "cases",
        s21 / "budget16_original" / "cases",
    ]
    seen_keys: set[tuple] = set()
    trajectory_rows: list[dict[str, Any]] = []

    for jdir in json_dirs:
        if not jdir.exists():
            continue
        for jpath in sorted(jdir.glob("*.json")):
            data = json.loads(jpath.read_text(encoding="utf-8"))
            for h in data.get("history", []):
                if h.get("status") != "complete":
                    continue
                res = h.get("result", {})
                cid = str(res.get("case_id", "")).strip()
                if cid not in allowed_train47_ids:
                    raise ValueError(f"Data leakage firewall triggered in {jpath}: '{cid}' not in train47!")
                prm = h["params"]
                key = (
                    cid,
                    round(float(prm["eta"]), 6),
                    round(float(prm["chi"]), 6),
                    round(float(prm["H_um"]), 4),
                    round(float(prm["kappa_v"]), 5),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                w_pred = float(res["W_pred_um"])
                d_pred = float(res["D_pred_um"])
                if w_pred <= 1.0 or d_pred <= 1.0:
                    continue
                fwd = h.get("forward_observables")
                if fwd is not None and all(k in fwd for k in ("w25", "w50", "w75", "w90")):
                    w25, w50, w75, w90 = float(fwd["w25"]), float(fwd["w50"]), float(fwd["w75"]), float(fwd["w90"])
                elif "profile" in res and res["profile"] is not None:
                    dc, wc = clean_depth_width_profile(
                        res["profile"]["profile_depth_um"],
                        res["profile"]["profile_width_um"],
                        d_true_um=d_pred,
                    )
                    w25 = float(np.interp(0.25 * d_pred, dc, wc))
                    w50 = float(np.interp(0.50 * d_pred, dc, wc))
                    w75 = float(np.interp(0.75 * d_pred, dc, wc))
                    w90 = float(np.interp(0.90 * d_pred, dc, wc))
                else:
                    continue

                tgt = train47_targets_by_id[cid]
                trajectory_rows.append(
                    {
                        "case_id": cid,
                        "P_W": float(tgt["P_W"]),
                        "V_mm_s": float(tgt["V_mm_s"]),
                        "eta": float(prm["eta"]),
                        "chi": float(prm["chi"]),
                        "H_um": float(prm["H_um"]),
                        "kappa_v": float(prm["kappa_v"]),
                        "W_pred_um": w_pred,
                        "D_pred_um": d_pred,
                        "r25": float(np.clip(w25 / w_pred, 0.0, 1.15)),
                        "r50": float(np.clip(w50 / w_pred, 0.0, 1.15)),
                        "r75": float(np.clip(w75 / w_pred, 0.0, 1.15)),
                        "r90": float(np.clip(w90 / w_pred, 0.0, 1.15)),
                        "T_cell_K": float(res["max_cell_T_K"]),
                        "T_surf_K": float(res["max_surface_T_K"]),
                    }
                )

    return optima_rows, trajectory_rows


class GlobalForwardSurrogate6D:
    """6D smooth GP surrogate mapping (log P, log V, eta, chi, log H, log kv) -> Warp physics."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.gps: dict[str, GaussianProcessRegressor] = {}
        self.n_samples: int = 0
        self.fit_diagnostics: dict[str, Any] = {}

    @staticmethod
    def _make_features(
        p_w: np.ndarray,
        v_mms: np.ndarray,
        eta: np.ndarray,
        chi: np.ndarray,
        h_um: np.ndarray,
        kv: np.ndarray,
    ) -> np.ndarray:
        dl = compute_dimless_coords(p_w, v_mms)
        return np.column_stack(
            [
                dl[:, 0],
                dl[:, 1],
                eta,
                chi,
                np.log(np.maximum(h_um, 1.0)),
                np.log(np.maximum(kv, 0.1)),
            ]
        )

    def fit(self, traj_rows: list[dict[str, Any]]) -> "GlobalForwardSurrogate6D":
        if len(traj_rows) < 40:
            raise ValueError(f"Need >= 40 trajectory evaluations for 6D surrogate, got {len(traj_rows)}")
        self.n_samples = len(traj_rows)
        x_raw = self._make_features(
            np.array([r["P_W"] for r in traj_rows], dtype=float),
            np.array([r["V_mm_s"] for r in traj_rows], dtype=float),
            np.array([r["eta"] for r in traj_rows], dtype=float),
            np.array([r["chi"] for r in traj_rows], dtype=float),
            np.array([r["H_um"] for r in traj_rows], dtype=float),
            np.array([r["kappa_v"] for r in traj_rows], dtype=float),
        )
        x_s = self.scaler.fit_transform(x_raw)

        y_map = {
            "logW": np.log(np.array([r["W_pred_um"] for r in traj_rows], dtype=float)),
            "logD": np.log(np.array([r["D_pred_um"] for r in traj_rows], dtype=float)),
            "r25": np.array([r["r25"] for r in traj_rows], dtype=float),
            "r50": np.array([r["r50"] for r in traj_rows], dtype=float),
            "r75": np.array([r["r75"] for r in traj_rows], dtype=float),
            "r90": np.array([r["r90"] for r in traj_rows], dtype=float),
            "T_c": np.array([r["T_cell_K"] for r in traj_rows], dtype=float),
            "T_s": np.array([r["T_surf_K"] for r in traj_rows], dtype=float),
        }

        for name, y in y_map.items():
            # ARD Matern-2.5 with clean noise floor (fast L-BFGS convergence on ~530 pts)
            kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
                length_scale=np.ones(6, dtype=float),
                length_scale_bounds=(0.15, 20.0),
                nu=2.5,
            ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 0.5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-6,
                    normalize_y=True,
                    n_restarts_optimizer=0,
                    random_state=0,
                )
                gp.fit(x_s, y)
            self.gps[name] = gp
            pred = gp.predict(x_s)
            r2_in = float(1.0 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
            self.fit_diagnostics[name] = {"train_R2": round(r2_in, 5), "kernel": str(gp.kernel_)}
        return self

    def predict_batch(
        self,
        p_w: np.ndarray,
        v_mms: np.ndarray,
        eta: np.ndarray,
        chi: np.ndarray,
        h_um: np.ndarray,
        kv: np.ndarray,
    ) -> dict[str, np.ndarray]:
        x_raw = self._make_features(p_w, v_mms, eta, chi, h_um, kv)
        x_s = self.scaler.transform(x_raw)
        log_w = self.gps["logW"].predict(x_s)
        log_d = self.gps["logD"].predict(x_s)
        w = np.exp(np.clip(log_w, 1.0, 6.5))
        d = np.exp(np.clip(log_d, 1.0, 6.5))
        r25 = np.clip(self.gps["r25"].predict(x_s), 0.0, 1.10)
        r50 = np.clip(self.gps["r50"].predict(x_s), 0.0, 1.10)
        r75 = np.clip(self.gps["r75"].predict(x_s), 0.0, 1.10)
        r90 = np.clip(self.gps["r90"].predict(x_s), 0.0, 1.10)
        t_c = self.gps["T_c"].predict(x_s)
        t_s = self.gps["T_s"].predict(x_s)
        return {
            "W": w,
            "D": d,
            "w25": w * r25,
            "w50": w * r50,
            "w75": w * r75,
            "w90": w * r90,
            "r25": r25,
            "r50": r50,
            "r75": r75,
            "r90": r90,
            "T_c": t_c,
            "T_s": t_s,
        }


def _profile_l1_6slice_single(
    w0: float,
    d_sim: float,
    w25: float,
    w50: float,
    w75: float,
    w90: float,
    w_exp: float,
    d_exp: float,
    p_exp: float,
    q_exp: float,
) -> float:
    d6 = np.array([0.0, 0.25 * d_sim, 0.50 * d_sim, 0.75 * d_sim, 0.90 * d_sim, d_sim], dtype=float)
    w6 = np.array([w0, w25, w50, w75, w90, 0.0], dtype=float)
    end = max(d_exp, d_sim)
    s = np.linspace(0.0, end, 61)
    u_e = np.clip(s / d_exp, 0.0, 1.0)
    exp_w = w_exp * np.power(np.maximum(0.0, 1.0 - np.power(u_e, 1.0 / q_exp)), 1.0 / p_exp)
    pred_w = np.interp(s, d6, w6, left=w0, right=0.0)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(100.0 * integrate(np.abs(pred_w - exp_w), s) / max(integrate(exp_w, s), 1e-12))


class CrossCaseSurrogatePredictor:
    """Unified interface for M0, M1, M2, and M3 cross-case parameter predictors."""

    def __init__(
        self,
        model_name: str,
        *,
        evap_coupling_c: float = DEFAULT_EVAP_COUPLING_C,
        r_surface_um: float = 28.9025,
        coord_mode: str = "dimless",
    ) -> None:
        if model_name not in (
            "M0_indep_4gp",
            "M1_coupled_4gp",
            "M2_ridge_aligned_gp",
            "M3_fwd6d_zeroshot",
        ):
            raise ValueError(f"Unsupported model_name: {model_name}")
        self.model_name = model_name
        self.evap_coupling_c = float(evap_coupling_c)
        self.r_surface_um = float(r_surface_um)
        if coord_mode not in ("dimless", "logpv"):
            raise ValueError("coord_mode must be 'dimless' or 'logpv'")
        self.coord_mode = str(coord_mode)
        self.pv_scaler = StandardScaler()
        self.param_gps: dict[str, GaussianProcessRegressor] = {}
        self.trend_gps: dict[str, GaussianProcessRegressor] = {}
        self.geom_gps: dict[str, GaussianProcessRegressor] = {}
        self.fwd6d: GlobalForwardSurrogate6D | None = None
        self.aligned_train_rows: list[dict[str, Any]] | None = None
        self.metadata: dict[str, Any] = {}

    def _pv_features(self, p_w: np.ndarray, v_mms: np.ndarray) -> np.ndarray:
        if getattr(self, "coord_mode", "dimless") == "dimless":
            return compute_dimless_coords(p_w, v_mms)
        return np.column_stack([np.log(p_w), np.log(v_mms)])

    def _fit_parameter_gps(
        self,
        rows: list[dict[str, Any]],
        *,
        coupled_eta: bool,
    ) -> None:
        p = np.array([r["P_W"] for r in rows], dtype=float)
        v = np.array([r["V_mm_s"] for r in rows], dtype=float)
        x_s = self.pv_scaler.fit_transform(self._pv_features(p, v))

        d_est = np.array([predict_presolver_geometry_47(pi, vi)["D_est_um"] for pi, vi in zip(p, v)], dtype=float)
        eta = np.array([r["eta"] for r in rows], dtype=float)
        chi = np.array([r["chi"] for r in rows], dtype=float)
        h_um = np.array([r["H_um"] for r in rows], dtype=float)
        kv = np.array([r["kappa_v"] for r in rows], dtype=float)

        c = self.evap_coupling_c
        y_eta = eta * (1.0 - c * chi) if coupled_eta else eta
        self.param_gps = {
            "eta_target": _fit_2d_gp(x_s, y_eta, smooth_trend=False),
            "chi_logit": _fit_2d_gp(x_s, _logit(chi), smooth_trend=False),
            "log_h_ratio": _fit_2d_gp(x_s, np.log(h_um / d_est), smooth_trend=False),
            "log_kv": _fit_2d_gp(x_s, np.log(kv), smooth_trend=False),
        }

    def _fit_macro_trends(self, rows: list[dict[str, Any]]) -> None:
        """Fit smooth macro trends (chi, log(H/D_est), log(kv), eta_eff) across 47 cases."""
        p = np.array([r["P_W"] for r in rows], dtype=float)
        v = np.array([r["V_mm_s"] for r in rows], dtype=float)
        x_s = self.pv_scaler.fit_transform(self._pv_features(p, v))

        d_est = np.array([predict_presolver_geometry_47(pi, vi)["D_est_um"] for pi, vi in zip(p, v)], dtype=float)
        eta = np.array([r["eta"] for r in rows], dtype=float)
        chi = np.array([r["chi"] for r in rows], dtype=float)
        h_um = np.array([r["H_um"] for r in rows], dtype=float)
        kv = np.array([r["kappa_v"] for r in rows], dtype=float)

        self.trend_gps = {
            "chi_logit": _fit_2d_gp(x_s, _logit(chi), smooth_trend=True),
            "log_h_ratio": _fit_2d_gp(x_s, np.log(h_um / d_est), smooth_trend=True),
            "log_kv": _fit_2d_gp(x_s, np.log(kv), smooth_trend=True),
            "eta_eff": _fit_2d_gp(x_s, eta * (1.0 - self.evap_coupling_c * chi), smooth_trend=True),
        }

    def _predict_macro_trend(self, power_w: float, speed_mm_s: float) -> dict[str, float]:
        x_s = self.pv_scaler.transform(self._pv_features(np.array([power_w]), np.array([speed_mm_s])))
        d_est = predict_presolver_geometry_47(power_w, speed_mm_s)["D_est_um"]
        chi_t = float(np.clip(_inv_logit(self.trend_gps["chi_logit"].predict(x_s)[0]), 0.05, 0.92))
        h_t = float(d_est * math.exp(float(self.trend_gps["log_h_ratio"].predict(x_s)[0])))
        kv_t = float(math.exp(float(self.trend_gps["log_kv"].predict(x_s)[0])))
        eta_eff_t = float(self.trend_gps["eta_eff"].predict(x_s)[0])
        eta_t = float(eta_eff_t / max(1.0 - self.evap_coupling_c * chi_t, 0.25))
        return _enforce_case_feasibility(power_w, speed_mm_s, eta_t, chi_t, h_t, kv_t, r_surface_um=self.r_surface_um)

    def _fit_geometry_prior_gps(self, rows: list[dict[str, Any]]) -> None:
        """Fit smooth 2D geometry-prior GPs strictly on inner_train_47 experimental targets."""
        p = np.array([r["P_W"] for r in rows], dtype=float)
        v = np.array([r["V_mm_s"] for r in rows], dtype=float)
        x_s = self.pv_scaler.transform(self._pv_features(p, v))

        w_t = np.array([r["W_target_um"] for r in rows], dtype=float)
        d_t = np.array([r["D_target_um"] for r in rows], dtype=float)
        p_t = np.array([r["p_target"] for r in rows], dtype=float)
        q_t = np.array([r["q_target"] for r in rows], dtype=float)

        r50_t = np.power(np.maximum(0.0, 1.0 - np.power(0.50, 1.0 / q_t)), 1.0 / p_t)
        r75_t = np.power(np.maximum(0.0, 1.0 - np.power(0.75, 1.0 / q_t)), 1.0 / p_t)

        def _fit_geom_gp(y_arr: np.ndarray, *, higher_noise: bool = False) -> GaussianProcessRegressor:
            if higher_noise:
                kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
                    length_scale=[1.2, 1.2], length_scale_bounds=(0.35, 10.0), nu=2.5
                ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-3, 1.0))
            else:
                kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
                    length_scale=[1.0, 1.0], length_scale_bounds=(0.20, 10.0), nu=2.5
                ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 0.5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp = GaussianProcessRegressor(
                    kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=3, random_state=0
                )
                gp.fit(x_s, y_arr)
            return gp

        self.geom_gps = {
            "logW": _fit_geom_gp(np.log(w_t), higher_noise=False),
            "logD": _fit_geom_gp(np.log(d_t), higher_noise=False),
            "r50": _fit_geom_gp(r50_t, higher_noise=True),
            "r75": _fit_geom_gp(r75_t, higher_noise=True),
        }

    def predict_geometry_prior(self, power_w: float, speed_mm_s: float) -> dict[str, float]:
        """Predict smooth experimental geometry target (W, D, r50, r75) from (P, V)."""
        x_s = self.pv_scaler.transform(self._pv_features(np.array([power_w]), np.array([speed_mm_s])))
        return {
            "W_hat_um": float(math.exp(float(self.geom_gps["logW"].predict(x_s)[0]))),
            "D_hat_um": float(math.exp(float(self.geom_gps["logD"].predict(x_s)[0]))),
            "r50_hat": float(np.clip(self.geom_gps["r50"].predict(x_s)[0], 0.55, 0.95)),
            "r75_hat": float(np.clip(self.geom_gps["r75"].predict(x_s)[0], 0.35, 0.85)),
        }

    def _align_47_along_evap_ridge(
        self,
        optima_rows: list[dict[str, Any]],
        fwd6d: GlobalForwardSurrogate6D,
    ) -> list[dict[str, Any]]:
        """Align each of the 47 training points along its eta-chi ridge using 6D forward GP."""
        self._fit_macro_trends(optima_rows)
        aligned: list[dict[str, Any]] = []

        for r in optima_rows:
            p_w, v_mms = float(r["P_W"]), float(r["V_mm_s"])
            w_t, d_t = float(r["W_target_um"]), float(r["D_target_um"])
            p_t, q_t = float(r["p_target"]), float(r["q_target"])
            trend = self._predict_macro_trend(p_w, v_mms)
            bnds = build_case_bounds_final(p_w, v_mms, depth_kernel="taper_power", r_surface_um=self.r_surface_um)
            lo = np.array([bnds[k][0] for k in PARAMETER_NAMES_FINAL], dtype=float)
            hi = np.array([bnds[k][1] for k in PARAMETER_NAMES_FINAL], dtype=float)

            # Evaluate 2 starting points: macro trend & original Stage 21 optimum
            starts = [
                np.array([trend["eta"], trend["chi"], trend["H_um"], trend["kappa_v"]], dtype=float),
                np.array([r["eta"], r["chi"], r["H_um"], r["kappa_v"]], dtype=float),
            ]
            # Normalize to [0, 1] for Nelder-Mead / Powell stability
            u_trend = np.clip((starts[0] - lo) / (hi - lo), 0.0, 1.0)
            p_arr = np.array([p_w])
            v_arr = np.array([v_mms])

            def obj(u_vec: np.ndarray) -> float:
                u = np.clip(u_vec, 0.0, 1.0)
                if np.any(u_vec < -0.02) or np.any(u_vec > 1.02):
                    return 1e4 + float(np.sum((u_vec - u) ** 2)) * 1e3
                phys = lo + u * (hi - lo)
                q_s = float(surface_flux_vec(phys[None, :], p_w, self.r_surface_um)[0])
                i_v = float(volume_line_intensity_vec(phys[None, :], p_w, v_mms, self.r_surface_um)[0])
                c_idx = q_s / DEFAULT_COUPLED_Q_SCALE + i_v / DEFAULT_COUPLED_I_SCALE
                feas_pen = (
                    200.0 * max(0.0, q_s - DEFAULT_Q_SURF_CAP) ** 2
                    + 5000.0 * max(0.0, i_v - DEFAULT_VOL_LINE_CAP) ** 2
                    + 200.0 * max(0.0, c_idx - 1.0) ** 2
                )
                pred = fwd6d.predict_batch(
                    p_arr, v_arr, np.array([phys[0]]), np.array([phys[1]]), np.array([phys[2]]), np.array([phys[3]])
                )
                w_p, d_p = float(pred["W"][0]), float(pred["D"][0])
                ew = abs(w_p / w_t - 1.0) * 100.0 / 5.0
                ed = abs(d_p / d_t - 1.0) * 100.0 / 5.0
                ep = _profile_l1_6slice_single(
                    w_p, d_p, float(pred["w25"][0]), float(pred["w50"][0]),
                    float(pred["w75"][0]), float(pred["w90"][0]),
                    w_t, d_t, p_t, q_t,
                ) / 10.0
                s_geom = max(ew, ed, ep) + 0.15 * (ew + ed + ep)

                # Thermal physicality guard (also removes the 2 P300 inversion flags!)
                t_c, t_s = float(pred["T_c"][0]), float(pred["T_s"][0])
                t_pen = (
                    4.0 * max(0.0, max(t_c, t_s) - 5850.0) / 300.0
                    + 2.0 * max(0.0, (t_c - t_s) - 150.0) / 200.0
                )

                # Smooth manifold regularization toward macro trend (strongest on chi & log_kv)
                reg_chi = ((phys[1] - trend["chi"]) / 0.18) ** 2
                reg_h = (math.log(phys[2] / trend["H_um"]) / 0.28) ** 2
                reg_kv = (math.log(phys[3] / trend["kappa_v"]) / 0.30) ** 2
                reg = 0.18 * reg_chi + 0.10 * reg_h + 0.12 * reg_kv

                # Strong penalty if geometry degrades past S=0.55
                geom_wall = 15.0 * max(0.0, s_geom - 0.55) ** 2
                return float(s_geom + geom_wall + t_pen + reg + feas_pen)

            best_res = None
            for st in starts:
                u0 = np.clip((st - lo) / (hi - lo), 0.0, 1.0)
                res = minimize(obj, u0, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-3, "fatol": 1e-3})
                if best_res is None or res.fun < best_res.fun:
                    best_res = res

            u_opt = np.clip(best_res.x, 0.0, 1.0)
            p_opt = lo + u_opt * (hi - lo)
            clean_p = _enforce_case_feasibility(p_w, v_mms, p_opt[0], p_opt[1], p_opt[2], p_opt[3], r_surface_um=self.r_surface_um)
            pred_f = fwd6d.predict_batch(
                p_arr, v_arr,
                np.array([clean_p["eta"]]), np.array([clean_p["chi"]]),
                np.array([clean_p["H_um"]]), np.array([clean_p["kappa_v"]]),
            )
            aligned.append(
                {
                    **r,
                    "eta": clean_p["eta"],
                    "chi": clean_p["chi"],
                    "H_um": clean_p["H_um"],
                    "kappa_v": clean_p["kappa_v"],
                    "orig_eta": r["eta"],
                    "orig_chi": r["chi"],
                    "orig_H_um": r["H_um"],
                    "orig_kappa_v": r["kappa_v"],
                    "aligned_pred_W_um": float(pred_f["W"][0]),
                    "aligned_pred_D_um": float(pred_f["D"][0]),
                    "aligned_pred_T_c_K": float(pred_f["T_c"][0]),
                    "aligned_pred_T_s_K": float(pred_f["T_s"][0]),
                }
            )
        return aligned

    def fit(
        self,
        optima_rows: list[dict[str, Any]],
        fwd6d: GlobalForwardSurrogate6D | None = None,
        prealigned_rows: list[dict[str, Any]] | None = None,
    ) -> "CrossCaseSurrogatePredictor":
        if self.model_name == "M0_indep_4gp":
            self._fit_parameter_gps(optima_rows, coupled_eta=False)
        elif self.model_name == "M1_coupled_4gp":
            self._fit_parameter_gps(optima_rows, coupled_eta=True)
        elif self.model_name == "M2_ridge_aligned_gp":
            if fwd6d is None:
                raise ValueError("M2_ridge_aligned_gp requires a fitted GlobalForwardSurrogate6D")
            self.fwd6d = fwd6d
            self.aligned_train_rows = prealigned_rows if prealigned_rows is not None else self._align_47_along_evap_ridge(optima_rows, fwd6d)
            self._fit_parameter_gps(self.aligned_train_rows, coupled_eta=True)
        elif self.model_name == "M3_fwd6d_zeroshot":
            if fwd6d is None:
                raise ValueError("M3_fwd6d_zeroshot requires a fitted GlobalForwardSurrogate6D")
            self.fwd6d = fwd6d
            self.aligned_train_rows = prealigned_rows if prealigned_rows is not None else self._align_47_along_evap_ridge(optima_rows, fwd6d)
            self._fit_parameter_gps(self.aligned_train_rows, coupled_eta=True)
            self._fit_geometry_prior_gps(optima_rows)
        self.metadata = {
            "model_name": self.model_name,
            "m3_variant": "gp_guided_W_D_r50_r75_v2" if self.model_name == "M3_fwd6d_zeroshot" else "standard",
            "coord_mode": self.coord_mode,
            "evap_coupling_c": self.evap_coupling_c,
            "r_surface_um": self.r_surface_um,
            "n_train_cases": len(optima_rows),
            "n_fwd6d_samples": fwd6d.n_samples if fwd6d is not None else 0,
        }
        return self

    def _predict_from_param_gps(self, power_w: float, speed_mm_s: float) -> dict[str, float]:
        x_s = self.pv_scaler.transform(self._pv_features(np.array([power_w]), np.array([speed_mm_s])))
        d_est = predict_presolver_geometry_47(power_w, speed_mm_s)["D_est_um"]
        chi = float(np.clip(_inv_logit(self.param_gps["chi_logit"].predict(x_s)[0]), 0.05, 0.95))
        h_um = float(d_est * math.exp(float(self.param_gps["log_h_ratio"].predict(x_s)[0])))
        kv = float(math.exp(float(self.param_gps["log_kv"].predict(x_s)[0])))
        eta_val = float(self.param_gps["eta_target"].predict(x_s)[0])
        if self.model_name != "M0_indep_4gp":
            eta = float(eta_val / max(1.0 - self.evap_coupling_c * chi, 0.25))
        else:
            eta = eta_val
        return _enforce_case_feasibility(power_w, speed_mm_s, eta, chi, h_um, kv, r_surface_um=self.r_surface_um)

    def predict_params(self, power_w: float, speed_mm_s: float) -> dict[str, float]:
        """Zero-GPU-iteration prediction of (eta, chi, H_um, kappa_v) for unseen (P, V)."""
        if self.model_name in ("M0_indep_4gp", "M1_coupled_4gp", "M2_ridge_aligned_gp"):
            return self._predict_from_param_gps(power_w, speed_mm_s)

        # M3_fwd6d_zeroshot (V2): invert 6D forward surrogate targeting smooth 47-train
        # 2D GP geometry prior (W_hat, D_hat, r50_hat, r75_hat) + M2 evaporation-ridge prior
        assert self.fwd6d is not None and self.geom_gps
        prior = self._predict_from_param_gps(power_w, speed_mm_s)
        g_prior = self.predict_geometry_prior(power_w, speed_mm_s)
        w_hat = g_prior["W_hat_um"]
        d_hat = g_prior["D_hat_um"]
        r50_hat = g_prior["r50_hat"]
        r75_hat = g_prior["r75_hat"]

        bnds = build_case_bounds_final(power_w, speed_mm_s, depth_kernel="taper_power", r_surface_um=self.r_surface_um)
        lo = np.array([bnds[k][0] for k in PARAMETER_NAMES_FINAL], dtype=float)
        hi = np.array([bnds[k][1] for k in PARAMETER_NAMES_FINAL], dtype=float)
        u_prior = np.clip(
            (np.array([prior["eta"], prior["chi"], prior["H_um"], prior["kappa_v"]]) - lo) / (hi - lo),
            0.0,
            1.0,
        )
        p_arr = np.array([power_w])
        v_arr = np.array([speed_mm_s])

        def inv_obj(u_vec: np.ndarray) -> float:
            u = np.clip(u_vec, 0.0, 1.0)
            if np.any(u_vec < -0.02) or np.any(u_vec > 1.02):
                return 1e4 + float(np.sum((u_vec - u) ** 2)) * 1e3
            phys = lo + u * (hi - lo)
            q_s = float(surface_flux_vec(phys[None, :], power_w, self.r_surface_um)[0])
            i_v = float(volume_line_intensity_vec(phys[None, :], power_w, speed_mm_s, self.r_surface_um)[0])
            c_idx = q_s / DEFAULT_COUPLED_Q_SCALE + i_v / DEFAULT_COUPLED_I_SCALE
            feas_pen = (
                200.0 * max(0.0, q_s - DEFAULT_Q_SURF_CAP) ** 2
                + 5000.0 * max(0.0, i_v - DEFAULT_VOL_LINE_CAP) ** 2
                + 200.0 * max(0.0, c_idx - 1.0) ** 2
            )
            pred = self.fwd6d.predict_batch(
                p_arr, v_arr, np.array([phys[0]]), np.array([phys[1]]), np.array([phys[2]]), np.array([phys[3]])
            )
            w_p, d_p = float(pred["W"][0]), float(pred["D"][0])
            r50_p, r75_p = float(pred["r50"][0]), float(pred["r75"][0])
            ew = ((w_p / w_hat - 1.0) * 100.0 / 2.5) ** 2
            ed = ((d_p / d_hat - 1.0) * 100.0 / 2.5) ** 2
            # Contour fullness alignment at 50% and 75% depth
            eshape = 0.50 * ((r50_p - r50_hat) / 0.04) ** 2 + 0.50 * ((r75_p - r75_hat) / 0.05) ** 2
            # Gentle regularization toward smooth M2 ridge prior (prevents off-manifold drift)
            reg = (
                0.30 * ((phys[1] - prior["chi"]) / 0.16) ** 2
                + 0.22 * (math.log(phys[2] / prior["H_um"]) / 0.25) ** 2
                + 0.22 * (math.log(phys[3] / prior["kappa_v"]) / 0.25) ** 2
                + 0.12 * ((phys[0] - prior["eta"]) / 0.12) ** 2
            )
            t_c, t_s = float(pred["T_c"][0]), float(pred["T_s"][0])
            t_pen = (
                4.0 * max(0.0, max(t_c, t_s) - 5850.0) / 300.0
                + 2.0 * max(0.0, (t_c - t_s) - 150.0) / 200.0
            )
            return float(ew + ed + eshape + reg + t_pen + feas_pen)

        res = minimize(inv_obj, u_prior, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-3})
        u_opt = np.clip(res.x, 0.0, 1.0)
        p_opt = lo + u_opt * (hi - lo)
        return _enforce_case_feasibility(power_w, speed_mm_s, p_opt[0], p_opt[1], p_opt[2], p_opt[3], r_surface_um=self.r_surface_um)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "CrossCaseSurrogatePredictor":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, CrossCaseSurrogatePredictor):
            raise TypeError(f"Expected CrossCaseSurrogatePredictor, got {type(obj)}")
        return obj
