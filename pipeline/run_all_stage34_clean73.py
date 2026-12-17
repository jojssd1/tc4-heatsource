"""Stage 34: Clean-73 Full End-to-End One-Click Rerun Pipeline (Scheme 2 Protocol).

Executes the complete zero-leakage workflow on the finalized clean 73-case dataset
(`final_clean_73_targets.csv`, zero depth reversals, 73/73 LOO D <= 10%):

  Step 0 (Splits):
      Writes clean split CSVs under `out_dir/splits/`:
        - inner_train_47.csv
        - inner_validation_12.csv
        - holdout_14.csv
        - train47_5fold_assignment.csv (exact original 5-fold partition)
      Leaves the legacy `pure-final/data/splits/` untouched (unless `--sync-legacy-splits`).

  Step 1 (Outer-59 Calibration — Strict 5% / 5% / 10%, Option 2):
      Calibrates all 47 cases of `inner_train_47` -> `out_dir/cal_train47/` and
      all 12 cases of `inner_validation_12` -> `out_dir/cal_val12/` using
      8-channel Composite Forward-GP with adaptive budget 16 -> 24 and resume safety.
      (Holdout-14 is NEVER touched during calibration.)

  Step 2 (Train-47 5-Fold Cross-Validation — M2 vs. M4-v2 Side-by-Side):
      Reads ONLY `inner_train_47` + `cal_train47/`.
      Evaluates BOTH strictly in-fold `M2_ridge_aligned_gp` and `M4v2_residual_e2e_physics_map`
      (maxiter=350 for full 5/5 fold convergence) on all 47 held-out fold cases
      (94 single-shot Warp GPU solves total).

  Step 3 (Outer-59 -> Sealed Holdout-14 Zero-Shot Blind Test — M0/M1/M2/M4-v2):
      Trains strictly on Outer-59 (`cal_train47/` + `cal_val12/`), zero Holdout-14 leakage.
      Runs single-shot forward Warp GPU evaluation on all 14 Holdout-14 cases for
      `M0_indep_4gp`, `M1_coupled_4gp`, `M2_ridge_aligned_gp`, and `M4v2_residual_e2e_physics_map`
      (56 single-shot Warp GPU solves total).

  Reporting (Scheme 2 Three-Track Output):
      Every summary CSV & `stage34_master_report.md` simultaneously reports:
        1. Continuous physical errors: MAE_W (um), MAE_D (um), RMSE_D (um), MAPE_W/D (%),
           Med_APE_D (%), Signed_eW/D (%), Mean/Med Full-Contour L1 (%);
        2. Strict Relative Gate: 5% / 5% / 10%;
        3. Resolution-Aware Hybrid Gate: max(5%, 0.5*dz = 2.5 um) / 10%;
      plus Conduction vs. Transition and Shallow (<30 um) vs. Deep (>=30 um) breakdowns.

Usage (from project root .):
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n pytorch-gpu python -B stage34_clean73_full_rerun_patch/run_all_stage34_clean73.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PATCH_DIR = Path(__file__).resolve().parent
if str(PATCH_DIR) not in sys.path:
    sys.path.insert(0, str(PATCH_DIR))

from composite_forward_optimizer import calibrate_case_composite_forward
from cross_case_surrogates_outer59 import (
    DEFAULT_EVAP_COUPLING_C,
    GlobalForwardSurrogate6D,
    _fit_2d_gp,
    _inv_logit,
    _logit,
    compute_dimless_coords,
    load_multi_archive_training_data,
    load_stage21_training_archive,
)
from m4v2_residual_physics_map import (
    InFoldM2Anchor,
    ResidualAnchoredPhysicsFieldPredictor,
    enforce_infold_feasibility,
    eval_infold_d_est,
    fit_infold_depth_scaling,
)
from pilot_optimizer_final import _native
from three_track_metrics import (
    DEFAULT_HYBRID_FLOOR_UM,
    WarpProductionEvaluator,
    build_breakdown_summaries,
    enrich_three_track_flags,
)
from sklearn.preprocessing import StandardScaler


def find_project_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).resolve()
    for cand in [Path.cwd(), PATCH_DIR.parent, PATCH_DIR]:
        if (cand / "Solver_runner/Solver/warp_solver.py").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Cannot locate Solver_runner/Solver/warp_solver.py; pass --project-root explicitly."
    )


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _to_target_dict(r: dict[str, str]) -> dict[str, Any]:
    return {
        "case_id": r["case_id"].strip(),
        "P_W": float(r["P_W"]),
        "V_mm_s": float(r["V_mm_s"]),
        "W_um": float(r["W_um"]),
        "D_um": float(r["D_um"]),
        "p": float(r["p"]),
        "q": float(r["q"]),
        "D_over_W": float(r["D_um"]) / float(r["W_um"]),
        "fill_factor": float(r.get("fill_factor", 0.0)),
        "split": r.get("split", "").strip(),
    }


class CleanM0M1Predictor:
    """Fold/Outer-isolated M0 (independent 4GP) & M1 (evaporation-coupled 4GP) using clean D_est."""

    def __init__(self, model_name: str, *, r_surface_um: float = 28.9025) -> None:
        assert model_name in ("M0_indep_4gp", "M1_coupled_4gp")
        self.model_name = model_name
        self.r_surface_um = float(r_surface_um)
        self.d_coef: tuple[float, float] = (0.0, 1.0)
        self.pv_scaler = StandardScaler()
        self.param_gps: dict[str, Any] = {}

    def fit(self, optima_rows: list[dict[str, Any]]) -> "CleanM0M1Predictor":
        self.d_coef = fit_infold_depth_scaling(optima_rows)
        p = np.array([float(r["P_W"]) for r in optima_rows], dtype=float)
        v = np.array([float(r["V_mm_s"]) for r in optima_rows], dtype=float)
        x_s = self.pv_scaler.fit_transform(compute_dimless_coords(p, v))
        d_est = eval_infold_d_est(p, v, self.d_coef[0], self.d_coef[1])

        eta = np.array([float(r["eta"]) for r in optima_rows], dtype=float)
        chi = np.array([float(r["chi"]) for r in optima_rows], dtype=float)
        h_um = np.array([float(r["H_um"]) for r in optima_rows], dtype=float)
        kv = np.array([float(r["kappa_v"]) for r in optima_rows], dtype=float)

        y_eta = eta * (1.0 - DEFAULT_EVAP_COUPLING_C * chi) if self.model_name == "M1_coupled_4gp" else eta
        self.param_gps = {
            "eta_target": _fit_2d_gp(x_s, y_eta, smooth_trend=False),
            "chi_logit": _fit_2d_gp(x_s, _logit(chi), smooth_trend=False),
            "log_h_ratio": _fit_2d_gp(x_s, np.log(h_um / d_est), smooth_trend=False),
            "log_kv": _fit_2d_gp(x_s, np.log(kv), smooth_trend=False),
        }
        return self

    def predict_params(self, power_w: float, speed_mm_s: float) -> dict[str, float]:
        x_s = self.pv_scaler.transform(compute_dimless_coords(np.array([power_w]), np.array([speed_mm_s])))
        d_est = float(eval_infold_d_est(power_w, speed_mm_s, self.d_coef[0], self.d_coef[1]))
        chi = float(np.clip(_inv_logit(self.param_gps["chi_logit"].predict(x_s)[0]), 0.05, 0.95))
        h_um = float(d_est * math.exp(float(self.param_gps["log_h_ratio"].predict(x_s)[0])))
        kv = float(math.exp(float(self.param_gps["log_kv"].predict(x_s)[0])))
        eta_v = float(self.param_gps["eta_target"].predict(x_s)[0])
        eta = float(eta_v / max(1.0 - DEFAULT_EVAP_COUPLING_C * chi, 0.25)) if self.model_name == "M1_coupled_4gp" else eta_v
        return enforce_infold_feasibility(
            power_w, speed_mm_s, eta, chi, h_um, kv, self.d_coef, r_surface_um=self.r_surface_um
        )


# ==============================================================================
# STEP 0: WRITE CLEAN 47 / 12 / 14 SPLITS & VERIFY 5-FOLD PARITY
# ==============================================================================
def step0_prepare_splits(targets_csv: Path, fold_src_csv: Path, out_dir: Path) -> dict[str, Any]:
    raw = _read_csv_rows(targets_csv)
    all73 = [_to_target_dict(r) for r in raw]
    assert len(all73) == 73

    t47 = [r for r in all73 if r["split"] == "Train-47"]
    v12 = [r for r in all73 if r["split"] == "Val-12"]
    h14 = [r for r in all73 if r["split"] == "Holdout-14"]
    assert len(t47) == 47 and len(v12) == 12 and len(h14) == 14

    fa_rows = _read_csv_rows(fold_src_csv)
    fold_by_id = {r["case_id"].strip(): int(r["fold"]) for r in fa_rows}
    if set(fold_by_id.keys()) != {r["case_id"] for r in t47}:
        raise ValueError("Train-47 case IDs do not match original 5-fold assignment!")

    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    cols = ["case_id", "P_W", "V_mm_s", "W_um", "D_um", "p", "q", "D_over_W", "fill_factor", "split"]

    for fname, subset in [
        ("clean_73_all.csv", all73),
        ("inner_train_47.csv", t47),
        ("inner_validation_12.csv", v12),
        ("holdout_14.csv", h14),
    ]:
        _write_csv(splits_dir / fname, [{k: r[k] for k in cols} for r in subset])

    fa_clean = []
    for r in sorted(t47, key=lambda x: (fold_by_id[x["case_id"]], x["P_W"], x["V_mm_s"])):
        fa_clean.append({
            "case_id": r["case_id"],
            "fold": fold_by_id[r["case_id"]],
            "P_W": r["P_W"],
            "V_mm_s": r["V_mm_s"],
            "W_um": r["W_um"],
            "D_um": r["D_um"],
            "D_over_W": round(r["D_over_W"], 6),
            "regime_stratum": "conduction" if r["D_over_W"] < 0.50 else "transition",
        })
    _write_csv(splits_dir / "train47_5fold_assignment.csv", fa_clean)

    print(f"[STEP 0] Clean splits verified & written to {splits_dir}: Train-47={len(t47)}, Val-12={len(v12)}, Holdout-14={len(h14)}")
    return {
        "t47": t47,
        "v12": v12,
        "h14": h14,
        "fold_by_id": fold_by_id,
        "splits_dir": splits_dir,
    }


# ==============================================================================
# STEP 1: CALIBRATE OUTER-59 (TRAIN-47 + VAL-12) WITH STRICT 5%/5%/10%
# ==============================================================================
def _calibrate_subset(
    subset_rows: list[dict[str, Any]],
    cal_dir: Path,
    evaluator: WarpProductionEvaluator,
    *,
    label: str,
    seed_base: int,
    primary_budget: int = 16,
    max_budget: int = 24,
    r_surface_um: float = 28.9025,
) -> list[dict[str, Any]]:
    cases_dir = cal_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    t_sub = time.perf_counter()

    for idx, row in enumerate(subset_rows):
        cid = row["case_id"]
        cpath = cases_dir / f"{cid}.json"
        existing_hist = None

        if cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            b = cached.get("best")
            if b is not None and cached.get("best_joint_score", 99.0) <= 1.0:
                res_b = b["result"]
                if (not res_b.get("over_6000K", False)) and float(res_b.get("inversion_K", 0.0)) <= 200.0:
                    print(f"  [{label} {idx+1:02d}/{len(subset_rows)}] {cid:10s} | RESUMED (S={cached['best_joint_score']:.3f}, evals={cached['n_evaluations']})")
                    cal_out = cached
                else:
                    existing_hist = cached.get("history", [])
                    cal_out = None
            elif len(cached.get("history", [])) >= max_budget:
                print(f"  [{label} {idx+1:02d}/{len(subset_rows)}] {cid:10s} | RESUMED max_budget (S={cached.get('best_joint_score')})")
                cal_out = cached
            else:
                existing_hist = cached.get("history", [])
                cal_out = None
        else:
            cal_out = None

        if cal_out is None:
            cal_out = calibrate_case_composite_forward(
                lambda prm, _r=row: evaluator.evaluate_once(_r, prm),
                row,
                r_surface_um=r_surface_um,
                seed=seed_base + idx * 17,
                n_initial=8,
                n_local_warm=4,
                primary_budget=primary_budget,
                max_budget=max_budget,
                existing_history=existing_hist,
            )
            cpath.write_text(json.dumps(_native(cal_out), ensure_ascii=False, indent=2), encoding="utf-8")

        best = cal_out["best"]
        res = best["result"]
        prm = best["params"]
        srow = {
            "case_id": cid,
            "P_W": row["P_W"],
            "V_mm_s": row["V_mm_s"],
            "W_target_um": round(row["W_um"], 3),
            "D_target_um": round(row["D_um"], 3),
            "W_pred_um": round(float(res["W_pred_um"]), 3),
            "D_pred_um": round(float(res["D_pred_um"]), 3),
            "errW_pct": round(float(res["errW_pct"]), 3),
            "errD_pct": round(float(res["errD_pct"]), 3),
            "errProf_pct": round(float(res["errProf_pct"]), 3),
            "best_joint_score": round(float(cal_out["best_joint_score"]), 4),
            "pass_all": bool(cal_out["best_joint_score"] <= 1.0 and not res["over_6000K"] and float(res["inversion_K"]) <= 200.0),
            "eta": round(float(prm["eta"]), 5),
            "chi": round(float(prm["chi"]), 5),
            "H_um": round(float(prm["H_um"]), 3),
            "kappa_v": round(float(prm["kappa_v"]), 4),
            "fill_sim": round(float(res["fill_sim"]), 4),
            "fill_target": round(float(res["fill_target"]), 4),
            "T_cell_K": round(float(res["T_cell_K"]), 1),
            "T_surf_K": round(float(res["T_surf_K"]), 1),
            "inversion_K": round(float(res["inversion_K"]), 1),
            "over_6000K": bool(res["over_6000K"]),
            "n_evaluations": int(cal_out["n_evaluations"]),
            "n_failed": int(cal_out["n_failed"]),
            "first_hit": cal_out["first_all_threshold_hit_attempt"],
            "stopped_reason": cal_out["stopped_reason"],
        }
        summary_rows.append(srow)
        print(
            f"  [{label} {idx+1:02d}/{len(subset_rows)}] {cid:10s} | evals={srow['n_evaluations']:2d} (fail={srow['n_failed']}) | "
            f"eW={srow['errW_pct']:+5.2f}%, eD={srow['errD_pct']:+5.2f}%, prof={srow['errProf_pct']:5.2f}% (S={srow['best_joint_score']:.3f}) | "
            f"Tc={srow['T_cell_K']:.0f}K Ts={srow['T_surf_K']:.0f}K | pass={srow['pass_all']}"
        )

    _write_csv(cal_dir / "calibration_summary.csv", summary_rows)
    n_pass = sum(1 for r in summary_rows if r["pass_all"])
    n_evals = sum(r["n_evaluations"] for r in summary_rows)
    n_fail = sum(r["n_failed"] for r in summary_rows)
    n_over = sum(1 for r in summary_rows if r["over_6000K"])
    n_inv = sum(1 for r in summary_rows if r["inversion_K"] > 200.0)
    print(
        f"[STEP 1 - {label}] Complete in {time.perf_counter()-t_sub:.1f}s | Pass={n_pass}/{len(summary_rows)} | "
        f"Total evals={n_evals} (avg {n_evals/len(summary_rows):.2f}/case, fail={n_fail}) | >6000K={n_over}, inv>200K={n_inv}"
    )
    return summary_rows


def step1_calibrate_outer59(
    splits: dict[str, Any],
    out_dir: Path,
    evaluator: WarpProductionEvaluator,
    *,
    primary_budget: int = 16,
    max_budget: int = 24,
    r_surface_um: float = 28.9025,
) -> dict[str, Any]:
    print("\n==================== STEP 1: OUTER-59 CALIBRATION (STRICT 5%/5%/10%) ====================")
    s47 = _calibrate_subset(
        splits["t47"], out_dir / "cal_train47", evaluator,
        label="Train-47", seed_base=34001, primary_budget=primary_budget, max_budget=max_budget, r_surface_um=r_surface_um,
    )
    s12 = _calibrate_subset(
        splits["v12"], out_dir / "cal_val12", evaluator,
        label="Val-12", seed_base=34501, primary_budget=primary_budget, max_budget=max_budget, r_surface_um=r_surface_um,
    )
    return {"train47_cal": s47, "val12_cal": s12}


# ==============================================================================
# STEP 2: TRAIN-47 5-FOLD CV — M2 vs. M4-v2 SIDE-BY-SIDE (THREE-TRACK OUTPUT)
# ==============================================================================
def _flatten_eval_row(res: dict[str, Any], *, model_name: str, fold: int | None = None) -> dict[str, Any]:
    prm = res["params"]
    flat = {
        "model": model_name,
        "case_id": res["case_id"],
        "P_W": res["P_W"],
        "V_mm_s": res["V_mm_s"],
        "status": res["status"],
        "regime": res.get("regime", ""),
        "DW_target": round(res.get("DW_target", 0.0), 4),
        "cpu_infer_ms": res.get("cpu_infer_ms", 0.0),
        "eta": round(prm["eta"], 4),
        "chi": round(prm["chi"], 4),
        "H_um": round(prm["H_um"], 2),
        "kappa_v": round(prm["kappa_v"], 3),
    }
    if fold is not None:
        flat["fold"] = fold
    if res["status"] == "complete":
        enrich_three_track_flags(res)
        flat.update({
            "W_target_um": round(res["W_target_um"], 2),
            "W_pred_um": round(res["W_pred_um"], 2),
            "abs_errW_um": round(res["abs_errW_um"], 2),
            "errW_pct": round(res["errW_pct"], 2),
            "D_target_um": round(res["D_target_um"], 2),
            "D_pred_um": round(res["D_pred_um"], 2),
            "abs_errD_um": round(res["abs_errD_um"], 2),
            "errD_pct": round(res["errD_pct"], 2),
            "errProf_pct": round(res["errProf_pct"], 2),
            "joint_score": round(res["joint_score"], 4),
            "pass_W5": res["pass_W5"],
            "pass_D5": res["pass_D5"],
            "pass_D10": res["pass_D10"],
            "pass_prof10": res["pass_prof10"],
            "pass_double5": res["pass_double5"],
            "pass_double10": res["pass_double10"],
            "pass_all": res["pass_all"],
            "pass_W_hybrid": res["pass_W_hybrid"],
            "pass_D_hybrid": res["pass_D_hybrid"],
            "pass_double_hybrid": res["pass_double_hybrid"],
            "pass_all_hybrid": res["pass_all_hybrid"],
            "fill_sim": round(res["fill_sim"], 3),
            "fill_target": round(res["fill_target"], 3),
            "T_cell_K": round(res["T_cell_K"], 1),
            "T_surf_K": round(res["T_surf_K"], 1),
            "inversion_K": round(res["inversion_K"], 1),
            "over_6000K": res["over_6000K"],
            "solve_time_s": round(res["solve_time_s"], 3),
        })
    return flat


def step2_train47_5fold_cv(
    splits: dict[str, Any],
    out_dir: Path,
    evaluator: WarpProductionEvaluator,
    *,
    r_surface_um: float = 28.9025,
    maxiter_m4v2: int = 350,
) -> dict[str, Any]:
    print("\n==================== STEP 2: TRAIN-47 5-FOLD CV (M2 vs. M4-v2) ====================")
    t47_by_id = {r["case_id"]: r for r in splits["t47"]}
    t47_ids = set(t47_by_id.keys())
    fold_by_id = splits["fold_by_id"]

    optima47, traj47 = load_stage21_training_archive(out_dir / "cal_train47", t47_ids, t47_by_id)
    print(f"Loaded Clean Train-47 archive: {len(optima47)} optima, {len(traj47)} unique Warp trajectories.")

    cv_dir = out_dir / "cv_train47_5fold"
    cv_dir.mkdir(parents=True, exist_ok=True)
    models_dir = cv_dir / "fold_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results_by_model: dict[str, list[dict[str, Any]]] = {
        "M2_ridge_aligned_gp": [],
        "M4v2_residual_e2e_physics_map": [],
    }
    flat_all: list[dict[str, Any]] = []
    fold_reports: list[dict[str, Any]] = []
    t_cv = time.perf_counter()

    for fold in sorted(set(fold_by_id.values())):
        heldout_ids = sorted([cid for cid, fid in fold_by_id.items() if fid == fold])
        fit_ids = t47_ids - set(heldout_ids)
        assert fit_ids.isdisjoint(set(heldout_ids))

        fit_opt = [r for r in optima47 if r["case_id"] in fit_ids]
        fit_traj = [r for r in traj47 if r["case_id"] in fit_ids]

        tf0 = time.perf_counter()
        fwd6d = GlobalForwardSurrogate6D().fit(fit_traj)
        m2_model = InFoldM2Anchor(r_surface_um=r_surface_um).fit(fit_opt, fwd6d)
        m4v2_model = ResidualAnchoredPhysicsFieldPredictor(
            field_ls=1.6, var_weight=3.0, contour_weight=1.40, depth_weight=1.35, r_surface_um=r_surface_um
        ).fit(fit_opt, fwd6d, m2_anchor=m2_model, maxiter=maxiter_m4v2)
        fit_s = time.perf_counter() - tf0
        m4v2_model.save(models_dir / f"M4v2_fold{fold:02d}.pkl")

        fd = m4v2_model.fit_diagnostics
        print(
            f"\n--- Fold {fold:02d} (fit={len(fit_opt)}/{len(fit_traj)} trajs, heldout={len(heldout_ids)}) "
            f"| fit={fit_s:.1f}s | M4v2 conv={fd['success']} (nit={fd['nit']}) | in-fold |eD|={fd['in_fold_mean_abs_eD_pct']}% ---"
        )
        fold_reports.append({
            "fold": fold,
            "n_fit_cases": len(fit_opt),
            "n_fit_trajectories": len(fit_traj),
            "n_heldout_cases": len(heldout_ids),
            "fit_wall_s": round(fit_s, 2),
            "m4v2_fit_diagnostics": fd,
        })

        for cid in heldout_ids:
            row = t47_by_id[cid]
            for mname, mdl in (
                ("M2_ridge_aligned_gp", m2_model),
                ("M4v2_residual_e2e_physics_map", m4v2_model),
            ):
                tp = time.perf_counter()
                prm = mdl.predict_params(row["P_W"], row["V_mm_s"])
                infer_ms = (time.perf_counter() - tp) * 1000.0
                res = evaluator.evaluate_once(row, prm)
                res["fold"] = fold
                res["cpu_infer_ms"] = round(infer_ms, 3)
                results_by_model[mname].append(res)
                flat_all.append(_flatten_eval_row(res, model_name=mname, fold=fold))
            r_m2 = results_by_model["M2_ridge_aligned_gp"][-1]
            r_m4 = results_by_model["M4v2_residual_e2e_physics_map"][-1]
            print(
                f"  {cid:10s} | M2  : eW={r_m2['errW_pct']:+5.2f}%, eD={r_m2['errD_pct']:+5.2f}% ({r_m2['abs_errD_um']:.2f}um), prof={r_m2['errProf_pct']:5.2f}% [S={r_m2['pass_all']}, H={r_m2['pass_all_hybrid']}]"
                f" || M4v2: eW={r_m4['errW_pct']:+5.2f}%, eD={r_m4['errD_pct']:+5.2f}% ({r_m4['abs_errD_um']:.2f}um), prof={r_m4['errProf_pct']:5.2f}% [S={r_m4['pass_all']}, H={r_m4['pass_all_hybrid']}]"
            )

    summary_rows: list[dict[str, Any]] = []
    for mname in ("M2_ridge_aligned_gp", "M4v2_residual_e2e_physics_map"):
        summary_rows.extend(build_breakdown_summaries(results_by_model[mname], model_name=mname, all_label="ALL_TRAIN_47_5FOLD"))

    flat_all.sort(key=lambda r: (r["model"], r["P_W"], r["V_mm_s"], r["case_id"]))
    _write_csv(cv_dir / "cv_predictions_m2_vs_m4v2.csv", flat_all)
    _write_csv(cv_dir / "cv_metrics_three_track.csv", summary_rows)

    cv_payload = {
        "protocol": "stage34_clean73_train47_5fold_cv_m2_vs_m4v2",
        "archive_provenance": (
            "Step 1 calibration trajectories use scaling laws refitted on the revised clean Train-47 "
            "to set the initial search bounds. Step 2 refits the surrogates, D_est scaling law, and "
            "residual field strictly within each training fold."
        ),
        "excluded_datasets": ["inner_validation_12", "holdout_14"],
        "hybrid_floor_um": DEFAULT_HYBRID_FLOOR_UM,
        "total_wall_s": round(time.perf_counter() - t_cv, 2),
        "n_folds_m4v2_converged": sum(1 for fr in fold_reports if fr["m4v2_fit_diagnostics"]["success"]),
        "metrics_summary": summary_rows,
        "fold_reports": fold_reports,
        "detailed_results": results_by_model,
    }
    (cv_dir / "cv_summary.json").write_text(json.dumps(_native(cv_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return cv_payload


# ==============================================================================
# STEP 3: OUTER-59 -> SEALED HOLDOUT-14 BLIND TEST (M0 / M1 / M2 / M4-v2)
# ==============================================================================
def step3_outer59_to_holdout14(
    splits: dict[str, Any],
    out_dir: Path,
    evaluator: WarpProductionEvaluator,
    *,
    r_surface_um: float = 28.9025,
    maxiter_m4v2: int = 350,
) -> dict[str, Any]:
    print("\n==================== STEP 3: OUTER-59 -> HOLDOUT-14 BLIND TEST ====================")
    outer59_list = splits["t47"] + splits["v12"]
    outer59_by_id = {r["case_id"]: r for r in outer59_list}
    outer59_ids = set(outer59_by_id.keys())
    h14_list = splits["h14"]
    h14_ids = {r["case_id"] for r in h14_list}
    assert outer59_ids.isdisjoint(h14_ids) and len(outer59_ids) == 59 and len(h14_ids) == 14

    optima59, traj59 = load_multi_archive_training_data(
        [out_dir / "cal_train47", out_dir / "cal_val12"], outer59_ids, outer59_by_id
    )
    print(f"Loaded Clean Outer-59 archive: {len(optima59)} optima, {len(traj59)} unique Warp trajectories.")

    h14_dir = out_dir / "blind_holdout14"
    h14_dir.mkdir(parents=True, exist_ok=True)
    models_dir = h14_dir / "outer59_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    fwd6d = GlobalForwardSurrogate6D().fit(traj59)
    m0 = CleanM0M1Predictor("M0_indep_4gp", r_surface_um=r_surface_um).fit(optima59)
    m1 = CleanM0M1Predictor("M1_coupled_4gp", r_surface_um=r_surface_um).fit(optima59)
    m2 = InFoldM2Anchor(r_surface_um=r_surface_um).fit(optima59, fwd6d)
    m4v2 = ResidualAnchoredPhysicsFieldPredictor(
        field_ls=1.6, var_weight=3.0, contour_weight=1.40, depth_weight=1.35, r_surface_um=r_surface_um
    ).fit(optima59, fwd6d, m2_anchor=m2, maxiter=maxiter_m4v2)
    fit_s = time.perf_counter() - t0
    m4v2.save(models_dir / "M4v2_outer59.pkl")
    print(f"Fitted Outer-59 models (M0/M1/M2/M4-v2) in {fit_s:.1f}s | M4v2 conv={m4v2.fit_diagnostics['success']} (nit={m4v2.fit_diagnostics['nit']})")

    model_map = {
        "M0_indep_4gp": m0,
        "M1_coupled_4gp": m1,
        "M2_ridge_aligned_gp": m2,
        "M4v2_residual_e2e_physics_map": m4v2,
    }
    detailed: dict[str, list[dict[str, Any]]] = {k: [] for k in model_map}
    flat_rows: list[dict[str, Any]] = []

    for mname, mdl in model_map.items():
        print(f"\n--- Evaluating {mname} on Holdout-14 (14 single-shot Warp GPU runs) ---")
        for row in h14_list:
            tp = time.perf_counter()
            prm = mdl.predict_params(row["P_W"], row["V_mm_s"])
            infer_ms = (time.perf_counter() - tp) * 1000.0
            res = evaluator.evaluate_once(row, prm)
            res["cpu_infer_ms"] = round(infer_ms, 3)
            detailed[mname].append(res)
            flat_rows.append(_flatten_eval_row(res, model_name=mname))
            print(
                f"  {row['case_id']:10s} | W={res['W_pred_um']:6.2f} ({res['errW_pct']:+5.2f}%, {res['abs_errW_um']:.2f}um) | "
                f"D={res['D_pred_um']:6.2f} ({res['errD_pct']:+5.2f}%, {res['abs_errD_um']:.2f}um) | "
                f"prof={res['errProf_pct']:5.2f}% | Strict={res['pass_all']} Hybrid={res['pass_all_hybrid']} | Tc={res['T_cell_K']:.0f}K"
            )

    summary_rows: list[dict[str, Any]] = []
    for mname in model_map:
        summary_rows.extend(build_breakdown_summaries(detailed[mname], model_name=mname, all_label="ALL_HOLDOUT_14"))

    _write_csv(h14_dir / "holdout14_predictions_all_models.csv", flat_rows)
    _write_csv(h14_dir / "holdout14_metrics_three_track.csv", summary_rows)

    h14_payload = {
        "protocol": "stage34_clean73_outer59_to_holdout14_blind_test",
        "hybrid_floor_um": DEFAULT_HYBRID_FLOOR_UM,
        "outer59_fit_s": round(fit_s, 2),
        "m4v2_outer59_diagnostics": m4v2.fit_diagnostics,
        "metrics_summary": summary_rows,
        "detailed_holdout14": detailed,
    }
    (h14_dir / "holdout14_summary.json").write_text(json.dumps(_native(h14_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return h14_payload


# ==============================================================================
# MASTER MARKDOWN REPORT WRITER
# ==============================================================================
def write_master_report(out_dir: Path, cv_payload: dict[str, Any] | None, h14_payload: dict[str, Any] | None) -> None:
    lines = [
        "# Stage 34: Clean-73 Full Rerun Master Report (Scheme 2 Three-Track Protocol)",
        "",
        f"- **Hybrid Resolution Floor**: `max(5%, 0.5*dz = {DEFAULT_HYBRID_FLOOR_UM} um)` (identical to strict 5% for `D >= 50 um`).",
        "",
    ]

    def _fmt_table(rows: list[dict[str, Any]], title: str) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Model | Subset | N | MAE_W (um) | MAE_D (um) | MAPE_W (%) | MAPE_D (Med %) | Prof L1 (Med %) | Strict W5 / D5 / P10 | **Strict Triple** | **Hybrid Triple (2.5 um)** | >6000K / Inv>200K |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            n = r["n_cases"]
            lines.append(
                f"| `{r['model']}` | `{r['subset']}` | {n} | {r['MAE_W_um']:.2f} | {r['MAE_D_um']:.2f} | "
                f"{r['MAPE_W_pct']:.2f}% | {r['MAPE_D_pct']:.2f}% ({r['Med_APE_D_pct']:.2f}%) | "
                f"{r['Mean_Prof_pct']:.2f}% ({r['Med_Prof_pct']:.2f}%) | "
                f"{r['Strict_W5_cnt']}/{n} / {r['Strict_D5_cnt']}/{n} / {r['Prof10_cnt']}/{n} | "
                f"**{r['Strict_Triple_cnt']}/{n} ({r['Strict_Triple_pct']:.1f}%)** | "
                f"**{r['Hybrid_Triple_cnt']}/{n} ({r['Hybrid_Triple_pct']:.1f}%)** | "
                f"{r['n_over_6000K']} / {r['n_inv_gt_200K']} |"
            )
        lines.append("")

    if cv_payload is not None:
        _fmt_table(cv_payload["metrics_summary"], "Train-47 5-Fold Cross-Validation (M2 vs. M4-v2)")
    if h14_payload is not None:
        _fmt_table(h14_payload["metrics_summary"], "Outer-59 -> Sealed Holdout-14 Zero-Shot Blind Test (M0 / M1 / M2 / M4-v2)")

    rep_path = out_dir / "stage34_master_report.md"
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[REPORT] Saved executive three-track report to: {rep_path}")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 34: Clean-73 Full Rerun Pipeline (Steps 0-3).")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--targets-csv", type=str, default=str(PATCH_DIR / "final_clean_73_targets.csv"))
    parser.add_argument("--fold-csv", type=str, default=str(PATCH_DIR / "train47_5fold_assignment.csv"))
    parser.add_argument("--out-dir", type=str, default="pure-final/stage34_clean73_rerun")
    parser.add_argument("--only-step", type=str, default="all", choices=("all", "0", "1", "2", "3", "23"))
    parser.add_argument("--primary-budget", type=int, default=16)
    parser.add_argument("--max-budget", type=int, default=24)
    parser.add_argument("--maxiter-m4v2", type=int, default=350)
    parser.add_argument("--r-surface-um", type=float, default=28.9025)
    parser.add_argument("--domain-lz-um", type=float, default=400.0)
    args = parser.parse_args()

    root = find_project_root(args.project_root)
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    splits = step0_prepare_splits(Path(args.targets_csv), Path(args.fold_csv), out_dir)
    if args.only_step == "0":
        return

    evaluator = WarpProductionEvaluator(root, r_surface_um=args.r_surface_um, base_lz_um=args.domain_lz_um)
    cv_payload, h14_payload = None, None

    if args.only_step in ("all", "1"):
        step1_calibrate_outer59(
            splits, out_dir, evaluator,
            primary_budget=args.primary_budget, max_budget=args.max_budget, r_surface_um=args.r_surface_um,
        )
    if args.only_step in ("all", "2", "23"):
        cv_payload = step2_train47_5fold_cv(
            splits, out_dir, evaluator, r_surface_um=args.r_surface_um, maxiter_m4v2=args.maxiter_m4v2,
        )
    if args.only_step in ("all", "3", "23"):
        h14_payload = step3_outer59_to_holdout14(
            splits, out_dir, evaluator, r_surface_um=args.r_surface_um, maxiter_m4v2=args.maxiter_m4v2,
        )

    if cv_payload is not None or h14_payload is not None:
        write_master_report(out_dir, cv_payload, h14_payload)

    print(f"\n[DONE] Stage 34 pipeline finished in {(time.perf_counter()-t_start)/60.0:.2f} min -> {out_dir}")


if __name__ == "__main__":
    main()
