"""Unified Scheme-2 Three-Track Evaluation Metrics & Warp Single-Shot Evaluator.

Implements the transparent three-track reporting protocol for LPBF melt pools:
  Track 1 (Continuous Physical Accuracy):
      MAE_W (um), MAE_D (um), RMSE_W (um), RMSE_D (um),
      MAPE_W (%), MAPE_D (%), Med_APE_D (%), Signed_eW (%), Signed_eD (%),
      Mean & Median Full-Contour L1 Error (%).
  Track 2 (Strict Relative Gate — unchanged calibration standard):
      |eW| <= 5%,  |eD| <= 5%,  errProf <= 10%  (+ Double-5%, Double-10%, Triple-Gate).
  Track 3 (Resolution-Aware Hybrid Gate — physical floor 0.5*dz = 2.5 um):
      |W_pred - W_exp| <= max(5% * W_exp, 2.5 um),
      |D_pred - D_exp| <= max(5% * D_exp, 2.5 um),
      errProf <= 10%  (+ Hybrid Double, Hybrid Triple-Gate).
      Identical to strict 5% for all D >= 50 um; prevents sub-grid (<0.5 dz)
      quantization artifacts from artificially penalizing shallow pools (14-30 um).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from contour_metrics_final import (
    area_fill_factor,
    clean_depth_width_profile,
    contour_points_um,
    shape_error,
    target_area_fill_factor,
    transverse_section_metrics,
)
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal

DEFAULT_HYBRID_FLOOR_UM = 2.5  # 0.5 * dz at dz = 5.0 um


def choose_safe_lz_um(h_um: float, base_lz_um: float = 400.0, min_buffer_um: float = 160.0) -> float:
    needed = float(h_um) + float(min_buffer_um)
    if needed <= float(base_lz_um):
        return float(base_lz_um)
    return float(math.ceil(needed / 50.0) * 50.0)


def enrich_three_track_flags(rec: dict[str, Any], hybrid_floor_um: float = DEFAULT_HYBRID_FLOOR_UM) -> dict[str, Any]:
    """Attach exact absolute errors & strict/hybrid pass flags to a completed run record."""
    if rec.get("status") != "complete":
        return rec
    w_t = float(rec["W_target_um"])
    w_p = float(rec["W_pred_um"])
    d_t = float(rec["D_target_um"])
    d_p = float(rec["D_pred_um"])
    ew = float(rec["errW_pct"])
    ed = float(rec["errD_pct"])
    ep = float(rec["errProf_pct"])

    abs_dw = abs(w_p - w_t)
    abs_dd = abs(d_p - d_t)
    tol_w = max(0.05 * w_t, float(hybrid_floor_um))
    tol_d = max(0.05 * d_t, float(hybrid_floor_um))

    rec["abs_errW_um"] = abs_dw
    rec["abs_errD_um"] = abs_dd
    rec["pass_W5"] = abs(ew) <= 5.0
    rec["pass_D5"] = abs(ed) <= 5.0
    rec["pass_D10"] = abs(ed) <= 10.0
    rec["pass_prof10"] = ep <= 10.0
    rec["pass_double5"] = rec["pass_W5"] and rec["pass_D5"]
    rec["pass_double10"] = (abs(ew) <= 10.0) and (abs(ed) <= 10.0)
    rec["pass_all"] = rec["pass_W5"] and rec["pass_D5"] and rec["pass_prof10"]

    rec["pass_W_hybrid"] = abs_dw <= tol_w
    rec["pass_D_hybrid"] = abs_dd <= tol_d
    rec["pass_double_hybrid"] = rec["pass_W_hybrid"] and rec["pass_D_hybrid"]
    rec["pass_all_hybrid"] = rec["pass_W_hybrid"] and rec["pass_D_hybrid"] and rec["pass_prof10"]
    return rec


def summarize_three_track(
    rows: list[dict[str, Any]],
    *,
    model_name: str,
    subset_name: str,
    hybrid_floor_um: float = DEFAULT_HYBRID_FLOOR_UM,
) -> dict[str, Any]:
    """Compute complete Three-Track aggregate summary for a model/subset."""
    good = [enrich_three_track_flags(dict(r), hybrid_floor_um) for r in rows if r.get("status") == "complete"]
    n = len(rows)
    if not good:
        return {"model": model_name, "subset": subset_name, "n_cases": n, "n_complete": 0, "n_failed": n}

    ew = np.array([r["errW_pct"] for r in good], dtype=float)
    ed = np.array([r["errD_pct"] for r in good], dtype=float)
    ep = np.array([r["errProf_pct"] for r in good], dtype=float)
    aw = np.array([r["abs_errW_um"] for r in good], dtype=float)
    ad = np.array([r["abs_errD_um"] for r in good], dtype=float)
    sc = np.array([r["joint_score"] for r in good], dtype=float)
    chis = np.array([r["params"]["chi"] for r in good], dtype=float)

    n_g = len(good)
    p_all = sum(1 for r in good if r["pass_all"])
    p_all_hyb = sum(1 for r in good if r["pass_all_hybrid"])
    p_d5 = sum(1 for r in good if r["pass_D5"])
    p_d_hyb = sum(1 for r in good if r["pass_D_hybrid"])
    p_w5 = sum(1 for r in good if r["pass_W5"])
    p_w_hyb = sum(1 for r in good if r["pass_W_hybrid"])
    p_prof = sum(1 for r in good if r["pass_prof10"])
    p_dbl5 = sum(1 for r in good if r["pass_double5"])
    p_dbl10 = sum(1 for r in good if r["pass_double10"])
    p_dbl_hyb = sum(1 for r in good if r["pass_double_hybrid"])

    return {
        "model": model_name,
        "subset": subset_name,
        "n_cases": n,
        "n_complete": n_g,
        "n_failed": n - n_g,
        # Track 1: Absolute (um) & Relative (%) continuous accuracy
        "MAE_W_um": round(float(np.mean(aw)), 2),
        "RMSE_W_um": round(float(np.sqrt(np.mean(aw ** 2))), 2),
        "MAE_D_um": round(float(np.mean(ad)), 2),
        "RMSE_D_um": round(float(np.sqrt(np.mean(ad ** 2))), 2),
        "MAPE_W_pct": round(float(np.mean(np.abs(ew))), 2),
        "Med_APE_W_pct": round(float(np.median(np.abs(ew))), 2),
        "MAPE_D_pct": round(float(np.mean(np.abs(ed))), 2),
        "Med_APE_D_pct": round(float(np.median(np.abs(ed))), 2),
        "Signed_eW_pct": round(float(np.mean(ew)), 2),
        "Signed_eD_pct": round(float(np.mean(ed)), 2),
        "Mean_Prof_pct": round(float(np.mean(ep)), 2),
        "Med_Prof_pct": round(float(np.median(ep)), 2),
        "Mean_Joint_S": round(float(np.mean(sc)), 4),
        # Track 2: Strict 5% / 5% / 10%
        "Strict_W5_cnt": p_w5,
        "Strict_D5_cnt": p_d5,
        "Strict_D10_cnt": sum(1 for r in good if r["pass_D10"]),
        "Prof10_cnt": p_prof,
        "Strict_Double5_cnt": p_dbl5,
        "Strict_Double10_cnt": p_dbl10,
        "Strict_Triple_cnt": p_all,
        "Strict_Triple_pct": round(100.0 * p_all / n_g, 1),
        # Track 3: Resolution-Aware Hybrid max(5%, 2.5 um)
        "Hybrid_floor_um": float(hybrid_floor_um),
        "Hybrid_W_cnt": p_w_hyb,
        "Hybrid_D_cnt": p_d_hyb,
        "Hybrid_Double_cnt": p_dbl_hyb,
        "Hybrid_Triple_cnt": p_all_hyb,
        "Hybrid_Triple_pct": round(100.0 * p_all_hyb / n_g, 1),
        # Physical & thermal health
        "Mean_chi": round(float(np.mean(chis)), 3),
        "n_chi_lt_015": int(np.sum(chis < 0.15)),
        "n_over_6000K": sum(1 for r in good if r["over_6000K"]),
        "n_inv_gt_200K": sum(1 for r in good if r["inversion_K"] > 200.0),
        "max_T_cell_K": round(float(np.max([r["T_cell_K"] for r in good])), 1),
        "max_T_surf_K": round(float(np.max([r["T_surf_K"] for r in good])), 1),
        "mean_cpu_infer_ms": round(float(np.mean([r.get("cpu_infer_ms", 0.0) for r in good])), 3),
        "total_solve_s": round(float(sum(r.get("solve_time_s", 0.0) for r in good)), 2),
    }


def build_breakdown_summaries(
    rows: list[dict[str, Any]],
    *,
    model_name: str,
    all_label: str,
    hybrid_floor_um: float = DEFAULT_HYBRID_FLOOR_UM,
) -> list[dict[str, Any]]:
    out = [summarize_three_track(rows, model_name=model_name, subset_name=all_label, hybrid_floor_um=hybrid_floor_um)]
    for reg in ("conduction", "transition"):
        sub = [r for r in rows if r.get("regime") == reg]
        if sub:
            out.append(summarize_three_track(sub, model_name=model_name, subset_name=f"regime_{reg}", hybrid_floor_um=hybrid_floor_um))
    sh = [r for r in rows if r.get("status") == "complete" and float(r["D_target_um"]) < 30.0]
    dp = [r for r in rows if r.get("status") == "complete" and float(r["D_target_um"]) >= 30.0]
    if sh:
        out.append(summarize_three_track(sh, model_name=model_name, subset_name="depth_shallow_lt30um", hybrid_floor_um=hybrid_floor_um))
    if dp:
        out.append(summarize_three_track(dp, model_name=model_name, subset_name="depth_deep_ge30um", hybrid_floor_um=hybrid_floor_um))
    return out


class WarpProductionEvaluator:
    """Frozen Stage 21 production Warp GPU evaluator (zero solver modifications)."""

    def __init__(self, project_root: Path, *, r_surface_um: float = 28.9025, base_lz_um: float = 400.0) -> None:
        solver_dir = project_root / "Solver_runner/Solver"
        if str(solver_dir) not in sys.path:
            sys.path.insert(0, str(solver_dir))
        from production_materials import load_production_materials
        from warp_solver import WarpThermalSolver
        import warp as wp

        self.Solver = WarpThermalSolver
        self.wp = wp
        self.material, self.evaporation, self.production_profile = load_production_materials()
        eval_cfg_path = project_root / "pure-final/stage4_warp_interface/evaluation_configuration.json"
        self.numerics = json.loads(eval_cfg_path.read_text(encoding="utf-8"))
        self.r_surface_um = float(r_surface_um)
        self.base_lz_um = float(base_lz_um)

    def evaluate_once(self, row: dict[str, Any], params: dict[str, float]) -> dict[str, Any]:
        started = time.perf_counter()
        source, solver = None, None
        lz_um = choose_safe_lz_um(params["H_um"], base_lz_um=self.base_lz_um)
        domain_um = [
            float(self.numerics["domain_um"][0]),
            float(self.numerics["domain_um"][1]),
            lz_um,
        ]
        try:
            config = {
                "predicted_at_this_case": {
                    "eta": float(params["eta"]),
                    "chi": float(params["chi"]),
                    "H_um": float(params["H_um"]),
                    "kappa_v": float(params["kappa_v"]),
                },
                "fixed_params": {
                    "surface_radius_um": self.r_surface_um,
                    "a_x_um": self.r_surface_um,
                    "depth_kernel": "taper_power",
                    "kernel_param": 1.5,
                },
            }
            grid_um = float(self.numerics["grid_um"])
            spacing = grid_um * 1e-6
            shape = [int(round(dim / grid_um)) for dim in domain_um]
            source = FiniteDepthDualChannelSourceFinal(
                float(row["P_W"]), config, spacing, spacing, spacing, *shape
            )
            solver = self.Solver(
                material=self.material,
                source=source,
                nx=shape[0],
                ny=shape[1],
                nz=shape[2],
                dx=spacing,
                dy=spacing,
                dz=spacing,
                start_x_um=self.numerics["start_x_um"],
                section_distances_um=tuple(self.numerics["section_distances_um"]),
                device="cuda:0",
                evaporation=self.evaporation,
            )
            t0 = time.perf_counter()
            result = solver.run_simulation(
                speed_mm_s=float(row["V_mm_s"]),
                scan_length_um=self.numerics["scan_length_um"],
                dt_us=self.numerics["dt_us"],
                substeps=self.numerics["substeps"],
                energy_diagnostics=False,
                temperature_diagnostics=True,
            )
            solver_call_s = time.perf_counter() - t0

            sections = []
            for j, distance in enumerate(solver.section_distances):
                env = transverse_section_metrics(
                    solver.ny,
                    solver.nz,
                    solver.dy,
                    solver.dz,
                    source.ly,
                    source.lz,
                    result["section_peaks"][j],
                    self.material.T_solidus,
                    surface_temperature=result["section_face_peaks"][j],
                    y_symmetry=True,
                )
                sections.append((distance, env))
            section, best = max(sections, key=lambda x: x[1]["D_um"])
            w, d = float(best["W_surface_um"]), float(best["D_um"])
            if w <= 0.0 or d <= 0.0:
                raise ValueError("No nonzero solidus melt envelope")

            w_tgt = float(row["W_um"])
            d_tgt = float(row["D_um"])
            p_tgt = float(row["p"])
            q_tgt = float(row["q"])
            dw_tgt = d_tgt / w_tgt
            regime = "conduction" if dw_tgt < 0.50 else ("transition" if dw_tgt < 1.00 else "keyhole")

            e_w = 100.0 * (w / w_tgt - 1.0)
            e_d = 100.0 * (d / d_tgt - 1.0)
            contour = shape_error(best["profile_depth_um"], best["profile_width_um"], row, d_sim_um=d)
            t_cell = float(result["max_cell_T_K"])
            t_surf = float(result["max_surface_T_K"])
            joint_s = max(abs(e_w) / 5.0, abs(e_d) / 5.0, contour / 10.0)

            dc, wc = clean_depth_width_profile(best["profile_depth_um"], best["profile_width_um"], d_true_um=d)
            w_slices = {
                s_k: float(np.interp(frac * d, dc, wc))
                for s_k, frac in (("w25", 0.25), ("w50", 0.50), ("w75", 0.75), ("w90", 0.90))
            }
            r_sim = {
                f"r{s_k[1:]}": float(np.clip(val / w, 0.0, 1.15))
                for s_k, val in w_slices.items()
            }
            r_tgt = {
                s_k: float(max(0.0, 1.0 - (frac ** (1.0 / q_tgt))) ** (1.0 / p_tgt))
                for s_k, frac in (("r25", 0.25), ("r50", 0.50), ("r75", 0.75), ("r90", 0.90))
            }

            rec = {
                "status": "complete",
                "case_id": row["case_id"],
                "P_W": float(row["P_W"]),
                "V_mm_s": float(row["V_mm_s"]),
                "DW_target": dw_tgt,
                "regime": regime,
                "domain_lz_um": lz_um,
                "params": config["predicted_at_this_case"],
                "W_target_um": w_tgt,
                "W_pred_um": w,
                "D_target_um": d_tgt,
                "D_pred_um": d,
                "p_target": p_tgt,
                "q_target": q_tgt,
                "errW_pct": e_w,
                "errD_pct": e_d,
                "errProf_pct": contour,
                "objectives": [abs(e_w), abs(e_d), contour],
                "joint_score": joint_s,
                "fill_sim": area_fill_factor(best),
                "fill_target": target_area_fill_factor(p_tgt, q_tgt),
                "q_surf_GW_m2": source.surface_peak_flux_GW_m2(),
                "I_vol_GW_s05_m2": source.volume_line_intensity_GW_s05_m2(float(row["V_mm_s"])),
                "max_cell_T_K": t_cell,
                "max_surface_T_K": t_surf,
                "T_cell_K": t_cell,
                "T_surf_K": t_surf,
                "inversion_K": t_cell - t_surf,
                "over_6000K": max(t_cell, t_surf) > 6000.0,
                "forward_observables": {
                    "W": w, "D": d,
                    "w25": w_slices["w25"], "w50": w_slices["w50"],
                    "w75": w_slices["w75"], "w90": w_slices["w90"],
                    "T_c": t_cell, "T_s": t_surf,
                },
                "r25_sim": r_sim["r25"], "r25_target": r_tgt["r25"],
                "r50_sim": r_sim["r50"], "r50_target": r_tgt["r50"],
                "r75_sim": r_sim["r75"], "r75_target": r_tgt["r75"],
                "r90_sim": r_sim["r90"], "r90_target": r_tgt["r90"],
                "best_section_um": float(section),
                "solve_time_s": float(result["solve_time_s"]),
                "solver_call_s": solver_call_s,
                "elapsed_s": time.perf_counter() - started,
                "contour_y_depth_um": contour_points_um(best),
            }
            return enrich_three_track_flags(rec)
        except Exception as exc:
            return {
                "status": "failed",
                "case_id": row["case_id"],
                "P_W": float(row["P_W"]),
                "V_mm_s": float(row["V_mm_s"]),
                "params": dict(params),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_s": time.perf_counter() - started,
            }
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")
