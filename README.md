# Cross-regime EC heat source — supplementary material (Ti-6Al-4V LPBF)

Supplementary material for the article **"Cross-regime calibration of a dual-channel heat source with evaporative cooling using a physics-constrained surrogate for laser powder bed fusion"**.

This archive contains the openly shared parts of the workflow: the Ti-6Al-4V (TC4) thermophysical and evaporation cards, the finite-depth dual-channel heat-source model, the multicomponent evaporation boundary closure, material/enthalpy utilities, post-processing helpers, and the source code of the calibration and cross-condition surrogate pipeline (M0–M3).

## Contents

| Path | Description |
|---|---|
| `solver/data/production_materials.json` | Active material manifest (SHA-256 of both cards, enthalpy settings, reference values) |
| `solver/data/tc4_lpbf_thermal_extrapolated_8000K.json` | TC4 thermal card: `cp(T)`, anisotropic `k_xy(T)`, `k_z(T)`, `T_s/T_l`, `L_f`, high-T extension to 6000 K, constant guard band 6000–8000 K |
| `solver/data/tc4_evaporation_extrapolated_8000K.json` | TC4 evaporation card: Ti/Al/V pure-component vapor pressures and vaporization enthalpies (JANAF-NASA branch), extended to 6000 K with a constant-tail guard band to 8000 K |
| `solver/data/tc4_evaporation_extrapolated_6000K.json` | Earlier 6000 K evaporation card kept for guard-policy tests |
| `solver/finite_depth_dual_channel_source_final.py` | Production dual-channel finite-depth heat source: isotropic surface Gaussian ($r_0$, $\chi$, $\eta$) + strictly monotone tapered power volume kernel ($H$, $\kappa_v$, $\beta=1.5$); exact cell-layer weights and top half-cell first-moment correction |
| `solver/materials.py` | Temperature-dependent $k(T)$, $c_p(T)$, isotropic fold $k_{\rm iso}=(2k_{xy}+k_z)/3$, enthalpy $H(T)$ with smooth liquid fraction and inverse lookup $T(H)$ |
| `solver/evaporation.py` | Hertz–Knudsen multi-species surface closure and surface-temperature root solve; 6000 K bracket split policy |
| `solver/production_materials.py` | Hash-checked loader for the active production card pair |
| `solver/metrics.py`, `solver/thermal_history.py` | Cross-section metric helper and cell-centred HDF5 thermal-history writer |
| `solver/tests/` | CPU-only tests: card integrity, enthalpy monotonicity/round-trip, surface-closure root bracketing, guard-band policy |
| `pipeline/` | Calibration and cross-condition surrogate pipeline (Stage-34 "clean-73"): `composite_forward_optimizer.py`, `pilot_optimizer_final.py`, `contour_metrics_final.py`, `three_track_metrics.py`, `cross_case_surrogates_outer59.py` (M0–M2), `m4v2_residual_physics_map.py` (M3), `run_all_stage34_clean73.py` |

**Naming note.** File and directory names retain the internal iteration labels used during development. In particular, `m4v2_residual_physics_map.py` implements the model denoted **M3** in the paper, and "Stage-34" is the internal label of the clean-73 run.

## Not included in this archive

Two components are deliberately withheld and are available from the authors upon reasonable request (or under a research collaboration agreement):

1. **Experimental single-track dataset** — the 73 qualified bare-plate TC4 target contours ($W$, $D$, $p$, $q$), per-track split/error tables, and the 16 cross-sectional micrographs. These are under restricted access while being used in ongoing studies; a Zenodo record with a DOI will be linked here when released.
2. **Optimized GPU-FVM solver implementation** — `warp_solver.py` and its CUDA kernels, runner and diagnostics. The numerical formulation (explicit RK2 finite volume, enthalpy formulation, boundary closure) is described in the article; the source formulation, material cards, evaporation closure and post-processing are in this archive.

As a consequence, `pipeline/` cannot run end-to-end from this archive alone. Running the calibration pipeline requires two external inputs:

- a target table with columns `case_id, P_W, V_mm_s, W_um, D_um, p, q, D_over_W, fill_factor, split` (withheld), and
- an FVM evaluator callable backed by the solver.

The released modules are sufficient to: load and verify the material/evaporation cards, evaluate $k(T)$, $c_p(T)$, $H(T)$, $T(H)$, surface evaporation flux and the surface-closure root, build the dual-channel source weights on any grid, compute contour/profile metrics, and inspect the surrogate/calibration code.

## Material-card notes

- The 6000–8000 K interval is a **numerical guard band**, not an experimentally validated material relation. The card's `physical_validation_to8000K_established` flag is `false`.
- The liquidus thermal conductivity of the production card is ≈28.62 W m⁻¹ K⁻¹, about 22.6 % below the direct electromagnetic-levitation measurement of Watanabe et al. (2025, ≈37.0 W m⁻¹ K⁻¹ near 1928 K); the liquid $c_p$ plateau is 830 J kg⁻¹ K⁻¹.
- 2700–6000 K is a linear (Wiedemann–Franz slope) engineering extrapolation; 6000–8000 K holds $k$ constant at 103.14 W m⁻¹ K⁻¹.
- Node values and provenance metadata are in the card JSON files; the key conductivity nodes are 1878.15 K: 23.241, 1928.15 K: 28.622, 2223.15 K: 34.02, 3000 K: 48.24, 4500 K: 75.69, 6000–8000 K: 103.14 W m⁻¹ K⁻¹ ($k_{\rm iso}$), with $c_p$ = 830 J kg⁻¹ K⁻¹ in the liquid plateau and $\rho_{\rm ref}=4405$ kg m⁻³, $L_f=286$ kJ kg⁻¹, $T_s/T_l=1878.15/1928.15$ K.
- Property sources recorded in the card metadata and used in the article: Boivineau et al. (2006), *Int. J. Thermophys.* 27, 507–529; Mills (2002), *Recommended Values of Thermophysical Properties for Selected Commercial Alloys*; Watanabe et al. (2025), *Int. J. Thermophys.* 46, 52; McClure & Cezairliyan (1992), *Int. J. Thermophys.* 13, 75–81; Milošević & Aleksić (2012), *Int. J. Mater. Res.* 103, 707–714; Mohr et al. (2020), *Adv. Eng. Mater.* 22, 2000169; Strumza et al. (2022), *Addit. Manuf.* 58, 103045.
- Release-copy note: three absolute local filesystem paths in the thermal card's provenance metadata were replaced by their file names; numeric tables are unchanged, and the manifest SHA-256 refers to this release copy.

## Quick check

```bash
pip install -r requirements.txt
python -m pytest solver/tests -q
```

CPU only; no GPU or Warp runtime is required for these tests.

## Pipeline requirements (when the withheld data and solver are available)

`run_all_stage34_clean73.py` expects the Stage-34 target CSV, the fold-assignment CSV and a `--project-root` containing the solver modules. It runs the nested split (Train-47 / Val-12 / Hold-out-14), the M0–M3 comparison, and writes the CV/hold-out metric tables. Model training is done on CPU (scikit-learn GPs; the M3 RKHS residual uses L-BFGS-B); the FVM evaluations during calibration and blinded testing require the withheld GPU solver.

## Licence

- Code (`solver/*.py`, `pipeline/*.py`, tests): MIT — see `LICENSE`.
- Material cards and tables: CC BY 4.0 — see `LICENSE-DATA`.

## Citation

When using these files, please cite the associated article and acknowledge this repository. When using the material cards, please also cite the primary property sources listed above.

## Contact

Questions about the data or code, or requests for the withheld items: open an issue in this repository.
