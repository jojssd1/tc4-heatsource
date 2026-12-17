"""Frozen Production Dual-Channel Heat Source (V2-Final: taper_power beta=1.5).

100% drop-in compatible with Solver_runner/Solver/warp_solver.py (zero CUDA kernel edits).

Frozen physical specification:
1. Surface channel: isotropic circular Gaussian locked to CARMAN HAAS beam profiler
   measured 1/e^2 intensity radius:
       r_surface_um = 28.9025 um  (D_%pk = 57.805 um; D_4sigma = 61.305 um, ellip = 0.90-0.93)
       q_surf(x, y) = [2 * chi * eta * P / (pi * r0^2)] * exp(-2*((x - x0)^2 + y^2) / r0^2)
2. Volume channel: finite-depth strictly-monotone tapered power kernel on d in [0, H]:
       g(d; H) = ((beta + 1) / H) * (1 - d / H)^beta,   beta = 1.5 (frozen default)
       a_x = r0 = 28.9025 um,   a_y = kappa_v * r0
   - Strictly non-increasing -> no artificial buried heat peak.
   - Zero heat deposition for d > H -> zero solid-substrate tail leakage (clean HAZ
     temperature gradients for sequential FEA thermo-mechanical coupling) and ~1.9x GPU
     speedup at Lz = 400 um.
   - Exact analytical cell-layer weights (`depth_weights`) and exact analytical Kirchhoff
     top half-cell first-moment correction (`moment_per_area_factor`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf


VALID_DEPTH_KERNELS = ("taper_power", "trunc_exp", "flattop_poly")
DEFAULT_KERNEL_PARAMS = {
    "taper_power": 1.5,
    "trunc_exp": 3.0,
    "flattop_poly": 3.0,
}


class FiniteDepthDualChannelSourceFinal:
    """Frozen production finite-depth monotonic dual-channel heat source."""

    model_id = "pure3_finite_depth_dual_channel_v2_final"
    default_measured_spot_radius_um = 28.9025
    default_depth_kernel = "taper_power"
    default_kernel_param = 1.5

    def __init__(
        self,
        power_w: float,
        config_path: str | Path | dict[str, Any],
        dx: float,
        dy: float,
        dz: float,
        nx: int,
        ny: int,
        nz: int,
        *,
        kappa_v: float | None = None,
        r_surface_um: float | None = None,
        depth_kernel: str | None = None,
        kernel_param: float | None = None,
    ) -> None:
        self.power_w = float(power_w)
        if isinstance(config_path, dict):
            cfg = config_path
        else:
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

        predicted = cfg.get("predicted_at_this_case", {})
        fixed = cfg.get("fixed_params", {})

        self.eta = self._required_float(predicted, "eta")
        self.chi = self._required_float(predicted, "chi")

        h_um = predicted.get("H_um", fixed.get("H_um"))
        if h_um is None:
            raise ValueError("H_um is required in predicted_at_this_case or fixed_params")
        self.H_um = float(h_um)

        self.depth_kernel = str(
            depth_kernel
            if depth_kernel is not None
            else fixed.get("depth_kernel", self.default_depth_kernel)
        )
        if self.depth_kernel not in VALID_DEPTH_KERNELS:
            raise ValueError(
                f"Unknown depth_kernel '{self.depth_kernel}'; expected one of {VALID_DEPTH_KERNELS}"
            )
        if kernel_param is not None:
            self.kernel_param = float(kernel_param)
        elif "kernel_param" in fixed:
            self.kernel_param = float(fixed["kernel_param"])
        else:
            self.kernel_param = float(DEFAULT_KERNEL_PARAMS[self.depth_kernel])

        if r_surface_um is not None:
            self.surface_radius_um = float(r_surface_um)
        else:
            self.surface_radius_um = float(
                fixed.get("surface_radius_um", self.default_measured_spot_radius_um)
            )
        self.volume_scan_radius_um = float(fixed.get("a_x_um", self.surface_radius_um))

        if kappa_v is not None:
            self.kappa_v = float(kappa_v)
        elif "kappa_v" in predicted:
            self.kappa_v = float(predicted["kappa_v"])
        elif "volume_transverse_kappa" in fixed:
            self.kappa_v = float(fixed["volume_transverse_kappa"])
        else:
            self.kappa_v = 1.0
        self.kappa = self.kappa_v

        self.dx, self.dy, self.dz = float(dx), float(dy), float(dz)
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self._validate_inputs()

        self.r_surface_m = self.surface_radius_um * 1e-6
        self.a_x_m = self.volume_scan_radius_um * 1e-6
        self.a_y_m = self.kappa_v * self.surface_radius_um * 1e-6
        self.H_m = self.H_um * 1e-6

        if "a_y_um" in fixed and not math.isclose(
            float(fixed["a_y_um"]), self.a_y_m * 1e6, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError("a_y_um must equal kappa_v * surface_radius_um")

        self.lx = self.nx * self.dx
        self.ly = self.ny * self.dy
        self.lz = self.nz * self.dz
        if self.lz + 1e-15 < self.H_m:
            raise ValueError(
                f"z-domain ({self.lz * 1e6:.3f} um) must cover finite depth H "
                f"({self.H_m * 1e6:.3f} um)"
            )

        self.P_abs = self.eta * self.power_w
        self.surface_target_W = self.chi * self.P_abs
        self.volume_target_W = (1.0 - self.chi) * self.P_abs

        self.x_edges = np.arange(self.nx + 1, dtype=np.float64) * self.dx
        self.y_edges = np.arange(self.ny + 1, dtype=np.float64) * self.dy
        self.z_edges = np.arange(self.nz + 1, dtype=np.float64) * self.dz
        (
            self.depth_weights,
            self.half_cell_mass,
            self.moment_per_area_factor,
        ) = self._build_depth_profile()

    @staticmethod
    def _required_float(mapping: dict[str, Any], key: str) -> float:
        if key not in mapping:
            raise ValueError(f"{key} is required in predicted_at_this_case")
        return float(mapping[key])

    def _validate_inputs(self) -> None:
        if not math.isfinite(self.power_w) or self.power_w <= 0.0:
            raise ValueError("power_w must be finite and positive")
        if not 0.15 <= self.eta <= 1.0:
            raise ValueError(f"eta must be within [0.15, 1.0], got {self.eta}")
        if not 0.0 <= self.chi <= 1.0:
            raise ValueError(f"chi must be within [0.0, 1.0], got {self.chi}")
        if not 5.0 <= self.H_um <= 350.0:
            raise ValueError(f"H_um must be within [5.0, 350.0] um, got {self.H_um}")
        if not math.isfinite(self.kernel_param) or self.kernel_param <= 0.0:
            raise ValueError(f"kernel_param must be finite and positive, got {self.kernel_param}")
        if not math.isfinite(self.surface_radius_um) or self.surface_radius_um <= 0.0:
            raise ValueError("surface_radius_um must be finite and positive")
        if not math.isfinite(self.volume_scan_radius_um) or self.volume_scan_radius_um <= 0.0:
            raise ValueError("volume_scan_radius_um must be finite and positive")
        if not 0.40 <= self.kappa_v <= 3.50:
            raise ValueError(f"kappa_v must be within [0.40, 3.50], got {self.kappa_v}")
        if any(not math.isfinite(v) or v <= 0.0 for v in (self.dx, self.dy, self.dz)):
            raise ValueError("grid spacings must be finite and positive")
        if any(v <= 0 for v in (self.nx, self.ny, self.nz)):
            raise ValueError("grid dimensions must be positive")

    def _depth_cdf(self, u: np.ndarray | float) -> np.ndarray | float:
        """Exact normalized antiderivative G(u) = int_0^u H * g(t*H; H) dt on [0, 1]."""
        p = self.kernel_param
        if self.depth_kernel == "taper_power":
            return 1.0 - np.power(np.maximum(0.0, 1.0 - u), p + 1.0)
        if self.depth_kernel == "trunc_exp":
            denom = -math.expm1(-p)
            return (-np.expm1(-p * u)) / denom
        return ((p + 1.0) / p) * u - (1.0 / p) * np.power(u, p + 1.0)

    def _first_moment_m(self, u_delta: float) -> float:
        """Exact analytical int_0^{u_delta * H} s * g(s; H) ds [m]."""
        p = self.kernel_param
        if self.depth_kernel == "taper_power":
            rem = max(0.0, 1.0 - u_delta)
            num = 1.0 - (rem ** (p + 1.0)) * (1.0 + (p + 1.0) * u_delta)
            return self.H_m * (num / (p + 2.0))
        if self.depth_kernel == "trunc_exp":
            x = p * u_delta
            denom = p * (-math.expm1(-p))
            num = (-math.expm1(-x)) - x * math.exp(-x)
            return self.H_m * (num / denom)
        return self.H_m * ((p + 1.0) / p) * (
            0.5 * (u_delta ** 2) - (u_delta ** (p + 2.0)) / (p + 2.0)
        )

    def _build_depth_profile(self) -> tuple[np.ndarray, float, float]:
        """Exact cell-layer integral and top half-cell Kirchhoff first-moment correction."""
        d0 = np.maximum(self.lz - self.z_edges[1:], 0.0)
        d1 = np.minimum(self.lz - self.z_edges[:-1], self.H_m)
        u0 = np.clip(d0 / self.H_m, 0.0, 1.0)
        u1 = np.clip(d1 / self.H_m, 0.0, 1.0)
        weights = np.where(u1 > u0, self._depth_cdf(u1) - self._depth_cdf(u0), 0.0)

        delta = 0.5 * self.dz
        s1 = min(delta, self.H_m)
        u_delta = s1 / self.H_m
        half_mass = float(self._depth_cdf(u_delta))
        first_moment = self._first_moment_m(u_delta)
        moment_m = delta * half_mass - first_moment
        moment_factor = moment_m / (delta * self.dx * self.dy)
        return weights, half_mass, moment_factor

    def surface_peak_flux_GW_m2(self) -> float:
        """Continuous Gaussian peak surface heat flux [GW/m^2]."""
        return (2.0 * self.surface_target_W / (math.pi * (self.r_surface_m ** 2))) * 1e-9

    def volume_line_intensity_GW_s05_m2(self, speed_mm_s: float) -> float:
        """Moving-line-source volumetric intensity I_vol = P_vol / (H * sqrt(kv*r0*V)) [GW*s^0.5/m^2]."""
        v_ms = float(speed_mm_s) * 1e-3
        return (self.volume_target_W / (self.H_m * math.sqrt(self.a_y_m * v_ms))) * 1e-9

    def evaluate_1d_profiles(
        self, bx: float, by: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cell-integrated Gaussian fractions; y is a half-domain [0, ly]."""
        s_surface = math.sqrt(2.0) / self.r_surface_m
        s_volume_x = math.sqrt(2.0) / self.a_x_m
        s_volume_y = math.sqrt(2.0) / self.a_y_m

        fx_surface = 0.5 * (
            erf(s_surface * (self.x_edges[1:] - bx))
            - erf(s_surface * (self.x_edges[:-1] - bx))
        )
        fy_surface = 0.5 * (
            erf(s_surface * (self.y_edges[1:] - by))
            - erf(s_surface * (self.y_edges[:-1] - by))
        )
        fx_volume = 0.5 * (
            erf(s_volume_x * (self.x_edges[1:] - bx))
            - erf(s_volume_x * (self.x_edges[:-1] - bx))
        )
        fy_volume = 0.5 * (
            erf(s_volume_y * (self.y_edges[1:] - by))
            - erf(s_volume_y * (self.y_edges[:-1] - by))
        )
        return (
            fx_surface.astype(np.float32),
            fy_surface.astype(np.float32),
            fx_volume.astype(np.float32),
            fy_volume.astype(np.float32),
        )
