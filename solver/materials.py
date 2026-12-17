"""
Material model for Ti-6Al-4V (TC4) LPBF thermal simulation.
Provides tabulated temperature-dependent properties:
  - Thermal conductivity k(T)
  - Specific heat capacity cp(T)
  - Volumetric enthalpy H(T) with fusion latent heat
  - Fast monotonic inversion T(H)
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np


class TC4Material:
    def __init__(self, card_path: str | Path, with_latent: bool = True, T_sub: float = 300.0):
        card_path = Path(card_path)
        raw = card_path.read_bytes()
        card = json.loads(raw.decode("utf-8-sig"))
        
        self.rho_ref = float(card["parameters"]["rho_solid"])  # 4405.0 kg/m^3
        self.T_sub = float(T_sub)  # Default 300.0 K
        self.h_conv = float(card["parameters"].get("h_conv", 10.0))  # 10.0 W/m^2/K
        self.T_solidus = float(card["parameters"]["T_solidus"])  # 1878.15 K
        self.T_liquidus = float(card["parameters"]["T_liquidus"])  # 1928.15 K
        self.latent_heat = float(card["parameters"]["latent_heat"]) if with_latent else 0.0  # 286000 J/kg
        
        # Load tables
        unit = card["temperature_unit"]
        offset = 273.15 if unit == "degC" else 0.0
        
        tables = {}
        for name in ("cp", "k_xy", "k_z"):
            table = card["tables"][name]
            t = np.asarray(table["T"], dtype=np.float64) + offset
            v = np.asarray(table["v"], dtype=np.float64)
            minimum = float(card.get("minimum_use_temperature_K", t[0]))
            usable = np.concatenate(([minimum], t[t > minimum]))
            tables[name] = (usable, np.interp(usable, t, v))
            
        # Isotropic k = (2*k_xy + k_z)/3
        kt = np.union1d(tables["k_xy"][0], tables["k_z"][0])
        kv = (2.0 * np.interp(kt, *tables["k_xy"]) + np.interp(kt, *tables["k_z"])) / 3.0
        self.k_knots = kt
        self.k_values = kv
        
        self.cp_knots = tables["cp"][0]
        self.cp_values = tables["cp"][1]
        
        # Precompute sensible enthalpy integral: H_sensible(T) = int_{T_sub}^T rho_ref * cp(T') dT'
        self._build_enthalpy_tables()

    def k(self, T: float | np.ndarray) -> float | np.ndarray:
        """Piecewise-linear conductivity with endpoint hold."""
        return np.interp(T, self.k_knots, self.k_values, left=self.k_values[0], right=self.k_values[-1])

    def cp(self, T: float | np.ndarray) -> float | np.ndarray:
        """Piecewise-linear specific heat with endpoint hold."""
        return np.interp(T, self.cp_knots, self.cp_values, left=self.cp_values[0], right=self.cp_values[-1])

    def liquid_fraction(self, T: float | np.ndarray) -> float | np.ndarray:
        """Smooth cubic Hermite liquid fraction f_L in [solidus, liquidus]."""
        s = np.clip((T - self.T_solidus) / (self.T_liquidus - self.T_solidus), 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    def _build_enthalpy_tables(self):
        """Construct fine monotonic H(T) and inversion T(H) lookup tables."""
        # Preserve legacy cards' 5000 K table; the active 8000 K card expands
        # both H(T) and the GPU conductivity domain through these endpoints.
        T_upper = max(5000.0, float(self.cp_knots[-1]), float(self.k_knots[-1]))
        T_fine = np.arange(250.0, T_upper + 0.5, 0.5, dtype=np.float64)
        
        # Integrate rho_ref * cp(T) analytically over each fine interval
        cp_fine = self.cp(T_fine)
        # Trapezoidal integration for sensible enthalpy
        dT = T_fine[1] - T_fine[0]
        H_sensible = np.zeros_like(T_fine)
        # cumulative trapezoid
        trap_steps = 0.5 * (cp_fine[:-1] + cp_fine[1:]) * dT * self.rho_ref
        H_sensible[1:] = np.cumsum(trap_steps)
        # Offset so H(T_sub) = 0
        H_sub = np.interp(self.T_sub, T_fine, H_sensible)
        H_sensible -= H_sub
        
        # Latent heat enthalpy: rho_ref * L * f_L(T)
        f_L = self.liquid_fraction(T_fine)
        f_L_sub = self.liquid_fraction(self.T_sub)
        H_latent = self.rho_ref * self.latent_heat * (f_L - f_L_sub)
        
        H_total = H_sensible + H_latent
        
        self.T_table = T_fine
        self.H_table = H_total
        
        # Verify strict monotonicity
        dH = np.diff(H_total)
        assert np.all(dH > 0.0), "Enthalpy table is not strictly monotonic!"
        
    def H_from_T(self, T: float | np.ndarray) -> float | np.ndarray:
        """Compute volumetric enthalpy H [J/m^3] given temperature T [K]."""
        return np.interp(T, self.T_table, self.H_table)

    def T_from_H(self, H: float | np.ndarray) -> float | np.ndarray:
        """Compute temperature T [K] given volumetric enthalpy H [J/m^3]."""
        return np.interp(H, self.H_table, self.T_table)
