"""Card-backed, thermal-only TC4 evaporation diagnostics."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SPECIES = ("Ti", "Al", "V")


@dataclass(frozen=True)
class EvaporationSpecies:
    name: str
    molar_mass_kg_mol: float
    mole_fraction: float
    temperature_K: np.ndarray
    log_pure_pressure_Pa: np.ndarray
    latent_heat_J_kg: np.ndarray


class TC4EvaporationCard:
    """Read the explicit diagnostic branch from tc4_evaporation_candidate_v1."""

    def __init__(self, path: str | Path, branch: str = "baseline"):
        self.path = Path(path).resolve()
        self.branch = branch
        raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        declared_split = None
        if raw.get("model") == "Ti_Al_V_surface_evaporation":
            card_schema = "candidate_v1"
            if raw.get("status") not in (
                "research_candidate_not_calibrated_not_imported",
                "diagnostic_extrapolation_not_validated",
            ):
                raise ValueError("unexpected evaporation card status")
            thermo = raw["thermodynamics"]
            self.gas_constant_J_mol_K = float(thermo["R_J_mol_K"])
            if branch == "baseline":
                table_map = thermo["tables"]
                declared_range = thermo["diagnostic_liquid_common_range_K"]
                self.branch_status = "candidate_standard_range"
            elif branch == "janaf_nasa":
                high = thermo["high_temperature_extension"]
                if high.get("high_T_experimental_validation_established"):
                    self.branch_status = "high_temperature_validated"
                else:
                    self.branch_status = "high_temperature_diagnostic_not_experimentally_validated"
                table_map = high["extended_diagnostic_tables"]
                declared_range = high["candidate_check_range_K"]
                declared_split = high.get("physical_extrapolation_limit_K")
            else:
                raise ValueError("branch must be 'baseline' or 'janaf_nasa'")
            overrides = raw["diagnostic_override_only"]
            self.gamma = float(overrides["gamma"])
            self.alpha_e = float(overrides["alpha_e"])
            self.alpha_c = float(overrides["alpha_c"])
            self.metal_vapor_partial_pressure_Pa = float(overrides["metal_vapor_partial_pressure_Pa"])
            self.gas_transport = str(overrides["gas_transport"])
            self.interpretation = str(overrides["interpretation"])
            self.actual_feedstock_composition = thermo.get("actual_feedstock_composition")
            x_by_species = thermo["nominal_mole_fractions"]
            unresolved = raw.get("physical_parameters_unresolved", {})
        elif raw.get("status") == "numerical_diagnostic_only_not_calibrated" and "branches" in raw:
            card_schema = "diagnostic_v1"
            self.gas_constant_J_mol_K = float(raw["R_J_mol_K"])
            if branch == "baseline":
                selected = raw["branches"]["janaf"]
                self.branch_status = "candidate_standard_range"
            elif branch == "janaf_nasa":
                selected = raw["branches"]["janaf_nasa"]
                self.branch_status = "high_temperature_diagnostic_not_experimentally_validated"
            else:
                raise ValueError("branch must be 'baseline' or 'janaf_nasa'")
            table_map = selected["species"]
            declared_range = selected["range_K"]
            self.gamma = 1.0
            self.alpha_e = 1.0
            self.alpha_c = 1.0
            self.metal_vapor_partial_pressure_Pa = 0.0
            self.gas_transport = "omitted"
            self.interpretation = str(raw.get("physical_scope", "numerical diagnostic extension"))
            self.actual_feedstock_composition = None
            x_by_species = {
                name: table_map[name]["nominal_mole_fraction"] for name in SPECIES
            }
            unresolved = {
                "activity_coefficients_gamma": None,
                "evaporation_accommodation_alpha_e": None,
                "condensation_accommodation_alpha_c": None,
                "metal_vapor_partial_pressure_Pa": None,
                "gas_mass_transfer_velocity_m_s": None,
                "gas_boundary_layer_temperature_K": None,
            }
        else:
            raise ValueError("unsupported evaporation card schema")

        self.card_schema = card_schema
        self.temperature_range_K = (float(declared_range[0]), float(declared_range[1]))
        self.status = str(raw["status"])
        species: list[EvaporationSpecies] = []
        for name in SPECIES:
            entry = table_map[name]
            nodes = entry.get("Cp_integrated_nodes")
            if nodes is None:
                nodes = entry.get("nodes")
            if not nodes:
                raise ValueError(f"evaporation card has no thermodynamic nodes for {name}")
            temperature = np.asarray([n["T_K"] for n in nodes], dtype=np.float64)
            pressure = np.asarray([n["p_pure_Pa"] for n in nodes], dtype=np.float64)
            latent = np.asarray([n["L_vap_J_kg"] for n in nodes], dtype=np.float64)
            molar_mass = float(entry["molar_mass_kg_mol"])
            mole_fraction = float(x_by_species[name])
            if (temperature.ndim != 1 or len(temperature) < 2
                    or np.any(np.diff(temperature) <= 0)
                    or np.any(~np.isfinite(pressure)) or np.any(pressure <= 0)
                    or np.any(~np.isfinite(latent)) or np.any(latent <= 0)
                    or molar_mass <= 0 or mole_fraction < 0):
                raise ValueError(f"invalid thermodynamic data for {name}")
            if temperature[0] > self.temperature_range_K[0] or temperature[-1] < self.temperature_range_K[1]:
                raise ValueError(f"{name} table does not span the selected branch range")
            species.append(EvaporationSpecies(
                name=name,
                molar_mass_kg_mol=molar_mass,
                mole_fraction=mole_fraction,
                temperature_K=temperature,
                log_pure_pressure_Pa=np.log(pressure),
                latent_heat_J_kg=latent,
            ))
        self.species = tuple(species)

        # The supplied guard band keeps p and L constant, so q decreases as
        # 1/sqrt(T). Retain that law and bracket at its declared breakpoint.
        # Below the breakpoint q is nondecreasing; above it the surface
        # residual is concave. Prefer the first positive-to-negative root.
        self.surface_bracket_split_K = self.temperature_range_K[1]
        if declared_split is not None and float(declared_split) < self.temperature_range_K[1]:
            split = float(declared_split)
            if not np.isfinite(split) or split <= self.temperature_range_K[0]:
                raise ValueError("invalid evaporation guard breakpoint")
            for sp in self.species:
                positions = np.flatnonzero(sp.temperature_K == split)
                if len(positions) != 1:
                    raise ValueError("guard breakpoint must be an explicit species node")
                index = int(positions[0])
                if not (np.all(sp.log_pure_pressure_Pa[index:] == sp.log_pure_pressure_Pa[index])
                        and np.all(sp.latent_heat_J_kg[index:] == sp.latent_heat_J_kg[index])):
                    raise ValueError("guard root bracketing requires constant pressure and latent-heat tails")
                # Sufficient lower bound for d(log(p*L/sqrt(T)))/dT in each
                # log-pressure / linear-latent interval below the split.
                lo = sp.temperature_K[:index]
                hi = sp.temperature_K[1:index+1]
                slope_p = np.diff(sp.log_pure_pressure_Pa[:index+1]) / (hi-lo)
                slope_l = np.diff(sp.latent_heat_J_kg[:index+1]) / (hi-lo)
                bound = slope_p + slope_l / sp.latent_heat_J_kg[1:index+1] - 0.5/lo
                if np.any(slope_p < 0) or np.any(bound < -1e-12):
                    raise ValueError("guard lower branch lacks certified monotone evaporation flux")
            self.surface_bracket_split_K = split

        self.unresolved_parameters = [
            key for key, value in unresolved.items()
            if value is None or (isinstance(value, dict) and any(v is None for v in value.values()))
        ]

    def _check_temperature(self, temperature_K: float) -> None:
        lo, hi = self.temperature_range_K
        if not np.isfinite(temperature_K):
            raise ValueError("surface temperature must be finite")
        if temperature_K > hi:
            raise ValueError(f"active evaporation temperature above card range {hi:g} K")

    def evaluate(self, temperature_K: float, liquid_fraction: float = 1.0) -> dict[str, Any]:
        """Return free-evaporation species fluxes at one surface temperature."""
        self._check_temperature(temperature_K)
        liquid = float(np.clip(liquid_fraction, 0.0, 1.0))
        if liquid == 0.0 or temperature_K < self.temperature_range_K[0]:
            zeros = {name: 0.0 for name in SPECIES}
            return {
                "mass_flux_components_kg_m2_s": zeros.copy(),
                "heat_flux_components_W_m2": zeros.copy(),
                "mass_flux_total_kg_m2_s": 0.0,
                "heat_flux_total_W_m2": 0.0,
            }
        root = np.sqrt(1.0 / (2.0 * np.pi * self.gas_constant_J_mol_K * temperature_K))
        component_mass_flux: dict[str, float] = {}
        component_heat_flux: dict[str, float] = {}
        for sp in self.species:
            log_p = float(np.interp(
                temperature_K, sp.temperature_K, sp.log_pure_pressure_Pa
            ))
            latent = float(np.interp(
                temperature_K, sp.temperature_K, sp.latent_heat_J_kg
            ))
            p_equilibrium = self.gamma * sp.mole_fraction * float(np.exp(log_p))
            net_pressure = max(
                self.alpha_e * p_equilibrium
                - self.alpha_c * self.metal_vapor_partial_pressure_Pa,
                0.0,
            )
            mass_flux = liquid * net_pressure * np.sqrt(sp.molar_mass_kg_mol) * root
            component_mass_flux[sp.name] = float(mass_flux)
            component_heat_flux[sp.name] = float(mass_flux * latent)
        return {
            "mass_flux_components_kg_m2_s": component_mass_flux,
            "heat_flux_components_W_m2": component_heat_flux,
            "mass_flux_total_kg_m2_s": float(sum(component_mass_flux.values())),
            "heat_flux_total_W_m2": float(sum(component_heat_flux.values())),
        }

    def warp_tables(self, step_K: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build uniform single-precision tables and species constants for Warp."""
        lo, hi = self.temperature_range_K
        count = int(round((hi - lo) / step_K)) + 1
        grid = np.linspace(lo, hi, count, dtype=np.float64)
        log_pressure = np.stack([
            np.interp(grid, s.temperature_K, s.log_pure_pressure_Pa) for s in self.species
        ]).astype(np.float32)
        latent_heat = np.stack([
            np.interp(grid, s.temperature_K, s.latent_heat_J_kg) for s in self.species
        ]).astype(np.float32)
        molar_mass = np.asarray([s.molar_mass_kg_mol for s in self.species], dtype=np.float32)
        mole_fraction = np.asarray([s.mole_fraction for s in self.species], dtype=np.float32)
        return grid.astype(np.float32), log_pressure, latent_heat, molar_mass, mole_fraction

    def metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "model": "thermal_only_multicomponent_hertz_knudsen_diagnostic",
            "card_path": str(self.path),
            "card_schema": self.card_schema,
            "card_status": self.status,
            "branch": self.branch,
            "branch_status": self.branch_status,
            "temperature_range_K": list(self.temperature_range_K),
            "surface_bracket_split_K": self.surface_bracket_split_K,
            "surface_root_selection": "lowest stable bracket; below guard first, then guard interval",
            "below_range_policy": "evaporation disabled below lower table temperature",
            "assumptions": {
                "gamma": self.gamma,
                "alpha_e": self.alpha_e,
                "alpha_c": self.alpha_c,
                "metal_vapor_partial_pressure_Pa": self.metal_vapor_partial_pressure_Pa,
                "gas_transport": self.gas_transport,
                "interpretation": self.interpretation,
                "surface_liquid_fraction": "smoothstep_from_bulk_solidus_liquidus",
                "surface_geometry": "fixed_flat_top",
                "mass_removal": False,
                "composition_evolution": False,
                "recoil_pressure": False,
                "radiation": False,
            },
            "unresolved_parameters": self.unresolved_parameters,
            "actual_feedstock_composition": self.actual_feedstock_composition,
        }


def solve_surface_temperature(
    T_cell_K: float,
    conductivity_W_m_K: float,
    dz_m: float,
    q_surface_W_m2: float,
    C_moment_W_m2: float,
    T_sub_K: float,
    h_conv_W_m2_K: float,
    solidus_K: float,
    liquidus_K: float,
    evaporation: TC4EvaporationCard | None,
    tolerance_K: float = 1e-6,
) -> float:
    """CPU reference for the Warp half-cell surface energy balance."""
    if conductivity_W_m_K <= 0 or dz_m <= 0 or liquidus_K <= solidus_K:
        raise ValueError("conductivity, dz, and phase interval must be positive")
    conductance = conductivity_W_m_K / (0.5 * dz_m)
    if evaporation is None:
        return (
            conductance * T_cell_K + h_conv_W_m2_K * T_sub_K
            + q_surface_W_m2 + C_moment_W_m2
        ) / (conductance + h_conv_W_m2_K)

    def residual(T_surface_K: float) -> float:
        liquid_s = np.clip(
            (T_surface_K - solidus_K) / (liquidus_K - solidus_K), 0.0, 1.0
        )
        liquid_fraction = liquid_s * liquid_s * (3.0 - 2.0 * liquid_s)
        q_evap = evaporation.evaluate(
            T_surface_K, liquid_fraction=float(liquid_fraction)
        )["heat_flux_total_W_m2"]
        return (
            conductance * (T_cell_K - T_surface_K)
            + q_surface_W_m2 + C_moment_W_m2
            - h_conv_W_m2_K * (T_surface_K - T_sub_K)
            - q_evap
        )

    lo = T_sub_K
    hi = evaporation.temperature_range_K[1]
    if residual(lo) <= 0.0:
        return lo
    split = evaporation.surface_bracket_split_K
    if lo < split < hi:
        if split <= liquidus_K:
            raise ValueError("guard breakpoint must be above liquidus for this closure")
        if residual(split) <= 0.0:
            hi = split
        else:
            lo = split
    if residual(hi) > 0.0:
        raise ValueError("surface energy balance exceeds evaporation card temperature range")
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tolerance_K:
            break
    return 0.5 * (lo + hi)
