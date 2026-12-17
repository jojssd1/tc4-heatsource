"""Card integrity and lookup tests that run on CPU without the GPU solver.

Adapted from the internal solver test-suite; tests that require the
unreleased Warp solver (`warp_solver.py`) are omitted.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pytest

SOLVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLVER))

from materials import TC4Material
from production_materials import load_production_materials, production_profile


def test_selected_cards_reach_8000_and_keep_hash_checked_manifest():
    material, evaporation, profile = load_production_materials()
    assert profile["card_values_modified"] is False
    assert profile["physical_validation_to8000K_established"] is False
    assert material.T_table[-1] == 8000.0
    assert evaporation.temperature_range_K == (1800.0, 8000.0)
    assert np.all(np.diff(material.H_table) > 0.0)
    np.testing.assert_allclose(
        material.T_from_H(material.H_from_T([5000.0, 6500.0, 7900.0, 8000.0])),
        [5000.0, 6500.0, 7900.0, 8000.0],
        atol=1e-8,
    )


def test_isotropic_conductivity_and_liquidus_value():
    material, _, _ = load_production_materials()
    k = float(material.k(1928.15))
    assert 28.0 < k < 29.5  # production card value ~28.62 W m^-1 K^-1 at T_liquidus
    t = np.linspace(300.0, 4500.0, 4001)
    assert np.all(np.isfinite(material.k(t)))
    assert np.all(np.isfinite(material.cp(t)))
    assert np.all(np.diff(material.H_from_T(t)) > 0.0)


def test_surface_closure_and_guard_bracketing():
    """Roots below 6000 K are stable; above 6000 K the guard band is linearised."""
    from scipy.optimize import brentq
    from evaporation import TC4EvaporationCard, solve_surface_temperature

    m, e, _ = load_production_materials()
    _, _, _ = m, e, None
    tc, dz = 300.0, 5e-6
    g = 2.0 * float(m.k(tc)) / dz
    qs = 1.0e11
    args = (tc, float(m.k(tc)), dz, qs, 0.0, 300.0, m.h_conv, m.T_solidus, m.T_liquidus, e)
    root = solve_surface_temperature(*args)
    assert 300.0 < root < 6000.0

    def residual(ts):
        return g * (tc - ts) + qs - m.h_conv * (ts - 300.0) - e.evaluate(
            ts, float(m.liquid_fraction(ts))
        )["heat_flux_total_W_m2"]

    assert abs(residual(root)) < 1e-6 * qs
    assert abs(root - brentq(residual, 300.0, 6000.0, xtol=1e-9)) < 1e-3


def test_evaporation_guard_policy_is_preserved():
    import math
    _, e, _ = load_production_materials()
    assert e.surface_bracket_split_K == 6000.0
    ratio = e.evaluate(8000.0)["heat_flux_total_W_m2"] / e.evaluate(6000.0)["heat_flux_total_W_m2"]
    assert ratio == pytest.approx(math.sqrt(0.75), rel=1e-12)
    legacy = TC4EvaporationCard(
        SOLVER / "data/tc4_evaporation_extrapolated_6000K.json", branch="janaf_nasa"
    )
    assert legacy.surface_bracket_split_K == legacy.temperature_range_K[1] == 6000.0
