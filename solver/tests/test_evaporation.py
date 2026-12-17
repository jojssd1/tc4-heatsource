import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaporation import TC4EvaporationCard, solve_surface_temperature
from thermal_history import ThermalHistoryWriter


def make_card(path: Path) -> Path:
    species = {}
    for name, molar_mass, mole_fraction in (
        ("Ti", 0.047867, 0.7),
        ("Al", 0.0269815386, 0.2),
        ("V", 0.0509415, 0.1),
    ):
        nodes = [
            {"T_K": 1900.0, "p_pure_Pa": 100.0, "L_vap_J_kg": 1.0e7},
            {"T_K": 2000.0, "p_pure_Pa": 400.0, "L_vap_J_kg": 0.9e7},
        ]
        species[name] = {
            "molar_mass_kg_mol": molar_mass,
            "Cp_integrated_nodes": nodes,
        }
    card = {
        "schema_version": 1,
        "status": "research_candidate_not_calibrated_not_imported",
        "model": "Ti_Al_V_surface_evaporation",
        "thermodynamics": {
            "R_J_mol_K": 8.31446261815324,
            "diagnostic_liquid_common_range_K": [1900.0, 2000.0],
            "nominal_mole_fractions": {"Ti": 0.7, "Al": 0.2, "V": 0.1},
            "actual_feedstock_composition": None,
            "tables": species,
            "high_temperature_extension": {
                "candidate_check_range_K": [1900.0, 2000.0],
                "high_T_experimental_validation_established": False,
                "extended_diagnostic_tables": species,
            },
        },
        "diagnostic_override_only": {
            "gamma": 1.0,
            "alpha_e": 0.82,
            "alpha_c": 1.0,
            "metal_vapor_partial_pressure_Pa": 0.0,
            "gas_transport": "omitted",
            "interpretation": "diagnostic assumption",
        },
        "physical_parameters_unresolved": {
            "activity_coefficients_gamma": {"Ti": None, "Al": None, "V": None},
        },
    }
    path.write_text(json.dumps(card), encoding="utf-8")
    return path


def test_component_hertz_knudsen_flux_uses_card_tables(tmp_path):
    model = TC4EvaporationCard(make_card(tmp_path / "evap.json"), branch="baseline")
    result = model.evaluate(2000.0, liquid_fraction=1.0)

    ti = 0.82 * 0.7 * 400.0 * math.sqrt(0.047867 / (2.0 * math.pi * 8.31446261815324 * 2000.0))
    al = 0.82 * 0.2 * 400.0 * math.sqrt(0.0269815386 / (2.0 * math.pi * 8.31446261815324 * 2000.0))
    vanadium = 0.82 * 0.1 * 400.0 * math.sqrt(0.0509415 / (2.0 * math.pi * 8.31446261815324 * 2000.0))

    assert result["mass_flux_components_kg_m2_s"]["Ti"] == pytest.approx(ti)
    assert result["mass_flux_components_kg_m2_s"]["Al"] == pytest.approx(al)
    assert result["mass_flux_components_kg_m2_s"]["V"] == pytest.approx(vanadium)
    assert result["heat_flux_total_W_m2"] == pytest.approx((ti + al + vanadium) * 0.9e7)


def test_flux_scales_with_liquid_fraction_and_is_zero_below_table_range(tmp_path):
    model = TC4EvaporationCard(make_card(tmp_path / "evap.json"), branch="baseline")
    full = model.evaluate(2000.0, liquid_fraction=1.0)
    half = model.evaluate(2000.0, liquid_fraction=0.5)
    below = model.evaluate(1800.0, liquid_fraction=1.0)

    assert half["heat_flux_total_W_m2"] == pytest.approx(full["heat_flux_total_W_m2"] * 0.5)
    assert below["heat_flux_total_W_m2"] == 0.0


def test_temperature_above_selected_branch_is_rejected(tmp_path):
    model = TC4EvaporationCard(make_card(tmp_path / "evap.json"), branch="baseline")
    with pytest.raises(ValueError, match="above card range"):
        model.evaluate(2000.1)


def test_metadata_preserves_diagnostic_and_unresolved_status(tmp_path):
    model = TC4EvaporationCard(make_card(tmp_path / "evap.json"), branch="janaf_nasa")
    metadata = model.metadata()

    assert metadata["card_status"] == "research_candidate_not_calibrated_not_imported"
    assert metadata["assumptions"]["alpha_e"] == 0.82
    assert metadata["unresolved_parameters"] == ["activity_coefficients_gamma"]
    assert metadata["branch_status"] == "high_temperature_diagnostic_not_experimentally_validated"


def test_surface_energy_balance_root_matches_evaporation_heat_sink(tmp_path):
    model = TC4EvaporationCard(make_card(tmp_path / "evap.json"), branch="baseline")
    values = {
        "T_cell_K": 1990.0,
        "conductivity_W_m_K": 20.0,
        "dz_m": 10e-6,
        "q_surface_W_m2": 20e6,
        "C_moment_W_m2": 0.0,
        "T_sub_K": 300.0,
        "h_conv_W_m2_K": 10.0,
        "solidus_K": 1878.15,
        "liquidus_K": 1928.15,
    }
    T_no_evap = solve_surface_temperature(**values, evaporation=None)
    T_with_evap = solve_surface_temperature(**values, evaporation=model)
    liquid_s = (T_with_evap - values["solidus_K"]) / (
        values["liquidus_K"] - values["solidus_K"]
    )
    liquid = min(max(liquid_s, 0.0), 1.0)
    liquid = liquid * liquid * (3.0 - 2.0 * liquid)
    q_evap = model.evaluate(T_with_evap, liquid)["heat_flux_total_W_m2"]
    G = values["conductivity_W_m_K"] / (0.5 * values["dz_m"])
    residual = (
        G * (values["T_cell_K"] - T_with_evap) + values["q_surface_W_m2"]
        - values["h_conv_W_m2_K"] * (T_with_evap - values["T_sub_K"]) - q_evap
    )

    assert T_with_evap < T_no_evap
    assert abs(residual) < 1.0


def test_thermal_history_is_append_only_and_contains_mapping_metadata(tmp_path):
    path = tmp_path / "history.h5"
    metadata = {"case_id": "case-a", "evaporation": {"enabled": True}}
    with ThermalHistoryWriter(path, (2, 3, 4), (1e-5, 1e-5, 1e-5), metadata) as writer:
        writer.write_frame(0.0, np.full((2, 3, 4), 300.0))
        writer.write_frame(1e-6, np.full((2, 3, 4), 500.0))

    with h5py.File(path, "r") as saved:
        assert saved["temperature_K"].shape == (2, 2, 3, 4)
        assert saved["temperature_K"][1, 0, 0, 0] == pytest.approx(500.0)
        assert saved["time_s"][:].tolist() == pytest.approx([0.0, 1e-6])
        assert saved.attrs["axis_order"] == "time,x,y,z"
        assert json.loads(saved.attrs["metadata_json"])["case_id"] == "case-a"
        assert saved.attrs["status"] == "complete"
        assert bool(saved.attrs["valid"]) is True


def test_thermal_history_marks_partial_output_aborted(tmp_path):
    path = tmp_path / "aborted_history.h5"
    with pytest.raises(RuntimeError, match="solver failed"):
        with ThermalHistoryWriter(path, (2, 2, 2), (1e-5, 1e-5, 1e-5), {}) as writer:
            writer.write_frame(0.0, np.full((2, 2, 2), 300.0))
            raise RuntimeError("solver failed after first frame")

    with h5py.File(path, "r") as saved:
        assert saved.attrs["status"] == "aborted"
        assert bool(saved.attrs["valid"]) is False
        assert "solver failed after first frame" in saved.attrs["abort_reason"]
        assert saved["temperature_K"].shape == (1, 2, 2, 2)


def test_unfinalized_history_is_not_marked_valid(tmp_path):
    path = tmp_path / "in_progress_history.h5"
    writer = ThermalHistoryWriter(path, (1, 1, 1), (1e-5, 1e-5, 1e-5), {})
    writer.write_frame(0.0, np.full((1, 1, 1), 300.0))
    writer.close()

    with h5py.File(path, "r") as saved:
        assert saved.attrs["status"] == "in_progress"
        assert bool(saved.attrs["valid"]) is False
