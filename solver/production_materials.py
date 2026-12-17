"""Single, hash-checked production thermal/evaporation selection."""
from pathlib import Path
import hashlib
import json

PROFILE_PATH = Path(__file__).resolve().parent / "data/production_materials.json"


def production_profile():
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    for key in ("thermal_card", "evaporation_card"):
        path = (PROFILE_PATH.parent / profile[key]).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != profile[key + "_sha256"]:
            raise ValueError(f"Active {key} differs from the production manifest: {path}")
        profile[key + "_path"] = str(path)
    return profile


def load_production_materials():
    from materials import TC4Material
    from evaporation import TC4EvaporationCard
    profile = production_profile()
    material = TC4Material(profile["thermal_card_path"], with_latent=True,
                           T_sub=profile["T_sub_K"])
    evaporation = TC4EvaporationCard(profile["evaporation_card_path"],
                                    branch=profile["evaporation_branch"])
    if list(material.T_table[[0, -1]]) != profile["enthalpy_temperature_range_K"]:
        raise ValueError("Production material reader does not cover the configured H(T) range")
    return material, evaporation, profile
