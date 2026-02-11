"""Pipe Material Database.

Hazen-Williams C-factors for common pipe materials used in fire protection systems.
Reference: NFPA 13, NFPA 14, AWWA Manual M22

The C-factor represents the roughness coefficient in the Hazen-Williams equation:
    pf = (4.52 * Q^1.85) / (C^1.85 * d^4.87)  [psi per foot]

Higher C-factors indicate smoother pipes with less friction loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PipeMaterial:
    """Pipe material properties for hydraulic calculations."""
    name: str           # Human-readable name
    c_factor: float     # Hazen-Williams C-factor
    description: str    # Material description and common uses


# Pipe materials database with C-factors
# Reference values from NFPA 13 and hydraulic handbooks
PIPE_MATERIALS: dict[str, PipeMaterial] = {
    "pvc": PipeMaterial(
        name="PVC / CPVC",
        c_factor=150.0,
        description="Polyvinyl chloride - smooth interior, used for underground mains",
    ),
    "copper": PipeMaterial(
        name="Copper Tubing",
        c_factor=150.0,
        description="Copper tube - smooth interior, residential and small commercial",
    ),
    "hdpe": PipeMaterial(
        name="HDPE",
        c_factor=150.0,
        description="High-density polyethylene - smooth interior, underground service",
    ),
    "cement_lined_ductile_iron": PipeMaterial(
        name="Cement-Lined Ductile Iron",
        c_factor=120.0,
        description="Ductile iron with cement mortar lining - water mains, fire mains",
    ),
    "new_steel": PipeMaterial(
        name="New Steel (Schedule 40)",
        c_factor=120.0,
        description="New black or galvanized steel - most common for wet sprinkler systems",
    ),
    "steel_wet_10yr": PipeMaterial(
        name="Steel (Wet System, 10+ years)",
        c_factor=100.0,
        description="Aged steel in wet system - some interior tuberculation",
    ),
    "steel_dry": PipeMaterial(
        name="Steel (Dry/Preaction System)",
        c_factor=100.0,
        description="Steel in dry or preaction system - accelerated corrosion",
    ),
    "unlined_cast_iron": PipeMaterial(
        name="Unlined Cast Iron",
        c_factor=100.0,
        description="Old unlined cast iron - rough interior, legacy systems",
    ),
    "concrete": PipeMaterial(
        name="Concrete Pipe",
        c_factor=100.0,
        description="Reinforced concrete - large water transmission mains",
    ),
    "corrugated_steel": PipeMaterial(
        name="Corrugated Steel",
        c_factor=60.0,
        description="Corrugated metal pipe - very rough, typically drainage only",
    ),
    "fiberglass": PipeMaterial(
        name="Fiberglass (FRP)",
        c_factor=150.0,
        description="Fiberglass reinforced plastic - corrosion resistant, chemical plants",
    ),
    "stainless_steel": PipeMaterial(
        name="Stainless Steel",
        c_factor=150.0,
        description="Stainless steel - clean room, food processing, corrosive environments",
    ),
}


# Legacy C_FACTORS dict for backward compatibility
C_FACTORS: dict[str, float] = {key: mat.c_factor for key, mat in PIPE_MATERIALS.items()}


def get_c_factor(material_key: str, default: float = 120.0) -> float:
    """Get the C-factor for a pipe material.

    Args:
        material_key: Key from PIPE_MATERIALS dict (e.g., "new_steel")
        default: C-factor to use if material not found (default 120.0)

    Returns:
        Hazen-Williams C-factor for the material
    """
    if material_key in PIPE_MATERIALS:
        return PIPE_MATERIALS[material_key].c_factor
    return default


def get_material_name(material_key: str) -> str:
    """Get the human-readable name for a pipe material."""
    if material_key in PIPE_MATERIALS:
        return PIPE_MATERIALS[material_key].name
    return material_key.replace("_", " ").title()
