"""NFPA 13 Hazard Classifications Database.

Occupancy hazard classifications and sprinkler K-factors for fire protection
hydraulic calculations.

Reference: NFPA 13 - Standard for the Installation of Sprinkler Systems
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class HazardClass:
    """NFPA 13 occupancy hazard classification."""
    name: str                   # Full hazard name
    density_gpm_sqft: float     # Minimum design density (GPM/sq ft)
    design_area_sqft: float     # Maximum design area (sq ft)
    hose_stream_gpm: float      # Hose stream allowance (GPM)
    duration_min: int           # Water supply duration (minutes)
    examples: str               # Example occupancies
    description: str = ""       # Additional notes


# NFPA 13 occupancy hazard classifications
NFPA13_HAZARD_CLASSES: dict[str, HazardClass] = {
    "light_hazard": HazardClass(
        name="Light Hazard",
        density_gpm_sqft=0.10,
        design_area_sqft=1500,
        hose_stream_gpm=100,
        duration_min=30,
        examples="Offices, churches, schools, hospitals, museums, libraries, hotels",
        description="Occupancies with low quantity and combustibility of contents",
    ),
    "ordinary_hazard_1": HazardClass(
        name="Ordinary Hazard Group 1",
        density_gpm_sqft=0.15,
        design_area_sqft=1500,
        hose_stream_gpm=250,
        duration_min=60,
        examples="Parking garages, bakeries, laundries, restaurants, canneries",
        description="Occupancies with moderate combustibility, moderate quantity, low to moderate height",
    ),
    "ordinary_hazard_2": HazardClass(
        name="Ordinary Hazard Group 2",
        density_gpm_sqft=0.20,
        design_area_sqft=1500,
        hose_stream_gpm=250,
        duration_min=90,
        examples="Machine shops, dry cleaners, tire stores, warehouses, printing plants",
        description="Occupancies with moderate to high combustibility, moderate to high quantity",
    ),
    "extra_hazard_1": HazardClass(
        name="Extra Hazard Group 1",
        density_gpm_sqft=0.30,
        design_area_sqft=2500,
        hose_stream_gpm=500,
        duration_min=90,
        examples="Aircraft hangars, sawmills, plywood manufacturing, combustible hydraulics",
        description="Occupancies with high quantity and combustibility, moderate fire intensity",
    ),
    "extra_hazard_2": HazardClass(
        name="Extra Hazard Group 2",
        density_gpm_sqft=0.40,
        design_area_sqft=2500,
        hose_stream_gpm=500,
        duration_min=120,
        examples="Flammable liquid spraying, plastics processing, varnish/paint dipping",
        description="Occupancies with moderate to substantial flammable liquids, high fire intensity",
    ),
    # Storage hazards (simplified - actual NFPA 13 has more complex commodity/height tables)
    "storage_class_1_4": HazardClass(
        name="Storage - Class I-IV Commodities",
        density_gpm_sqft=0.20,
        design_area_sqft=2000,
        hose_stream_gpm=500,
        duration_min=90,
        examples="General merchandise, paper products, wood products, Group A plastics below 10'",
        description="General storage up to 12 ft high, non-rack",
    ),
    "storage_high_pile": HazardClass(
        name="Storage - High Pile (12-25 ft)",
        density_gpm_sqft=0.30,
        design_area_sqft=2500,
        hose_stream_gpm=500,
        duration_min=120,
        examples="High-pile storage, rack storage of mixed commodities",
        description="General merchandise storage 12-25 ft high",
    ),
}


@dataclass
class SprinklerHead:
    """Sprinkler head specifications."""
    name: str           # Sprinkler type name
    k_factor: float     # Flow coefficient (GPM / sqrt(psi))
    orifice_in: float   # Nominal orifice size (inches)
    description: str    # Typical application


# Common sprinkler K-factors
SPRINKLER_K_FACTORS: dict[str, SprinklerHead] = {
    "residential_4.9": SprinklerHead(
        name="Residential K-4.9",
        k_factor=4.9,
        orifice_in=0.406,
        description="Residential sprinkler for dwelling units",
    ),
    "standard_5.6": SprinklerHead(
        name="Standard K-5.6",
        k_factor=5.6,
        orifice_in=0.5,
        description="Standard 1/2\" orifice - most common spray sprinkler",
    ),
    "standard_8.0": SprinklerHead(
        name="Standard K-8.0",
        k_factor=8.0,
        orifice_in=0.53,
        description="Standard 17/32\" orifice - higher flow, lower pressure",
    ),
    "large_drop_11.2": SprinklerHead(
        name="Large Drop K-11.2",
        k_factor=11.2,
        orifice_in=0.64,
        description="Large drop / storage sprinkler for control mode",
    ),
    "esfr_14.0": SprinklerHead(
        name="ESFR K-14",
        k_factor=14.0,
        orifice_in=0.70,
        description="Early Suppression Fast Response for storage",
    ),
    "esfr_16.8": SprinklerHead(
        name="ESFR K-16.8",
        k_factor=16.8,
        orifice_in=0.77,
        description="ESFR for higher storage heights",
    ),
    "esfr_22.4": SprinklerHead(
        name="ESFR K-22.4",
        k_factor=22.4,
        orifice_in=0.88,
        description="Large ESFR for high challenge storage",
    ),
    "esfr_25.2": SprinklerHead(
        name="ESFR K-25.2",
        k_factor=25.2,
        orifice_in=0.938,
        description="Largest ESFR for maximum storage challenges",
    ),
    "ec_8.0": SprinklerHead(
        name="Extended Coverage K-8.0",
        k_factor=8.0,
        orifice_in=0.53,
        description="Extended coverage for light/ordinary hazard",
    ),
}


def get_hazard_class(hazard_key: str) -> Optional[HazardClass]:
    """Get a hazard classification by key."""
    return NFPA13_HAZARD_CLASSES.get(hazard_key)


def get_sprinkler_k_factor(sprinkler_key: str) -> Optional[float]:
    """Get the K-factor for a sprinkler type."""
    sprinkler = SPRINKLER_K_FACTORS.get(sprinkler_key)
    return sprinkler.k_factor if sprinkler else None


def calculate_minimum_flow(k_factor: float, minimum_pressure_psi: float = 7.0) -> float:
    """Calculate minimum flow from a sprinkler head.

    Args:
        k_factor: Sprinkler K-factor (GPM/sqrt(psi))
        minimum_pressure_psi: Minimum operating pressure (default 7 psi per NFPA 13)

    Returns:
        Minimum flow in GPM: Q = K * sqrt(P)
    """
    import math
    return k_factor * math.sqrt(minimum_pressure_psi)
