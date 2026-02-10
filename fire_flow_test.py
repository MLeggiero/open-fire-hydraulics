"""
Fire Hydrant Hydraulic Flow Test Analyzer
=========================================
Calculates available fire flow using the N^1.85 (Hazen-Williams) method
and generates the water supply curve data.

Based on:
  - NFPA 291: Recommended Practice for Fire Flow Testing and Marking of Hydrants
  - Hazen-Williams friction loss equation (Q^1.85 relationship)
  - Freeman/Underwriters pitot flow formula: Q = 29.83 * c * d^2 * sqrt(p)

Usage:
  python fire_flow_test.py                  # interactive mode
  python fire_flow_test.py --json input.json # from JSON file
  python fire_flow_test.py --csv input.csv   # from CSV file

Intended as a foundation module for a broader fire data analysis suite.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Constants & standard reference tables (NFPA 291 / NFPA 13 / AWWA)
# ---------------------------------------------------------------------------

# Hazen-Williams exponent and its inverse
HW_EXPONENT: float = 1.85
HW_INVERSE: float = 1.0 / HW_EXPONENT  # ≈ 0.5405

# Freeman / Underwriters flow formula constant
FLOW_CONSTANT: float = 29.83  # Q = 29.83 * c * d^2 * sqrt(p)

# NFPA 291 discharge coefficients by outlet type
OUTLET_COEFFICIENTS: dict[str, float] = {
    "smooth":     0.90,  # smooth / rounded transition
    "square":     0.80,  # sharp-edged 90-degree
    "projecting": 0.70,  # lip projects inward into barrel
    "flow_tube":  0.95,  # stream straightener / diffuser attached
}

# Common outlet diameters (inches)
STANDARD_OUTLET_DIAMETERS: dict[str, float] = {
    "2.5":  2.5,   # standard hose outlet
    "4.0":  4.0,   # small pumper
    "4.5":  4.5,   # standard pumper / steamer
    "5.0":  5.0,   # large pumper / Storz
}

# NFPA 291 hydrant classification by flow at 20 psi residual (GPM thresholds)
HYDRANT_CLASSES: list[tuple[str, int, Optional[int], str]] = [
    # (class, min_gpm, max_gpm, bonnet_color)
    ("AA", 1500, None,  "Light Blue"),
    ("A",  1000, 1499,  "Green"),
    ("B",  500,  999,   "Orange"),
    ("C",  0,    499,   "Red"),
]

# Standard residual pressure targets (psi)
STANDARD_RESIDUAL_TARGETS: list[int] = [20, 30, 40, 50, 60]

# Hazen-Williams C-factors for reference
C_FACTORS: dict[str, float] = {
    "pvc":                          150.0,
    "copper":                       150.0,
    "cement_lined_ductile_iron":    140.0,
    "steel_wet":                    120.0,
    "steel_dry":                    100.0,
    "unlined_cast_iron":            100.0,
    "concrete":                     100.0,
    "corrugated_steel":              60.0,
}

# Elevation pressure loss: 1 psi per 2.31 ft of water head
PSI_PER_FOOT: float = 0.433


# ---------------------------------------------------------------------------
# Standard Fittings - Equivalent Length in Feet by Pipe Size (inches)
# Based on NFPA 13 and hydraulic reference data (Schedule 40)
# ---------------------------------------------------------------------------

# Format: {fitting_type: {pipe_diameter_in: equivalent_length_ft}}
STANDARD_FITTINGS: dict[str, dict[float, float]] = {
    "90_elbow": {
        2.0: 5.0, 2.5: 6.0, 3.0: 7.0, 4.0: 10.0, 5.0: 12.0, 6.0: 14.0, 8.0: 18.0,
    },
    "45_elbow": {
        2.0: 2.5, 2.5: 3.0, 3.0: 4.0, 4.0: 5.0, 5.0: 6.0, 6.0: 7.0, 8.0: 9.0,
    },
    "long_radius_90": {
        2.0: 3.0, 2.5: 4.0, 3.0: 5.0, 4.0: 6.0, 5.0: 8.0, 6.0: 9.0, 8.0: 12.0,
    },
    "tee_flow_through": {
        2.0: 3.0, 2.5: 4.0, 3.0: 5.0, 4.0: 6.0, 5.0: 8.0, 6.0: 9.0, 8.0: 12.0,
    },
    "tee_flow_branch": {
        2.0: 10.0, 2.5: 12.0, 3.0: 15.0, 4.0: 20.0, 5.0: 25.0, 6.0: 30.0, 8.0: 40.0,
    },
    "gate_valve": {
        2.0: 1.0, 2.5: 1.5, 3.0: 2.0, 4.0: 2.5, 5.0: 3.0, 6.0: 4.0, 8.0: 5.0,
    },
    "butterfly_valve": {
        2.0: 6.0, 2.5: 7.0, 3.0: 10.0, 4.0: 12.0, 5.0: 18.0, 6.0: 21.0, 8.0: 30.0,
    },
    "check_valve_swing": {
        2.0: 11.0, 2.5: 14.0, 3.0: 16.0, 4.0: 22.0, 5.0: 27.0, 6.0: 32.0, 8.0: 45.0,
    },
    "reducer": {
        2.0: 1.0, 2.5: 1.5, 3.0: 2.0, 4.0: 2.5, 5.0: 3.0, 6.0: 3.5, 8.0: 4.0,
    },
    "coupling": {
        2.0: 0.5, 2.5: 0.5, 3.0: 1.0, 4.0: 1.0, 5.0: 1.5, 6.0: 1.5, 8.0: 2.0,
    },
}

# Human-readable names for fittings
FITTING_NAMES: dict[str, str] = {
    "90_elbow": "90° Elbow (standard)",
    "45_elbow": "45° Elbow",
    "long_radius_90": "90° Long Radius Elbow",
    "tee_flow_through": "Tee (flow through run)",
    "tee_flow_branch": "Tee (flow into branch)",
    "gate_valve": "Gate Valve (fully open)",
    "butterfly_valve": "Butterfly Valve",
    "check_valve_swing": "Swing Check Valve",
    "reducer": "Reducer/Increaser",
    "coupling": "Coupling",
}

# Standard pipe sizes (inches)
STANDARD_PIPE_SIZES: list[float] = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]


# ---------------------------------------------------------------------------
# NFPA 13 Sprinkler System Demand Reference Data
# ---------------------------------------------------------------------------

# Occupancy hazard classifications with typical design parameters
# Format: (density_gpm_per_sqft, design_area_sqft, hose_stream_gpm, duration_min)
NFPA13_HAZARD_CLASSES: dict[str, dict] = {
    "light_hazard": {
        "name": "Light Hazard",
        "density_gpm_sqft": 0.10,
        "design_area_sqft": 1500,
        "hose_stream_gpm": 100,
        "duration_min": 30,
        "examples": "Offices, churches, schools, hospitals, museums",
    },
    "ordinary_hazard_1": {
        "name": "Ordinary Hazard Group 1",
        "density_gpm_sqft": 0.15,
        "design_area_sqft": 1500,
        "hose_stream_gpm": 250,
        "duration_min": 60,
        "examples": "Parking garages, bakeries, laundries, restaurants",
    },
    "ordinary_hazard_2": {
        "name": "Ordinary Hazard Group 2",
        "density_gpm_sqft": 0.20,
        "design_area_sqft": 1500,
        "hose_stream_gpm": 250,
        "duration_min": 90,
        "examples": "Machine shops, dry cleaners, tire stores, warehouses",
    },
    "extra_hazard_1": {
        "name": "Extra Hazard Group 1",
        "density_gpm_sqft": 0.30,
        "design_area_sqft": 2500,
        "hose_stream_gpm": 500,
        "duration_min": 90,
        "examples": "Aircraft hangars, sawmills, plywood manufacturing",
    },
    "extra_hazard_2": {
        "name": "Extra Hazard Group 2",
        "density_gpm_sqft": 0.40,
        "design_area_sqft": 2500,
        "hose_stream_gpm": 500,
        "duration_min": 120,
        "examples": "Flammable liquid spraying, plastics processing",
    },
}

# Common sprinkler K-factors (GPM / sqrt(psi))
SPRINKLER_K_FACTORS: dict[str, float] = {
    "standard_1/2":    5.6,    # Standard 1/2" orifice
    "standard_17/32":  8.0,    # Standard 17/32" orifice
    "large_drop":     11.2,    # Large drop / ESFR
    "esfr_14":        14.0,    # ESFR K-14
    "esfr_16.8":      16.8,    # ESFR K-16.8
    "esfr_25.2":      25.2,    # ESFR K-25.2
    "residential":     4.9,    # Residential sprinkler
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FlowTestInput:
    """Raw data from a single fire hydrant flow test.

    Provide either:
      - flow_gpm directly (measured or known flow during the test), OR
      - pitot_pressure_psi + outlet details to compute flow via the
        Freeman/Underwriters formula.

    If both flow_gpm and pitot_pressure_psi are provided, flow_gpm takes
    precedence.
    """
    static_pressure_psi: float              # Ps - no-flow gauge reading at test hydrant
    residual_pressure_psi: float            # Pr - gauge reading at test hydrant during flow
    flow_gpm: Optional[float] = None        # Qr - measured/known flow rate (GPM)
    pitot_pressure_psi: Optional[float] = None  # Pp - pitot reading (optional if flow_gpm given)
    outlet_diameter_in: float = 2.5         # inside diameter of flowing outlet (inches)
    outlet_coefficient: float = 0.90        # discharge coefficient (NFPA 291)
    num_outlets_flowing: int = 1            # number of identical outlets open
    test_date: str = ""                     # ISO-8601 or free-form date string
    location: str = ""                      # site / address description
    hydrant_id: str = ""                    # identifier for the test hydrant
    flow_hydrant_id: str = ""               # identifier for the flow hydrant
    notes: str = ""


@dataclass
class FlowTestResults:
    """Computed results from a single flow test."""
    # Inputs echoed back
    static_pressure_psi: float
    residual_pressure_psi: float
    flow_gpm: float                      # Qr - direct or computed from pitot
    flow_source: str                     # "direct" or "pitot"

    # Pitot details (None when flow was provided directly)
    pitot_pressure_psi: Optional[float]
    outlet_diameter_in: Optional[float]
    outlet_coefficient: Optional[float]
    num_outlets_flowing: Optional[int]

    # Computed values
    pressure_drop_psi: float             # Ps - Pr
    pressure_drop_pct: float             # (Ps - Pr) / Ps * 100
    system_k_factor: float               # K = Qr / (Ps - Pr)^0.54

    # Available flows at standard residual targets
    available_flows: dict[int, float]    # {residual_psi: available_gpm}

    # NFPA 291 classification (based on flow at 20 psi)
    hydrant_class: str
    hydrant_color: str

    # Supply curve data points for plotting (pressure, flow) pairs
    supply_curve: list[tuple[float, float]]

    # Warnings / notes
    warnings: list[str] = field(default_factory=list)


@dataclass
class FittingLoss:
    """A single fitting or device expressed as equivalent pipe length."""
    description: str            # e.g. "gate valve", "90-degree elbow"
    equivalent_length_ft: float # equivalent length of straight pipe


@dataclass
class DeviceLoss:
    """A device with a fixed or Cv-based pressure loss (e.g. backflow preventer, meter).

    Provide either:
      - fixed_loss_psi for a constant loss independent of flow, OR
      - cv for a Cv-rated device: loss = (Q / Cv)^2
    """
    description: str
    fixed_loss_psi: Optional[float] = None
    cv: Optional[float] = None  # flow coefficient; loss_psi = (Q / Cv)^2


@dataclass
class SiteConditions:
    """Parameters for adjusting the hydrant supply curve to the building BOR.

    Required:
      - pipe_length_ft: total underground pipe run from main to BOR
      - pipe_diameter_in: inside diameter of the underground pipe
      - elevation_diff_ft: height of BOR above the test hydrant (positive = up)

    Optional:
      - pipe_c_factor: Hazen-Williams C for the site pipe (default 120)
      - fittings: list of fittings as equivalent pipe lengths
      - devices: list of devices with fixed or Cv-based losses
    """
    pipe_length_ft: float
    pipe_diameter_in: float
    elevation_diff_ft: float
    pipe_c_factor: float = 120.0
    fittings: list[FittingLoss] = field(default_factory=list)
    devices: list[DeviceLoss] = field(default_factory=list)


@dataclass
class AdjustedSupplyResults:
    """Supply curve adjusted for site piping, elevation, and device losses."""
    site: SiteConditions

    # Losses at the test flow point (for reporting)
    elevation_loss_psi: float
    friction_loss_at_test_flow_psi: float
    device_loss_at_test_flow_psi: float
    total_loss_at_test_flow_psi: float

    # Adjusted curve and flows
    adjusted_curve: list[tuple[float, float]]   # (flow_gpm, pressure_psi)
    adjusted_available_flows: dict[int, float]   # {residual_psi: available_gpm}

    warnings: list[str] = field(default_factory=list)


@dataclass
class StandardFitting:
    """A standard fitting selected from the library."""
    fitting_type: str              # Key from STANDARD_FITTINGS
    pipe_diameter_in: float        # Pipe size to look up equivalent length
    quantity: int = 1              # Number of this fitting


@dataclass
class SystemDemand:
    """Complete system demand parameters including site losses and sprinkler demand.

    The demand curve has three key points:
      D1 (0 GPM): Elevation head loss only (static starting point)
      D2 (Sprinkler flow): Elevation + friction + device losses + sprinkler pressure
      D3 (Total flow): D2 recalculated at sprinkler + hose flow (pass/fail point)

    Site piping parameters:
      - pipe_length_ft: total pipe run from hydrant/main to BOR
      - pipe_diameter_in: inside diameter of supply pipe
      - pipe_c_factor: Hazen-Williams C-factor for the pipe
      - elevation_diff_ft: height of BOR above hydrant (positive = uphill)

    Sprinkler system parameters:
      - Use direct entry (sprinkler_flow_gpm, sprinkler_pressure_psi) OR
      - Use hazard_class to calculate from NFPA 13 tables
    """
    # Site piping
    pipe_length_ft: float = 0.0
    pipe_diameter_in: float = 6.0
    pipe_c_factor: float = 120.0
    elevation_diff_ft: float = 0.0

    # Standard fittings from library
    fittings: list[StandardFitting] = field(default_factory=list)

    # Device losses (BFP, meters - keep custom since they vary widely)
    devices: list[DeviceLoss] = field(default_factory=list)

    # Sprinkler demand - direct entry
    sprinkler_flow_gpm: Optional[float] = None       # Sprinkler-only demand
    sprinkler_pressure_psi: Optional[float] = None   # Required pressure at BOR

    # Sprinkler demand - hazard-based (alternative to direct entry)
    hazard_class: Optional[str] = None
    design_area_sqft: Optional[float] = None
    density_gpm_sqft: Optional[float] = None

    # Hose stream allowance
    hose_stream_gpm: float = 0.0

    notes: str = ""


@dataclass
class DemandPoint:
    """A single point on the demand curve."""
    label: str                 # D1, D2, D3
    flow_gpm: float
    pressure_psi: float
    description: str           # What this point represents


@dataclass
class DemandResults:
    """Results of system demand analysis with 3-point demand curve."""
    # Hazard info (if used)
    hazard_class: Optional[str]
    hazard_name: Optional[str]
    design_area_sqft: float
    density_gpm_sqft: float

    # Calculated demands
    sprinkler_demand_gpm: float      # Density x area (or direct entry)
    hose_stream_gpm: float           # Hose allowance
    total_demand_gpm: float          # Sprinkler + hose stream

    # Loss breakdown at D3 (total flow)
    elevation_loss_psi: float
    pipe_friction_loss_psi: float
    fittings_friction_loss_psi: float
    device_loss_psi: float
    sprinkler_pressure_psi: float
    total_demand_pressure_psi: float  # Sum of all losses

    # Three-point demand curve
    d1: DemandPoint   # (0 GPM, elevation loss) - static head
    d2: DemandPoint   # (sprinkler flow, all losses at sprinkler flow)
    d3: DemandPoint   # (total flow, all losses at total flow) - pass/fail point

    # For plotting - the three points as a list
    demand_curve: list[tuple[float, float]]

    # Supply adequacy check (at D3)
    supply_at_demand_flow_psi: Optional[float]  # Supply pressure at total flow
    safety_margin_psi: Optional[float]          # Supply - demand (positive = adequate)
    is_adequate: Optional[bool]                 # True if supply >= demand at D3

    warnings: list[str] = field(default_factory=list)


# Keep old SprinklerDemand for backwards compatibility during transition
@dataclass
class SprinklerDemand:
    """DEPRECATED: Use SystemDemand instead."""
    demand_flow_gpm: Optional[float] = None
    demand_pressure_psi: Optional[float] = None
    hazard_class: Optional[str] = None
    design_area_sqft: Optional[float] = None
    density_gpm_sqft: Optional[float] = None
    hose_stream_gpm: Optional[float] = None
    system_friction_k: Optional[float] = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Core calculations
# ---------------------------------------------------------------------------

def calc_pitot_flow(
    coefficient: float,
    diameter_in: float,
    pitot_psi: float,
) -> float:
    """
    Freeman / Underwriters formula for discharge from a hydrant outlet.

        Q = 29.83 * c * d^2 * sqrt(p)

    Returns flow in GPM.
    """
    if pitot_psi <= 0:
        return 0.0
    return FLOW_CONSTANT * coefficient * (diameter_in ** 2) * math.sqrt(pitot_psi)


def calc_available_flow(
    static_psi: float,
    residual_psi: float,
    measured_flow_gpm: float,
    desired_residual_psi: float,
) -> float:
    """
    N^1.85 extrapolation of available flow at a desired residual pressure.

        Qd = Qr * [(Ps - Pd) / (Ps - Pr)]^(1/1.85)

    Returns available flow in GPM, or 0.0 if the desired residual
    exceeds the static pressure.
    """
    drop_test = static_psi - residual_psi
    drop_desired = static_psi - desired_residual_psi

    if drop_test <= 0 or drop_desired <= 0:
        return 0.0

    return measured_flow_gpm * (drop_desired / drop_test) ** HW_INVERSE


def calc_system_k_factor(
    static_psi: float,
    residual_psi: float,
    measured_flow_gpm: float,
) -> float:
    """
    System K-factor:  K = Qr / (Ps - Pr)^0.54

    Useful for quickly computing flow at any residual:  Q = K * (Ps - Pd)^0.54
    """
    drop = static_psi - residual_psi
    if drop <= 0:
        return 0.0
    return measured_flow_gpm / (drop ** HW_INVERSE)


def classify_hydrant(flow_at_20_psi: float) -> tuple[str, str]:
    """Return (class_letter, bonnet_color) per NFPA 291."""
    for cls, min_gpm, max_gpm, color in HYDRANT_CLASSES:
        if max_gpm is None and flow_at_20_psi >= min_gpm:
            return cls, color
        if max_gpm is not None and min_gpm <= flow_at_20_psi <= max_gpm:
            return cls, color
    return "C", "Red"


def round_flow(gpm: float) -> float:
    """Round per NFPA 291: nearest 100 GPM if >=1000, else nearest 50 GPM."""
    if gpm >= 1000:
        return round(gpm / 100) * 100
    return round(gpm / 50) * 50


def generate_supply_curve(
    static_psi: float,
    residual_psi: float,
    measured_flow_gpm: float,
    num_points: int = 50,
    min_residual_psi: float = 0.0,
) -> list[tuple[float, float]]:
    """
    Generate (flow_gpm, pressure_psi) pairs along the N^1.85 supply curve.

    Starts at (0, Ps) and sweeps residual pressure down to min_residual_psi.
    """
    curve: list[tuple[float, float]] = [(0.0, static_psi)]

    step = (static_psi - min_residual_psi) / num_points
    for i in range(1, num_points + 1):
        p = static_psi - (step * i)
        if p < min_residual_psi:
            p = min_residual_psi
        q = calc_available_flow(static_psi, residual_psi, measured_flow_gpm, p)
        curve.append((q, p))

    return curve


def calc_hw_friction_loss(
    flow_gpm: float,
    pipe_length_ft: float,
    pipe_diameter_in: float,
    c_factor: float,
) -> float:
    """
    Hazen-Williams friction loss through a pipe segment.

        pf = (4.52 * Q^1.85) / (C^1.85 * d^4.87)   [psi per foot]

    Returns total friction loss in psi for the given pipe length.
    """
    if flow_gpm <= 0 or pipe_length_ft <= 0:
        return 0.0
    psi_per_ft = (
        4.52 * (flow_gpm ** HW_EXPONENT)
        / ((c_factor ** HW_EXPONENT) * (pipe_diameter_in ** 4.87))
    )
    return psi_per_ft * pipe_length_ft


def calc_device_loss(device: DeviceLoss, flow_gpm: float) -> float:
    """Pressure loss through a single device at the given flow.

    Uses fixed_loss_psi if set, otherwise Cv formula: loss = (Q / Cv)^2.
    """
    if device.fixed_loss_psi is not None:
        return device.fixed_loss_psi
    if device.cv is not None and device.cv > 0:
        return (flow_gpm / device.cv) ** 2
    return 0.0


def calc_total_site_loss(
    flow_gpm: float,
    site: SiteConditions,
) -> tuple[float, float, float]:
    """Compute all losses from the hydrant to the building BOR.

    Returns (elevation_loss_psi, friction_loss_psi, device_loss_psi).
    """
    elevation_loss = site.elevation_diff_ft * PSI_PER_FOOT

    # Total equivalent pipe length = actual pipe + all fitting equivalents
    total_equiv_length = site.pipe_length_ft + sum(
        f.equivalent_length_ft for f in site.fittings
    )
    friction_loss = calc_hw_friction_loss(
        flow_gpm, total_equiv_length, site.pipe_diameter_in, site.pipe_c_factor,
    )

    device_loss = sum(calc_device_loss(d, flow_gpm) for d in site.devices)

    return elevation_loss, friction_loss, device_loss


def adjust_supply_curve(
    flow_test_results: FlowTestResults,
    site: SiteConditions,
) -> AdjustedSupplyResults:
    """Adjust the hydrant supply curve to the building base of riser (BOR).

    For each point (Q, P) on the raw supply curve, computes:
        P_adjusted = P - elevation_loss - friction_loss(Q) - device_loss(Q)

    Points where P_adjusted drops to zero or below are excluded.
    """
    warnings: list[str] = []
    raw_curve = flow_test_results.supply_curve

    # Losses at the test flow point (for the summary report)
    elev, fric, dev = calc_total_site_loss(flow_test_results.flow_gpm, site)
    total_at_test = elev + fric + dev

    if total_at_test >= flow_test_results.static_pressure_psi:
        warnings.append(
            f"Total site losses ({total_at_test:.1f} psi) exceed static pressure "
            f"({flow_test_results.static_pressure_psi:.1f} psi). "
            f"Water cannot reach the BOR without a fire pump."
        )

    # Build adjusted curve
    adjusted_curve: list[tuple[float, float]] = []
    for q, p in raw_curve:
        e, fr, dv = calc_total_site_loss(q, site)
        p_adj = p - e - fr - dv
        if p_adj < 0:
            p_adj = 0.0
        adjusted_curve.append((q, p_adj))

    # Compute adjusted available flows at standard residual targets
    # Walk the adjusted curve to find flow at each target pressure via
    # linear interpolation between curve points.
    adjusted_available: dict[int, float] = {}
    for target in STANDARD_RESIDUAL_TARGETS:
        target_f = float(target)
        # The adjusted static (Q=0) pressure
        if not adjusted_curve:
            continue
        adj_static = adjusted_curve[0][1]
        if target_f >= adj_static:
            continue  # target exceeds adjusted static

        # Find the two adjacent points that bracket target pressure
        found = False
        for j in range(1, len(adjusted_curve)):
            q_prev, p_prev = adjusted_curve[j - 1]
            q_curr, p_curr = adjusted_curve[j]
            if p_prev >= target_f >= p_curr:
                # Linear interpolation
                if p_prev == p_curr:
                    q_interp = q_curr
                else:
                    frac = (p_prev - target_f) / (p_prev - p_curr)
                    q_interp = q_prev + frac * (q_curr - q_prev)
                adjusted_available[target] = round_flow(q_interp)
                found = True
                break
        if not found and adjusted_curve[-1][1] >= target_f:
            # Target is above entire curve tail -- no flow at that pressure
            pass

    return AdjustedSupplyResults(
        site=site,
        elevation_loss_psi=round(elev, 2),
        friction_loss_at_test_flow_psi=round(fric, 2),
        device_loss_at_test_flow_psi=round(dev, 2),
        total_loss_at_test_flow_psi=round(total_at_test, 2),
        adjusted_curve=adjusted_curve,
        adjusted_available_flows=adjusted_available,
        warnings=warnings,
    )


def manual_adjust_supply_curve(
    flow_test_results: FlowTestResults,
    total_loss_psi: float,
) -> AdjustedSupplyResults:
    """Adjust the hydrant supply curve using a user-provided flat pressure loss.

    Subtracts a constant *total_loss_psi* from every point on the raw supply
    curve. This is appropriate when the user has already calculated (or
    measured) the overall pressure drop between the hydrant and the point of
    use and does not need the detailed pipe/elevation/device breakdown.
    """
    warnings: list[str] = []
    raw_curve = flow_test_results.supply_curve

    if total_loss_psi >= flow_test_results.static_pressure_psi:
        warnings.append(
            f"Manual loss ({total_loss_psi:.1f} psi) exceeds static pressure "
            f"({flow_test_results.static_pressure_psi:.1f} psi). "
            f"Water cannot reach the point of use without a fire pump."
        )

    # Build adjusted curve -- simple flat offset
    adjusted_curve: list[tuple[float, float]] = []
    for q, p in raw_curve:
        p_adj = p - total_loss_psi
        if p_adj < 0:
            p_adj = 0.0
        adjusted_curve.append((q, p_adj))

    # Compute adjusted available flows via linear interpolation
    adjusted_available: dict[int, float] = {}
    for target in STANDARD_RESIDUAL_TARGETS:
        target_f = float(target)
        if not adjusted_curve:
            continue
        adj_static = adjusted_curve[0][1]
        if target_f >= adj_static:
            continue
        for j in range(1, len(adjusted_curve)):
            q_prev, p_prev = adjusted_curve[j - 1]
            q_curr, p_curr = adjusted_curve[j]
            if p_prev >= target_f >= p_curr:
                if p_prev == p_curr:
                    q_interp = q_curr
                else:
                    frac = (p_prev - target_f) / (p_prev - p_curr)
                    q_interp = q_prev + frac * (q_curr - q_prev)
                adjusted_available[target] = round_flow(q_interp)
                break

    # Build a minimal SiteConditions for the result object
    dummy_site = SiteConditions(
        pipe_length_ft=0.0,
        pipe_diameter_in=0.0,
        elevation_diff_ft=0.0,
    )

    return AdjustedSupplyResults(
        site=dummy_site,
        elevation_loss_psi=0.0,
        friction_loss_at_test_flow_psi=0.0,
        device_loss_at_test_flow_psi=0.0,
        total_loss_at_test_flow_psi=round(total_loss_psi, 2),
        adjusted_curve=adjusted_curve,
        adjusted_available_flows=adjusted_available,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Sprinkler demand calculations
# ---------------------------------------------------------------------------

def calculate_sprinkler_demand(demand: SprinklerDemand) -> DemandResults:
    """Calculate sprinkler system hydraulic demand and generate demand curve.

    The demand curve represents the pressure required at BOR as flow increases.
    It slopes upward following the N^1.85 relationship: P = k * Q^1.85

    Returns DemandResults with the demand point, demand curve, and parameters.
    """
    warnings: list[str] = []
    hazard_name: Optional[str] = None
    hazard_class = demand.hazard_class

    # Determine density, area, and hose stream
    if demand.demand_flow_gpm is not None and demand.demand_pressure_psi is not None:
        # Direct entry mode
        sprinkler_demand = demand.demand_flow_gpm
        demand_pressure = demand.demand_pressure_psi
        density = 0.0
        area = 0.0
        hose_stream = demand.hose_stream_gpm if demand.hose_stream_gpm is not None else 0.0

    elif hazard_class is not None and hazard_class in NFPA13_HAZARD_CLASSES:
        # Hazard-based calculation
        hc = NFPA13_HAZARD_CLASSES[hazard_class]
        hazard_name = hc["name"]

        density = demand.density_gpm_sqft if demand.density_gpm_sqft else hc["density_gpm_sqft"]
        area = demand.design_area_sqft if demand.design_area_sqft else hc["design_area_sqft"]
        hose_stream = demand.hose_stream_gpm if demand.hose_stream_gpm is not None else hc["hose_stream_gpm"]

        sprinkler_demand = density * area

        # For hazard-based, we need demand_pressure_psi to be provided separately
        # or we use a typical BOR pressure estimate
        if demand.demand_pressure_psi is not None:
            demand_pressure = demand.demand_pressure_psi
        else:
            # Estimate: typical remote sprinkler needs ~7 psi + some system friction
            # User should provide actual calculated value for accuracy
            demand_pressure = 50.0  # Conservative default
            warnings.append(
                "No BOR pressure specified. Using default 50 psi. "
                "For accurate analysis, enter the actual required BOR pressure from hydraulic calculations."
            )
    else:
        raise ValueError(
            "Must provide either (demand_flow_gpm + demand_pressure_psi) "
            "or a valid hazard_class from NFPA13_HAZARD_CLASSES."
        )

    total_demand = sprinkler_demand + hose_stream

    # Generate demand curve
    # The curve follows P = k * Q^1.85 where k = demand_pressure / total_demand^1.85
    # This assumes the system friction follows N^1.85 from zero flow
    if demand.system_friction_k is not None:
        k = demand.system_friction_k
    elif total_demand > 0:
        k = demand_pressure / (total_demand ** HW_EXPONENT)
    else:
        k = 0.0

    demand_curve: list[tuple[float, float]] = []
    # Generate points from 0 to total_demand * 1.2 (a bit beyond for plotting)
    max_q = total_demand * 1.2 if total_demand > 0 else 1000.0
    num_points = 50
    for i in range(num_points + 1):
        q = (i / num_points) * max_q
        if q > 0:
            p = k * (q ** HW_EXPONENT)
        else:
            p = 0.0
        demand_curve.append((q, p))

    return DemandResults(
        hazard_class=hazard_class,
        hazard_name=hazard_name,
        design_area_sqft=area,
        density_gpm_sqft=density,
        sprinkler_demand_gpm=round(sprinkler_demand, 1),
        hose_stream_gpm=round(hose_stream, 1),
        total_demand_gpm=round(total_demand, 1),
        demand_pressure_psi=round(demand_pressure, 1),
        demand_curve=demand_curve,
        supply_at_demand_flow_psi=None,
        safety_margin_psi=None,
        is_adequate=None,
        warnings=warnings,
    )


def check_supply_adequacy(
    supply_curve: list[tuple[float, float]],
    demand_results: DemandResults,
) -> DemandResults:
    """Check if the supply curve provides adequate pressure at the demand flow.

    Interpolates the supply curve at the total demand flow and compares
    to the required demand pressure. Updates the DemandResults with:
      - supply_at_demand_flow_psi
      - safety_margin_psi (positive = adequate)
      - is_adequate (True/False)

    Pass in the adjusted supply curve (at BOR) if site losses apply.
    """
    demand_flow = demand_results.total_demand_gpm
    demand_pressure = demand_results.demand_pressure_psi
    warnings = demand_results.warnings[:]

    # Find supply pressure at demand flow via linear interpolation
    supply_at_demand: Optional[float] = None
    for j in range(1, len(supply_curve)):
        q_prev, p_prev = supply_curve[j - 1]
        q_curr, p_curr = supply_curve[j]
        if q_prev <= demand_flow <= q_curr:
            if q_curr == q_prev:
                supply_at_demand = p_curr
            else:
                frac = (demand_flow - q_prev) / (q_curr - q_prev)
                supply_at_demand = p_prev + frac * (p_curr - p_prev)
            break

    # Handle case where demand flow exceeds supply curve range
    if supply_at_demand is None:
        if demand_flow > supply_curve[-1][0]:
            # Extrapolate (supply likely zero or negative)
            supply_at_demand = 0.0
            warnings.append(
                f"Demand flow ({demand_flow:,.0f} GPM) exceeds supply curve range. "
                f"Water supply cannot deliver this flow."
            )
        else:
            # Demand flow is below curve start (shouldn't happen, but handle it)
            supply_at_demand = supply_curve[0][1]

    safety_margin = supply_at_demand - demand_pressure
    is_adequate = safety_margin >= 0

    if not is_adequate:
        warnings.append(
            f"INADEQUATE SUPPLY: Demand requires {demand_pressure:.0f} psi at "
            f"{demand_flow:,.0f} GPM, but supply only provides {supply_at_demand:.0f} psi. "
            f"Shortfall: {abs(safety_margin):.1f} psi. A fire pump may be required."
        )

    return DemandResults(
        hazard_class=demand_results.hazard_class,
        hazard_name=demand_results.hazard_name,
        design_area_sqft=demand_results.design_area_sqft,
        density_gpm_sqft=demand_results.density_gpm_sqft,
        sprinkler_demand_gpm=demand_results.sprinkler_demand_gpm,
        hose_stream_gpm=demand_results.hose_stream_gpm,
        total_demand_gpm=demand_results.total_demand_gpm,
        demand_pressure_psi=demand_results.demand_pressure_psi,
        demand_curve=demand_results.demand_curve,
        elevation_loss_psi=0.0,
        pipe_friction_loss_psi=0.0,
        fittings_friction_loss_psi=0.0,
        device_loss_psi=0.0,
        total_demand_pressure_psi=demand_results.demand_pressure_psi,
        d1=DemandPoint("D1", 0.0, 0.0, "Static"),
        d2=DemandPoint("D2", demand_results.sprinkler_demand_gpm,
                       demand_results.demand_pressure_psi, "Sprinkler demand"),
        d3=DemandPoint("D3", demand_results.total_demand_gpm,
                       demand_results.demand_pressure_psi, "Total demand"),
        supply_at_demand_flow_psi=round(supply_at_demand, 1),
        safety_margin_psi=round(safety_margin, 1),
        is_adequate=is_adequate,
        warnings=warnings,
    )


def get_fitting_equivalent_length(fitting: StandardFitting) -> float:
    """Look up equivalent length for a standard fitting at the given pipe size.

    Returns the equivalent length in feet, or 0 if the fitting/size is not found.
    """
    fitting_data = STANDARD_FITTINGS.get(fitting.fitting_type)
    if fitting_data is None:
        return 0.0

    # Try exact match first
    if fitting.pipe_diameter_in in fitting_data:
        return fitting_data[fitting.pipe_diameter_in] * fitting.quantity

    # Find closest size (interpolate between known sizes)
    sizes = sorted(fitting_data.keys())
    if fitting.pipe_diameter_in < sizes[0]:
        return fitting_data[sizes[0]] * fitting.quantity
    if fitting.pipe_diameter_in > sizes[-1]:
        return fitting_data[sizes[-1]] * fitting.quantity

    # Linear interpolation
    for i in range(len(sizes) - 1):
        if sizes[i] <= fitting.pipe_diameter_in <= sizes[i + 1]:
            frac = (fitting.pipe_diameter_in - sizes[i]) / (sizes[i + 1] - sizes[i])
            eq_len = fitting_data[sizes[i]] + frac * (fitting_data[sizes[i + 1]] - fitting_data[sizes[i]])
            return eq_len * fitting.quantity

    return 0.0


def calculate_system_demand(
    demand: SystemDemand,
    supply_curve: Optional[list[tuple[float, float]]] = None,
) -> DemandResults:
    """Calculate 3-point demand curve for a sprinkler system.

    The demand curve has three key points:
      D1 (0 GPM): Elevation head loss only - the static starting pressure
      D2 (sprinkler flow): All losses at sprinkler-only flow + sprinkler pressure
      D3 (total flow): All losses at total flow + sprinkler pressure (pass/fail point)

    If supply_curve is provided, checks supply adequacy at D3.
    """
    warnings: list[str] = []
    hazard_class = demand.hazard_class
    hazard_name: Optional[str] = None

    # Determine sprinkler flow and pressure
    if demand.sprinkler_flow_gpm is not None and demand.sprinkler_pressure_psi is not None:
        # Direct entry mode
        sprinkler_flow = demand.sprinkler_flow_gpm
        sprinkler_pressure = demand.sprinkler_pressure_psi
        density = 0.0
        area = 0.0
    elif hazard_class is not None and hazard_class in NFPA13_HAZARD_CLASSES:
        # Hazard-based calculation
        hc = NFPA13_HAZARD_CLASSES[hazard_class]
        hazard_name = hc["name"]
        density = demand.density_gpm_sqft if demand.density_gpm_sqft else hc["density_gpm_sqft"]
        area = demand.design_area_sqft if demand.design_area_sqft else hc["design_area_sqft"]
        sprinkler_flow = density * area

        if demand.sprinkler_pressure_psi is not None:
            sprinkler_pressure = demand.sprinkler_pressure_psi
        else:
            sprinkler_pressure = 50.0
            warnings.append(
                "No sprinkler pressure specified. Using default 50 psi. "
                "For accurate analysis, enter the actual required BOR pressure."
            )
    else:
        raise ValueError(
            "Must provide either (sprinkler_flow_gpm + sprinkler_pressure_psi) "
            "or a valid hazard_class."
        )

    hose_stream = demand.hose_stream_gpm
    total_flow = sprinkler_flow + hose_stream

    # Calculate losses at each flow point
    # D1: 0 GPM - only elevation (static head)
    elevation_loss = demand.elevation_diff_ft * PSI_PER_FOOT

    # Calculate equivalent length from standard fittings
    fittings_equiv_length = sum(
        get_fitting_equivalent_length(f) for f in demand.fittings
    )

    # D2: Losses at sprinkler flow
    pipe_friction_d2 = calc_hw_friction_loss(
        sprinkler_flow, demand.pipe_length_ft, demand.pipe_diameter_in, demand.pipe_c_factor
    )
    fittings_friction_d2 = calc_hw_friction_loss(
        sprinkler_flow, fittings_equiv_length, demand.pipe_diameter_in, demand.pipe_c_factor
    )
    device_loss_d2 = sum(calc_device_loss(d, sprinkler_flow) for d in demand.devices)
    total_losses_d2 = elevation_loss + pipe_friction_d2 + fittings_friction_d2 + device_loss_d2
    d2_pressure = total_losses_d2 + sprinkler_pressure

    # D3: Losses at total flow (sprinkler + hose)
    pipe_friction_d3 = calc_hw_friction_loss(
        total_flow, demand.pipe_length_ft, demand.pipe_diameter_in, demand.pipe_c_factor
    )
    fittings_friction_d3 = calc_hw_friction_loss(
        total_flow, fittings_equiv_length, demand.pipe_diameter_in, demand.pipe_c_factor
    )
    device_loss_d3 = sum(calc_device_loss(d, total_flow) for d in demand.devices)
    total_losses_d3 = elevation_loss + pipe_friction_d3 + fittings_friction_d3 + device_loss_d3
    d3_pressure = total_losses_d3 + sprinkler_pressure

    # Create the three demand points
    d1 = DemandPoint(
        label="D1",
        flow_gpm=0.0,
        pressure_psi=round(elevation_loss, 1),
        description="Elevation head (static)",
    )
    d2 = DemandPoint(
        label="D2",
        flow_gpm=round(sprinkler_flow, 1),
        pressure_psi=round(d2_pressure, 1),
        description="Sprinkler demand",
    )
    d3 = DemandPoint(
        label="D3",
        flow_gpm=round(total_flow, 1),
        pressure_psi=round(d3_pressure, 1),
        description="Total demand (sprinkler + hose)",
    )

    # Demand curve is just the three points
    demand_curve = [
        (d1.flow_gpm, d1.pressure_psi),
        (d2.flow_gpm, d2.pressure_psi),
        (d3.flow_gpm, d3.pressure_psi),
    ]

    # Check supply adequacy at D3 if supply curve provided
    supply_at_d3: Optional[float] = None
    safety_margin: Optional[float] = None
    is_adequate: Optional[bool] = None

    if supply_curve:
        # Find supply pressure at D3 flow via linear interpolation
        for j in range(1, len(supply_curve)):
            q_prev, p_prev = supply_curve[j - 1]
            q_curr, p_curr = supply_curve[j]
            if q_prev <= total_flow <= q_curr:
                if q_curr == q_prev:
                    supply_at_d3 = p_curr
                else:
                    frac = (total_flow - q_prev) / (q_curr - q_prev)
                    supply_at_d3 = p_prev + frac * (p_curr - p_prev)
                break

        if supply_at_d3 is None:
            if total_flow > supply_curve[-1][0]:
                supply_at_d3 = 0.0
                warnings.append(
                    f"Total demand ({total_flow:,.0f} GPM) exceeds supply curve range."
                )
            else:
                supply_at_d3 = supply_curve[0][1]

        safety_margin = supply_at_d3 - d3_pressure
        is_adequate = safety_margin >= 0

        if not is_adequate:
            warnings.append(
                f"INADEQUATE SUPPLY: Demand requires {d3_pressure:.0f} psi at "
                f"{total_flow:,.0f} GPM, but supply provides {supply_at_d3:.0f} psi. "
                f"Shortfall: {abs(safety_margin):.1f} psi."
            )

    return DemandResults(
        hazard_class=hazard_class,
        hazard_name=hazard_name,
        design_area_sqft=area,
        density_gpm_sqft=density,
        sprinkler_demand_gpm=round(sprinkler_flow, 1),
        hose_stream_gpm=round(hose_stream, 1),
        total_demand_gpm=round(total_flow, 1),
        elevation_loss_psi=round(elevation_loss, 2),
        pipe_friction_loss_psi=round(pipe_friction_d3, 2),
        fittings_friction_loss_psi=round(fittings_friction_d3, 2),
        device_loss_psi=round(device_loss_d3, 2),
        sprinkler_pressure_psi=round(sprinkler_pressure, 1),
        total_demand_pressure_psi=round(d3_pressure, 1),
        d1=d1,
        d2=d2,
        d3=d3,
        demand_curve=demand_curve,
        supply_at_demand_flow_psi=round(supply_at_d3, 1) if supply_at_d3 else None,
        safety_margin_psi=round(safety_margin, 1) if safety_margin else None,
        is_adequate=is_adequate,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def analyze_flow_test(test: FlowTestInput) -> FlowTestResults:
    """Run full N^1.85 analysis on a single flow test.

    Accepts flow as either:
      - flow_gpm provided directly, OR
      - pitot_pressure_psi + outlet details to compute via Freeman formula.
    If both are given, flow_gpm takes precedence.
    """
    warnings: list[str] = []

    # --- Validate pressure inputs ---
    if test.static_pressure_psi <= 0:
        raise ValueError("Static pressure must be positive.")
    if test.residual_pressure_psi <= 0:
        raise ValueError("Residual pressure must be positive.")
    if test.residual_pressure_psi >= test.static_pressure_psi:
        raise ValueError(
            "Residual pressure must be less than static pressure "
            "(water must be flowing to create a pressure drop)."
        )

    # --- Determine measured flow ---
    if test.flow_gpm is not None and test.flow_gpm > 0:
        # Flow provided directly
        measured_flow = test.flow_gpm
        flow_source = "direct"
    elif test.pitot_pressure_psi is not None and test.pitot_pressure_psi > 0:
        # Compute from pitot reading
        single_outlet_flow = calc_pitot_flow(
            test.outlet_coefficient,
            test.outlet_diameter_in,
            test.pitot_pressure_psi,
        )
        measured_flow = single_outlet_flow * test.num_outlets_flowing
        flow_source = "pitot"

        # Check pitot range (NFPA 291 recommends 10-30 psi)
        if test.pitot_pressure_psi < 10:
            warnings.append(
                f"Pitot pressure ({test.pitot_pressure_psi} psi) is below the "
                f"recommended 10 psi minimum. Consider using 2.5\" outlets."
            )
        elif test.pitot_pressure_psi > 30:
            warnings.append(
                f"Pitot pressure ({test.pitot_pressure_psi} psi) exceeds the "
                f"recommended 30 psi maximum."
            )
    else:
        raise ValueError(
            "Must provide either flow_gpm or pitot_pressure_psi "
            "(with outlet details) to determine test flow."
        )

    # Check for adequate pressure drop (NFPA 291 recommends >= 25%)
    drop_psi = test.static_pressure_psi - test.residual_pressure_psi
    drop_pct = (drop_psi / test.static_pressure_psi) * 100.0

    if drop_pct < 10:
        warnings.append(
            f"Pressure drop from hydrant flow test is only {drop_pct:.1f}% -- AWWA recommends at least "
            f"10 psi drop; NFPA 291 recommends at least a 25% drop from static to residual. "
            f"Results may be unreliable. Consider flowing additional hydrants."
        )
    elif drop_pct < 25:
        warnings.append(
            f"Pressure drop is {drop_pct:.1f}% -- below the NFPA 291 recommended "
            f"minimum of 25%. Results may have reduced accuracy."
        )

    # --- System K-factor ---
    k_factor = calc_system_k_factor(
        test.static_pressure_psi,
        test.residual_pressure_psi,
        measured_flow,
    )

    # --- Available flows at standard residual targets ---
    available: dict[int, float] = {}
    for target in STANDARD_RESIDUAL_TARGETS:
        if target >= test.static_pressure_psi:
            continue  # can't have residual >= static
        raw = calc_available_flow(
            test.static_pressure_psi,
            test.residual_pressure_psi,
            measured_flow,
            float(target),
        )
        available[target] = round_flow(raw)

    # --- NFPA 291 classification ---
    flow_20 = available.get(20, 0.0)
    hydrant_cls, hydrant_color = classify_hydrant(flow_20)

    # --- Supply curve for graphing ---
    curve = generate_supply_curve(
        test.static_pressure_psi,
        test.residual_pressure_psi,
        measured_flow,
    )

    return FlowTestResults(
        static_pressure_psi=test.static_pressure_psi,
        residual_pressure_psi=test.residual_pressure_psi,
        flow_gpm=round(measured_flow, 1),
        flow_source=flow_source,
        pitot_pressure_psi=test.pitot_pressure_psi,
        outlet_diameter_in=test.outlet_diameter_in if flow_source == "pitot" else None,
        outlet_coefficient=test.outlet_coefficient if flow_source == "pitot" else None,
        num_outlets_flowing=test.num_outlets_flowing if flow_source == "pitot" else None,
        pressure_drop_psi=round(drop_psi, 1),
        pressure_drop_pct=round(drop_pct, 1),
        system_k_factor=round(k_factor, 2),
        available_flows=available,
        hydrant_class=hydrant_cls,
        hydrant_color=hydrant_color,
        supply_curve=curve,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Output: N^1.85 graph data
# ---------------------------------------------------------------------------

def print_results(results: FlowTestResults, test: FlowTestInput) -> None:
    """Print a formatted summary and the supply curve data to stdout."""
    sep = "=" * 68

    print(f"\n{sep}")
    print("  FIRE HYDRANT FLOW TEST ANALYSIS - N^1.85 Method")
    print(sep)

    if test.location:
        print(f"  Location:        {test.location}")
    if test.hydrant_id:
        print(f"  Test Hydrant:    {test.hydrant_id}")
    if test.flow_hydrant_id:
        print(f"  Flow Hydrant:    {test.flow_hydrant_id}")
    if test.test_date:
        print(f"  Test Date:       {test.test_date}")
    print()

    print("  MEASURED DATA")
    print(f"  {'Static Pressure (Ps):':<30} {results.static_pressure_psi:>8.1f} psi")
    print(f"  {'Residual Pressure (Pr):':<30} {results.residual_pressure_psi:>8.1f} psi")
    print(f"  {'Test Flow (Qr):':<30} {results.flow_gpm:>8.1f} GPM")
    if results.flow_source == "pitot":
        print(f"  {'  (computed from pitot)':<30}")
        print(f"  {'Pitot Pressure (Pp):':<30} {results.pitot_pressure_psi:>8.1f} psi")
        print(f"  {'Outlet Diameter:':<30} {results.outlet_diameter_in:>8.2f} in")
        print(f"  {'Outlet Coefficient (c):':<30} {results.outlet_coefficient:>8.2f}")
        print(f"  {'Outlets Flowing:':<30} {results.num_outlets_flowing:>8d}")
    else:
        print(f"  {'  (direct measurement)':<30}")
    print()

    print("  CALCULATED RESULTS")
    print(f"  {'Pressure Drop:':<30} {results.pressure_drop_psi:>8.1f} psi ({results.pressure_drop_pct:.1f}%)")
    print(f"  {'System K-factor:':<30} {results.system_k_factor:>8.2f}")
    print()

    print("  AVAILABLE FLOW AT STANDARD RESIDUAL PRESSURES")
    print(f"  {'Residual (psi)':<20} {'Available Flow (GPM)':>20}")
    print(f"  {'-' * 40}")
    for target_psi in sorted(results.available_flows.keys()):
        gpm = results.available_flows[target_psi]
        marker = " <-- NFPA 291 standard" if target_psi == 20 else ""
        print(f"  {target_psi:<20d} {gpm:>20.0f}{marker}")
    print()

    print(f"  NFPA 291 HYDRANT CLASSIFICATION")
    print(f"  {'Class:':<20} {results.hydrant_class}")
    print(f"  {'Bonnet/Cap Color:':<20} {results.hydrant_color}")
    flow_20 = results.available_flows.get(20, 0)
    print(f"  {'Flow @ 20 psi:':<20} {flow_20:.0f} GPM")
    print()

    # Warnings
    if results.warnings:
        print("  WARNINGS")
        for w in results.warnings:
            print(f"  WARNING: {w}")
        print()

    # Supply curve data table
    print("  N^1.85 WATER SUPPLY CURVE DATA")
    print(f"  (Use these points to plot the supply curve on N^1.85 graph paper)")
    print(f"  {'Flow (GPM)':>12}  {'Pressure (psi)':>15}")
    print(f"  {'-' * 28}")

    # Print a subset of curve points to keep output manageable
    curve = results.supply_curve
    # Select ~20 evenly spaced points including first and last
    step = max(1, len(curve) // 20)
    indices = list(range(0, len(curve), step))
    if (len(curve) - 1) not in indices:
        indices.append(len(curve) - 1)

    for i in indices:
        q, p = curve[i]
        print(f"  {q:>12.1f}  {p:>15.1f}")

    print(f"\n{sep}\n")


def print_adjusted_results(adj: AdjustedSupplyResults) -> None:
    """Print the adjusted supply curve summary."""
    sep = "=" * 68

    print(f"\n{sep}")
    print("  ADJUSTED SUPPLY AT BUILDING (Base of Riser)")
    print(sep)

    print("  SITE PARAMETERS")
    print(f"  {'Pipe Length:':<30} {adj.site.pipe_length_ft:>8.1f} ft")
    print(f"  {'Pipe Diameter:':<30} {adj.site.pipe_diameter_in:>8.2f} in")
    print(f"  {'Pipe C-factor:':<30} {adj.site.pipe_c_factor:>8.1f}")
    print(f"  {'Elevation Difference:':<30} {adj.site.elevation_diff_ft:>8.1f} ft")

    if adj.site.fittings:
        total_equiv = sum(f.equivalent_length_ft for f in adj.site.fittings)
        print(f"  {'Fittings (equiv. length):':<30} {total_equiv:>8.1f} ft")
        for f in adj.site.fittings:
            print(f"    {f.description:<26} {f.equivalent_length_ft:>8.1f} ft")

    if adj.site.devices:
        print(f"  {'Devices:':<30}")
        for d in adj.site.devices:
            if d.fixed_loss_psi is not None:
                print(f"    {d.description:<26} {d.fixed_loss_psi:>8.1f} psi (fixed)")
            elif d.cv is not None:
                print(f"    {d.description:<26}   Cv = {d.cv:.0f}")
    print()

    print("  LOSSES AT TEST FLOW")
    print(f"  {'Elevation:':<30} {adj.elevation_loss_psi:>8.2f} psi")
    print(f"  {'Pipe Friction:':<30} {adj.friction_loss_at_test_flow_psi:>8.2f} psi")
    print(f"  {'Devices:':<30} {adj.device_loss_at_test_flow_psi:>8.2f} psi")
    print(f"  {'Total:':<30} {adj.total_loss_at_test_flow_psi:>8.2f} psi")
    print()

    print("  ADJUSTED AVAILABLE FLOW AT STANDARD RESIDUAL PRESSURES")
    if adj.adjusted_available_flows:
        print(f"  {'Residual (psi)':<20} {'Available Flow (GPM)':>20}")
        print(f"  {'-' * 40}")
        for target_psi in sorted(adj.adjusted_available_flows.keys()):
            gpm = adj.adjusted_available_flows[target_psi]
            marker = " <-- NFPA 291 standard" if target_psi == 20 else ""
            print(f"  {target_psi:<20d} {gpm:>20.0f}{marker}")
    else:
        print("  No flow available at standard residual pressures.")
        print("  A fire pump is likely required.")
    print()

    # Warnings
    if adj.warnings:
        print("  WARNINGS")
        for w in adj.warnings:
            print(f"  WARNING: {w}")
        print()

    # Adjusted curve data
    print("  ADJUSTED N^1.85 WATER SUPPLY CURVE (at BOR)")
    print(f"  {'Flow (GPM)':>12}  {'Pressure (psi)':>15}")
    print(f"  {'-' * 28}")

    curve = adj.adjusted_curve
    step = max(1, len(curve) // 20)
    indices = list(range(0, len(curve), step))
    if (len(curve) - 1) not in indices:
        indices.append(len(curve) - 1)

    for i in indices:
        q, p = curve[i]
        print(f"  {q:>12.1f}  {p:>15.1f}")

    print(f"\n{sep}\n")


def export_curve_csv(results: FlowTestResults, path: Path) -> None:
    """Write the supply curve data to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flow_gpm", "pressure_psi"])
        for q, p in results.supply_curve:
            writer.writerow([round(q, 2), round(p, 2)])
    print(f"  Supply curve exported to: {path}")


def export_results_json(
    results: FlowTestResults,
    test: FlowTestInput,
    path: Path,
) -> None:
    """Write full results to a JSON file."""
    data = {
        "input": asdict(test),
        "results": {
            "flow_gpm": results.flow_gpm,
            "flow_source": results.flow_source,
            "pressure_drop_psi": results.pressure_drop_psi,
            "pressure_drop_pct": results.pressure_drop_pct,
            "system_k_factor": results.system_k_factor,
            "available_flows": {
                str(k): v for k, v in results.available_flows.items()
            },
            "hydrant_class": results.hydrant_class,
            "hydrant_color": results.hydrant_color,
            "warnings": results.warnings,
        },
        "supply_curve": [
            {"flow_gpm": round(q, 2), "pressure_psi": round(p, 2)}
            for q, p in results.supply_curve
        ],
        "metadata": {
            "method": "N^1.85 (Hazen-Williams)",
            "flow_formula": "Q = 29.83 * c * d^2 * sqrt(p)  (when pitot used)",
            "extrapolation_formula": "Qd = Qr * [(Ps - Pd) / (Ps - Pr)]^0.54",
            "reference": "NFPA 291",
            "generated": datetime.now().isoformat(),
        },
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Full results exported to: {path}")


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def load_from_json(path: Path) -> FlowTestInput:
    """Load flow test input from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    return FlowTestInput(**data)


def load_from_csv(path: Path) -> list[FlowTestInput]:
    """
    Load one or more flow test inputs from a CSV file.

    Expected columns (minimum required):
      static_pressure_psi, residual_pressure_psi, and either
      flow_gpm or pitot_pressure_psi (+ outlet details).

    Optional columns match FlowTestInput field names.
    """
    # Map field names to their conversion functions
    _FLOAT_FIELDS = {
        "static_pressure_psi", "residual_pressure_psi", "flow_gpm",
        "pitot_pressure_psi", "outlet_diameter_in", "outlet_coefficient",
    }
    _INT_FIELDS = {"num_outlets_flowing"}

    tests: list[FlowTestInput] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kwargs: dict = {}
            for fld in FlowTestInput.__dataclass_fields__:
                if fld in row and row[fld].strip():
                    val = row[fld].strip()
                    if fld in _FLOAT_FIELDS:
                        kwargs[fld] = float(val)
                    elif fld in _INT_FIELDS:
                        kwargs[fld] = int(val)
                    else:
                        kwargs[fld] = val
            tests.append(FlowTestInput(**kwargs))
    return tests


def prompt_interactive() -> FlowTestInput:
    """Prompt the user interactively for flow test data."""
    print("\n--- Fire Hydrant Flow Test Data Entry ---\n")

    def ask_float(prompt: str, default: Optional[float] = None) -> float:
        suffix = f" [{default}]" if default is not None else ""
        while True:
            raw = input(f"  {prompt}{suffix}: ").strip()
            if not raw and default is not None:
                return default
            try:
                return float(raw)
            except ValueError:
                print("    Please enter a valid number.")

    def ask_str(prompt: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        raw = input(f"  {prompt}{suffix}: ").strip()
        return raw if raw else default

    def ask_int(prompt: str, default: int = 1) -> int:
        suffix = f" [{default}]"
        while True:
            raw = input(f"  {prompt}{suffix}: ").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError:
                print("    Please enter a valid integer.")

    # Required pressures
    static = ask_float("Static pressure Ps (psi)")
    residual = ask_float("Residual pressure Pr (psi)")

    # Flow rate -- direct or via pitot
    print("\n  Enter the flow rate directly, or leave blank to compute from pitot reading.")
    flow_raw = input("  Flow rate Qr (GPM) [blank to use pitot]: ").strip()

    flow_gpm: Optional[float] = None
    pitot: Optional[float] = None
    coeff: float = 0.90
    diameter: float = 2.5
    num_outlets: int = 1

    if flow_raw:
        flow_gpm = float(flow_raw)
    else:
        pitot = ask_float("Pitot pressure Pp (psi)")
        print("\n  Outlet types:  smooth=0.90  square=0.80  projecting=0.70  flow_tube=0.95")
        coeff = ask_float("Outlet coefficient (c)", default=0.90)
        diameter = ask_float("Outlet diameter (inches)", default=2.5)
        num_outlets = ask_int("Number of outlets flowing", default=1)

    # Optional metadata
    print()
    location = ask_str("Location / address", "")
    hydrant_id = ask_str("Test hydrant ID", "")
    flow_hydrant_id = ask_str("Flow hydrant ID", "")
    test_date = ask_str("Test date", datetime.now().strftime("%Y-%m-%d"))
    notes = ask_str("Notes", "")

    return FlowTestInput(
        static_pressure_psi=static,
        residual_pressure_psi=residual,
        flow_gpm=flow_gpm,
        pitot_pressure_psi=pitot,
        outlet_diameter_in=diameter,
        outlet_coefficient=coeff,
        num_outlets_flowing=num_outlets,
        test_date=test_date,
        location=location,
        hydrant_id=hydrant_id,
        flow_hydrant_id=flow_hydrant_id,
        notes=notes,
    )


def prompt_site_conditions() -> SiteConditions:
    """Prompt the user interactively for site piping / building parameters."""
    print("\n--- Site Adjustment: Hydrant to Building BOR ---\n")

    def ask_float(prompt: str, default: Optional[float] = None) -> float:
        suffix = f" [{default}]" if default is not None else ""
        while True:
            raw = input(f"  {prompt}{suffix}: ").strip()
            if not raw and default is not None:
                return default
            try:
                return float(raw)
            except ValueError:
                print("    Please enter a valid number.")

    # Required
    pipe_length = ask_float("Pipe length, hydrant to BOR (ft)")
    pipe_diameter = ask_float("Pipe inside diameter (in)")
    elevation = ask_float("Elevation difference, hydrant to BOR (ft, positive=up)")

    # Optional C-factor
    print("\n  Common C-factors:  PVC=150  cement-lined DI=140  steel=120  unlined CI=100")
    c_factor = ask_float("Pipe C-factor", default=120.0)

    # Optional fittings
    fittings: list[FittingLoss] = []
    print("\n  Enter fittings as equivalent pipe lengths (blank description to stop).")
    while True:
        desc = input("    Fitting description [blank to skip/done]: ").strip()
        if not desc:
            break
        eq_len = ask_float(f"    Equivalent length for '{desc}' (ft)")
        fittings.append(FittingLoss(description=desc, equivalent_length_ft=eq_len))

    # Optional devices
    devices: list[DeviceLoss] = []
    print("\n  Enter devices with pressure losses (blank description to stop).")
    print("  For each device, provide either a fixed loss (psi) or a Cv value.")
    while True:
        desc = input("    Device description [blank to skip/done]: ").strip()
        if not desc:
            break
        mode = input("    Loss type - (f)ixed psi or (c)v? [f]: ").strip().lower()
        if mode == "c":
            cv_val = ask_float(f"    Cv for '{desc}'")
            devices.append(DeviceLoss(description=desc, cv=cv_val))
        else:
            fixed = ask_float(f"    Fixed loss for '{desc}' (psi)")
            devices.append(DeviceLoss(description=desc, fixed_loss_psi=fixed))

    return SiteConditions(
        pipe_length_ft=pipe_length,
        pipe_diameter_in=pipe_diameter,
        elevation_diff_ft=elevation,
        pipe_c_factor=c_factor,
        fittings=fittings,
        devices=devices,
    )


def load_site_from_json(path: Path) -> SiteConditions:
    """Load site conditions from a JSON file."""
    with open(path) as f:
        data = json.load(f)

    fittings = [
        FittingLoss(**f) for f in data.pop("fittings", [])
    ]
    devices = [
        DeviceLoss(**d) for d in data.pop("devices", [])
    ]
    return SiteConditions(**data, fittings=fittings, devices=devices)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fire Hydrant Flow Test Analyzer - N^1.85 Method",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python fire_flow_test.py\n"
            "  python fire_flow_test.py --json test_data.json\n"
            "  python fire_flow_test.py --csv tests.csv\n"
            "  python fire_flow_test.py --adjust\n"
            "  python fire_flow_test.py --json test.json --site-json site.json\n"
            "  python fire_flow_test.py --export-curve curve.csv --export-json results.json\n"
        ),
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--json", metavar="FILE",
        help="Load test data from a JSON file",
    )
    input_group.add_argument(
        "--csv", metavar="FILE",
        help="Load test data from a CSV file (one row per test)",
    )
    parser.add_argument(
        "--adjust", action="store_true",
        help="Adjust supply curve to building BOR (interactive site input)",
    )
    parser.add_argument(
        "--site-json", metavar="FILE",
        help="Load site conditions from a JSON file (implies --adjust)",
    )
    parser.add_argument(
        "--export-curve", metavar="FILE",
        help="Export the supply curve data points to a CSV file",
    )
    parser.add_argument(
        "--export-json", metavar="FILE",
        help="Export full results to a JSON file",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # --site-json implies --adjust
    do_adjust = args.adjust or args.site_json is not None

    tests: list[FlowTestInput] = []

    if args.json:
        tests.append(load_from_json(Path(args.json)))
    elif args.csv:
        tests.extend(load_from_csv(Path(args.csv)))
    else:
        tests.append(prompt_interactive())

    # Load or prompt for site conditions once (shared across all tests)
    site: Optional[SiteConditions] = None
    if do_adjust:
        if args.site_json:
            site = load_site_from_json(Path(args.site_json))
        else:
            site = prompt_site_conditions()

    for i, test in enumerate(tests):
        if len(tests) > 1:
            print(f"\n{'#' * 68}")
            print(f"  TEST {i + 1} of {len(tests)}")
            print(f"{'#' * 68}")

        try:
            results = analyze_flow_test(test)
        except ValueError as exc:
            print(f"\n  ERROR: {exc}\n", file=sys.stderr)
            continue

        print_results(results, test)

        # Site adjustment
        if site is not None:
            adj = adjust_supply_curve(results, site)
            print_adjusted_results(adj)

        # Optional exports (use test index suffix for multi-test CSV input)
        suffix = f"_{i + 1}" if len(tests) > 1 else ""

        if args.export_curve:
            p = Path(args.export_curve)
            out = p.with_stem(p.stem + suffix) if suffix else p
            export_curve_csv(results, out)

        if args.export_json:
            p = Path(args.export_json)
            out = p.with_stem(p.stem + suffix) if suffix else p
            export_results_json(results, test, out)


if __name__ == "__main__":
    main()
