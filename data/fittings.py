"""Standard Fittings Database.

Equivalent length values for common pipe fittings used in fire protection systems.
Reference: NFPA 13 Table 27.2.3.2.1, hydraulic handbooks

Equivalent lengths are expressed in feet of straight pipe and depend on:
- Fitting type and geometry
- Pipe diameter
- Pipe material C-factor (equivalent length scales with C-factor)

The base equivalent lengths in this database are for Schedule 40 steel pipe
at C=120. For other materials, use the scaling formula:
    L_eq_adjusted = L_eq_base * (120 / C)^1.85
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class FittingType:
    """Standard fitting type with equivalent lengths by pipe size."""
    name: str                           # Human-readable name
    description: str                    # Usage notes
    equivalent_lengths: dict[float, float]  # {pipe_diameter_in: equiv_length_ft}
    base_c_factor: float = 120.0        # C-factor the base values are derived for


# Standard fittings database
# Equivalent lengths in feet by pipe diameter (inches)
# Base values are for Schedule 40 steel at C=120
STANDARD_FITTINGS: dict[str, FittingType] = {
    "90_elbow": FittingType(
        name="90° Elbow (standard)",
        description="Standard radius 90-degree elbow",
        equivalent_lengths={
            1.0: 2.5, 1.25: 3.0, 1.5: 4.0, 2.0: 5.0, 2.5: 6.0,
            3.0: 7.0, 4.0: 10.0, 5.0: 12.0, 6.0: 14.0, 8.0: 18.0,
        },
    ),
    "45_elbow": FittingType(
        name="45° Elbow",
        description="45-degree change of direction",
        equivalent_lengths={
            1.0: 1.0, 1.25: 1.5, 1.5: 2.0, 2.0: 2.5, 2.5: 3.0,
            3.0: 4.0, 4.0: 5.0, 5.0: 6.0, 6.0: 7.0, 8.0: 9.0,
        },
    ),
    "long_radius_90": FittingType(
        name="90° Long Radius Elbow",
        description="Long radius (1.5D) 90-degree elbow - lower friction",
        equivalent_lengths={
            1.0: 1.5, 1.25: 2.0, 1.5: 2.5, 2.0: 3.0, 2.5: 4.0,
            3.0: 5.0, 4.0: 6.0, 5.0: 8.0, 6.0: 9.0, 8.0: 12.0,
        },
    ),
    "tee_flow_through": FittingType(
        name="Tee (flow through run)",
        description="Tee fitting with flow continuing straight through",
        equivalent_lengths={
            1.0: 1.5, 1.25: 2.0, 1.5: 2.5, 2.0: 3.0, 2.5: 4.0,
            3.0: 5.0, 4.0: 6.0, 5.0: 8.0, 6.0: 9.0, 8.0: 12.0,
        },
    ),
    "tee_flow_branch": FittingType(
        name="Tee (flow into branch)",
        description="Tee fitting with flow turning 90° into branch",
        equivalent_lengths={
            1.0: 5.0, 1.25: 6.0, 1.5: 8.0, 2.0: 10.0, 2.5: 12.0,
            3.0: 15.0, 4.0: 20.0, 5.0: 25.0, 6.0: 30.0, 8.0: 40.0,
        },
    ),
    "gate_valve": FittingType(
        name="Gate Valve (fully open)",
        description="Gate valve, full bore when open - lowest friction valve",
        equivalent_lengths={
            1.0: 0.5, 1.25: 0.5, 1.5: 1.0, 2.0: 1.0, 2.5: 1.5,
            3.0: 2.0, 4.0: 2.5, 5.0: 3.0, 6.0: 4.0, 8.0: 5.0,
        },
    ),
    "butterfly_valve": FittingType(
        name="Butterfly Valve",
        description="Butterfly valve - common for larger pipes (4\"+)",
        equivalent_lengths={
            2.0: 6.0, 2.5: 7.0, 3.0: 10.0, 4.0: 12.0,
            5.0: 18.0, 6.0: 21.0, 8.0: 30.0, 10.0: 40.0, 12.0: 50.0,
        },
    ),
    "check_valve_swing": FittingType(
        name="Swing Check Valve",
        description="Swing-type check valve - prevents reverse flow",
        equivalent_lengths={
            1.0: 5.0, 1.25: 7.0, 1.5: 9.0, 2.0: 11.0, 2.5: 14.0,
            3.0: 16.0, 4.0: 22.0, 5.0: 27.0, 6.0: 32.0, 8.0: 45.0,
        },
    ),
    "alarm_check_valve": FittingType(
        name="Alarm Check Valve",
        description="Alarm check valve - wet sprinkler system riser",
        equivalent_lengths={
            2.0: 15.0, 2.5: 18.0, 3.0: 20.0, 4.0: 25.0,
            5.0: 30.0, 6.0: 35.0, 8.0: 50.0,
        },
    ),
    "dry_pipe_valve": FittingType(
        name="Dry Pipe Valve",
        description="Dry pipe valve - dry/preaction system riser",
        equivalent_lengths={
            2.0: 25.0, 2.5: 30.0, 3.0: 35.0, 4.0: 40.0,
            5.0: 50.0, 6.0: 60.0, 8.0: 80.0,
        },
    ),
    "reducer": FittingType(
        name="Reducer/Increaser",
        description="Concentric or eccentric reducer/increaser",
        equivalent_lengths={
            1.0: 0.5, 1.25: 0.5, 1.5: 1.0, 2.0: 1.0, 2.5: 1.5,
            3.0: 2.0, 4.0: 2.5, 5.0: 3.0, 6.0: 3.5, 8.0: 4.0,
        },
    ),
    "coupling": FittingType(
        name="Coupling/Union",
        description="Mechanical coupling or union - pipe joint",
        equivalent_lengths={
            1.0: 0.25, 1.25: 0.25, 1.5: 0.5, 2.0: 0.5, 2.5: 0.5,
            3.0: 1.0, 4.0: 1.0, 5.0: 1.5, 6.0: 1.5, 8.0: 2.0,
        },
    ),
    "cross_flow_through": FittingType(
        name="Cross (flow through)",
        description="4-way cross with flow continuing straight through",
        equivalent_lengths={
            1.0: 2.0, 1.25: 2.5, 1.5: 3.0, 2.0: 4.0, 2.5: 5.0,
            3.0: 6.0, 4.0: 8.0, 5.0: 10.0, 6.0: 12.0, 8.0: 16.0,
        },
    ),
    "cross_flow_branch": FittingType(
        name="Cross (flow to branch)",
        description="4-way cross with flow turning 90° to branch",
        equivalent_lengths={
            1.0: 6.0, 1.25: 7.0, 1.5: 9.0, 2.0: 12.0, 2.5: 14.0,
            3.0: 17.0, 4.0: 24.0, 5.0: 30.0, 6.0: 36.0, 8.0: 48.0,
        },
    ),
    "strainer": FittingType(
        name="Strainer (Y-type)",
        description="Y-type strainer for debris filtration",
        equivalent_lengths={
            2.0: 8.0, 2.5: 10.0, 3.0: 12.0, 4.0: 15.0,
            5.0: 20.0, 6.0: 25.0, 8.0: 35.0,
        },
    ),
}

# Human-readable names for backward compatibility
FITTING_NAMES: dict[str, str] = {key: ft.name for key, ft in STANDARD_FITTINGS.items()}

# Standard pipe sizes commonly available
STANDARD_PIPE_SIZES: list[float] = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]


def get_equivalent_length(
    fitting_type: str,
    pipe_diameter_in: float,
    material_c_factor: float = 120.0,
    quantity: int = 1,
) -> float:
    """Calculate equivalent length for a fitting, adjusted for material C-factor.

    Args:
        fitting_type: Key from STANDARD_FITTINGS (e.g., "90_elbow")
        pipe_diameter_in: Pipe inside diameter in inches
        material_c_factor: C-factor of the pipe material (adjusts equiv length)
        quantity: Number of this fitting type

    Returns:
        Total equivalent length in feet, or 0.0 if fitting not found

    The base equivalent lengths are for C=120. For other materials:
        L_eq_adjusted = L_eq_base * (120 / C)^1.85

    This accounts for the fact that smoother pipes (higher C) have proportionally
    less fitting loss, and rougher pipes have more.
    """
    fitting = STANDARD_FITTINGS.get(fitting_type)
    if fitting is None:
        return 0.0

    equiv_lengths = fitting.equivalent_lengths
    base_c = fitting.base_c_factor

    # Look up base equivalent length for the pipe diameter
    if pipe_diameter_in in equiv_lengths:
        base_length = equiv_lengths[pipe_diameter_in]
    else:
        # Interpolate between available sizes
        sizes = sorted(equiv_lengths.keys())
        if pipe_diameter_in < sizes[0]:
            base_length = equiv_lengths[sizes[0]]
        elif pipe_diameter_in > sizes[-1]:
            base_length = equiv_lengths[sizes[-1]]
        else:
            # Linear interpolation
            for i in range(len(sizes) - 1):
                if sizes[i] <= pipe_diameter_in <= sizes[i + 1]:
                    frac = (pipe_diameter_in - sizes[i]) / (sizes[i + 1] - sizes[i])
                    base_length = equiv_lengths[sizes[i]] + frac * (
                        equiv_lengths[sizes[i + 1]] - equiv_lengths[sizes[i]]
                    )
                    break
            else:
                base_length = 0.0

    # Adjust for material C-factor
    # L_eq_adjusted = L_eq_base * (C_base / C_material)^1.85
    if material_c_factor > 0 and material_c_factor != base_c:
        adjustment = (base_c / material_c_factor) ** 1.85
        adjusted_length = base_length * adjustment
    else:
        adjusted_length = base_length

    return adjusted_length * quantity
