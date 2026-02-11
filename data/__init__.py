"""Fire Flow Analyzer Database Package.

Contains reference data for materials, fittings, and hazard classifications.
"""

from .materials import PIPE_MATERIALS, get_c_factor
from .fittings import STANDARD_FITTINGS, FITTING_NAMES, get_equivalent_length
from .hazards import NFPA13_HAZARD_CLASSES, SPRINKLER_K_FACTORS

__all__ = [
    "PIPE_MATERIALS",
    "get_c_factor",
    "STANDARD_FITTINGS",
    "FITTING_NAMES",
    "get_equivalent_length",
    "NFPA13_HAZARD_CLASSES",
    "SPRINKLER_K_FACTORS",
]
