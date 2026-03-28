"""
Hydro module for FARGO3D Python.

This module contains the core hydrodynamics functions:
- Sources: Source terms for momentum and energy
- Transport: Advection schemes
- CFL: Time step calculation
- Pressure: Equation of state
"""

from .sources import Sources, substep1_x, substep1_y, substep1_z
from .transport import Transport, transport_x, transport_y, transport_z
from .cfl import compute_cfl, cfl_condition
from .pressure import compute_pressure_iso, compute_pressure_adi, compute_pressure_poly

__all__ = [
    "Sources",
    "substep1_x",
    "substep1_y",
    "substep1_z",
    "Transport",
    "transport_x",
    "transport_y",
    "transport_z",
    "compute_cfl",
    "cfl_condition",
    "compute_pressure_iso",
    "compute_pressure_adi",
    "compute_pressure_poly",
]