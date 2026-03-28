"""
Boundary conditions module for FARGO3D Python.

This module handles boundary conditions for the simulation:
- Periodic boundaries
- Open/outflow boundaries
- Reflecting boundaries
- Shearing periodic boundaries
- Damping zones (Stockholm)
"""

from .conditions import (
    BoundaryConditions,
    apply_periodic_x,
    apply_open_y,
    apply_reflecting_y,
    apply_shearing_periodic,
)
from .ghosts import fill_ghost_cells

__all__ = [
    "BoundaryConditions",
    "apply_periodic_x",
    "apply_open_y",
    "apply_reflecting_y",
    "apply_shearing_periodic",
    "fill_ghost_cells",
]