"""
Core module for FARGO3D Python.

This module contains the fundamental data structures and classes:
- Grid: Mesh and coordinate system
- Field: 3D and 2D field arrays
- Fluid: Multi-fluid properties
- Parameters: Configuration handling
- Simulation: Main simulation class
"""

from .grid import Grid, CoordinateSystem
from .field import Field, Field2D, FieldInt2D
from .fluid import Fluid
from .parameters import Parameters
from .simulation import Simulation

__all__ = [
    "Grid",
    "CoordinateSystem",
    "Field",
    "Field2D",
    "FieldInt2D",
    "Fluid",
    "Parameters",
    "Simulation",
]