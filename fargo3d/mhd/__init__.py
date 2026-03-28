"""
MHD module for FARGO3D Python.

This module handles magnetohydrodynamics:
- Magnetic field evolution
- EMF computation
- Lorentz force
- Non-ideal MHD effects
"""

from .solver import MHDSolver, compute_mhd_step
from .emf import compute_emf, integrate_emf
from .lorentz import compute_lorentz_force
from .current import compute_current_density

__all__ = [
    "MHDSolver",
    "compute_mhd_step",
    "compute_emf",
    "integrate_emf",
    "compute_lorentz_force",
    "compute_current_density",
]