"""
FARGO algorithm module for FARGO3D Python.

This module implements the FARGO (Fast Advection in Rotating Gaseous Objects)
algorithm which is the core innovation of FARGO3D.

The FARGO algorithm splits the azimuthal velocity into:
1. Mean azimuthal velocity (uniform shift)
2. Residual velocity (deviation from mean)

This allows efficient advection in rotating frames by treating the
uniform shift separately from the residual advection.
"""

from .algorithm import (
    fargo_step,
    compute_vmed,
    change_frame,
    advect_shift,
    compute_residual_velocity,
)
from .vmed import ComputeVmed
from .shift import AdvectShift

__all__ = [
    "fargo_step",
    "compute_vmed",
    "change_frame",
    "advect_shift",
    "compute_residual_velocity",
    "ComputeVmed",
    "AdvectShift",
]