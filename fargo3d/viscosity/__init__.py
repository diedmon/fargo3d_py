"""
Viscosity module for FARGO3D Python.

Translated from: viscosity.c, visctensor_*.c, addviscosity_*.c

This module handles viscous stress tensors and their application
to the momentum equations for all coordinate systems.
"""

from .tensor import ViscosityTensor, compute_viscosity_tensor
from .apply import apply_viscosity

__all__ = ['ViscosityTensor', 'compute_viscosity_tensor', 'apply_viscosity']