"""
FARGO3D Python - A Python translation of FARGO3D hydrodynamics simulation code.

This package provides a Python implementation of the FARGO3D hydrodynamics
code for astrophysical simulations, particularly protoplanetary disks.

Main modules:
- core: Grid, Field, Fluid, Parameters, Simulation
- hydro: Sources, Transport, CFL, Pressure
- fargo: FARGO algorithm implementation
- advection: Van Leer scheme, Update functions
- boundary: Boundary conditions
- mhd: MHD solver (optional)
- viscosity: Viscosity module
- dust: Dust dynamics (optional)
- planets: Planetary system
- output: Output and monitoring
- gpu_utils: GPU-accelerated operations using PyTorch
"""

__version__ = "0.1.0"
__author__ = "FARGO3D Python Translation Project"

# Import core classes for convenience
from .core.grid import Grid, CoordinateSystem
from .core.field import Field, Field2D
from .core.fluid import Fluid
from .core.parameters import Parameters
from .core.simulation import Simulation

# Import GPU utilities
from .gpu_utils import (
    HAS_TORCH,
    GPU_AVAILABLE,
    DEVICE,
    to_gpu,
    to_cpu,
    ensure_tensor,
    ensure_numpy,
    gpu_sum,
    gpu_max,
    gpu_min,
    gpu_mean,
    gpu_abs,
    gpu_sqrt,
    gpu_pow,
    gpu_roll,
    gpu_zeros_like,
    gpu_ones_like,
    gpu_copy,
    gpu_fill,
)

# Constants (translated from define.h)
CVNR = 1.41  # Courant number for radial direction
CVNL = 0.05  # Courant number for azimuthal direction

# Fluid types
GAS = 1
DUST = 2

# Boolean definitions
TRUE = 1
FALSE = 0

# Variable types for parameters
INT = 0
REAL = 1
STRING = 2
BOOL = 3