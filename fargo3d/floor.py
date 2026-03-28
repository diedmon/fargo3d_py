"""
Floor module for FARGO3D Python.

Translated from: floor.c

This module enforces minimum values for density and energy
to prevent numerical instabilities from zero or negative values.
"""

import numpy as np
from typing import TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# Default floor values
DEFAULT_DENSITY_FLOOR = 1.0e-11
DEFAULT_ENERGY_FLOOR = 1.0e-11
DEFAULT_PRESSURE_FLOOR = 1.0e-11


def apply_floor(
    fluid: 'Fluid',
    density_floor: float = DEFAULT_DENSITY_FLOOR,
    energy_floor: float = DEFAULT_ENERGY_FLOOR,
):
    """
    Apply floor values to all fields in a fluid.

    Translated from floor.c.

    This prevents numerical issues from:
    - Zero or negative density
    - Zero or negative energy (for adiabatic simulations)
    - Division by zero in velocity updates

    Args:
        fluid: Fluid object
        density_floor: Minimum density value
        energy_floor: Minimum energy value
    """
    # Apply floor to density
    _apply_floor_to_field(fluid.density.data, density_floor)

    # Apply floor to energy (if present)
    if fluid.energy is not None:
        _apply_floor_to_field(fluid.energy.data, energy_floor)


def apply_floor_all(
    fluids: list,
    density_floor: float = DEFAULT_DENSITY_FLOOR,
    energy_floor: float = DEFAULT_ENERGY_FLOOR,
):
    """
    Apply floor values to all fluids.

    Args:
        fluids: List of Fluid objects
        density_floor: Minimum density value
        energy_floor: Minimum energy value
    """
    for fluid in fluids:
        apply_floor(fluid, density_floor, energy_floor)


def _apply_floor_to_field(field, floor_value: float):
    """
    Apply floor value to a field.

    Args:
        field: Field array (modified in place)
        floor_value: Minimum value
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        field.clamp_(min=floor_value)
    else:
        np.maximum(field, floor_value, out=field)


def enforce_density_floor(
    density,
    floor_value: float = DEFAULT_DENSITY_FLOOR,
):
    """
    Enforce density floor value.

    Args:
        density: Density field (modified in place)
        floor_value: Minimum density
    """
    _apply_floor_to_field(density, floor_value)


def enforce_energy_floor(
    energy,
    floor_value: float = DEFAULT_ENERGY_FLOOR,
):
    """
    Enforce energy floor value.

    Args:
        energy: Energy field (modified in place)
        floor_value: Minimum energy
    """
    _apply_floor_to_field(energy, floor_value)


def enforce_positive_values(
    fluid: 'Fluid',
    min_density: float = DEFAULT_DENSITY_FLOOR,
    min_energy: float = DEFAULT_ENERGY_FLOOR,
):
    """
    Ensure all field values are positive.

    This is a more comprehensive check than just floor values.

    Args:
        fluid: Fluid object
        min_density: Minimum density
        min_energy: Minimum energy
    """
    apply_floor(fluid, min_density, min_energy)

    # Check for NaN values and replace with floor
    if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
        density = fluid.density.data
        density[torch.isnan(density)] = min_density

        if fluid.energy is not None:
            energy = fluid.energy.data
            energy[torch.isnan(energy)] = min_energy
    else:
        density = fluid.density.data
        density[np.isnan(density)] = min_density

        if fluid.energy is not None:
            energy = fluid.energy.data
            energy[np.isnan(energy)] = min_energy


def floor_gpu(
    field: 'torch.Tensor',
    floor_value: float,
):
    """
    PyTorch vectorized floor operation for GPU.

    Args:
        field: 3D field tensor (modified in place)
        floor_value: Minimum value
    """
    field.clamp_(min=floor_value)


def floor_and_nan_gpu(
    field: 'torch.Tensor',
    floor_value: float,
):
    """
    PyTorch vectorized floor + NaN replacement for GPU.

    Args:
        field: 3D field tensor (modified in place)
        floor_value: Minimum value
    """
    # Replace NaN with floor_value
    field.copy_(torch.where(torch.isnan(field), torch.full_like(field, floor_value), field))
    # Apply floor
    field.clamp_(min=floor_value)


@jit(nopython=True, parallel=True)
def floor_kernel(
    field: np.ndarray,
    floor_value: float,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for applying floor value (CPU fallback).

    Args:
        field: 3D field array (modified in place)
        floor_value: Minimum value
        nx, ny, nz: Array dimensions
    """
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if field[i, j, k] < floor_value:
                    field[i, j, k] = floor_value


@jit(nopython=True, parallel=True)
def floor_and_nan_kernel(
    field: np.ndarray,
    floor_value: float,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for applying floor value and replacing NaN (CPU fallback).

    Args:
        field: 3D field array (modified in place)
        floor_value: Minimum value
        nx, ny, nz: Array dimensions
    """
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if field[i, j, k] < floor_value or field[i, j, k] != field[i, j, k]:
                    # NaN check: x != x is True for NaN
                    field[i, j, k] = floor_value


class FloorHandler:
    """
    Class for managing floor values in a simulation.

    This class provides configurable floor values for different
    fields and can be used to apply floors globally or per-fluid.
    """

    def __init__(
        self,
        density_floor: float = DEFAULT_DENSITY_FLOOR,
        energy_floor: float = DEFAULT_ENERGY_FLOOR,
        pressure_floor: float = DEFAULT_PRESSURE_FLOOR,
    ):
        """
        Initialize floor handler.

        Args:
            density_floor: Minimum density
            energy_floor: Minimum energy
            pressure_floor: Minimum pressure
        """
        self.density_floor = density_floor
        self.energy_floor = energy_floor
        self.pressure_floor = pressure_floor

    def apply(self, fluid: 'Fluid'):
        """
        Apply floor values to a fluid.

        Args:
            fluid: Fluid object
        """
        apply_floor(
            fluid,
            self.density_floor,
            self.energy_floor,
        )

    def apply_to_all(self, fluids: list):
        """
        Apply floor values to all fluids.

        Args:
            fluids: List of Fluid objects
        """
        apply_floor_all(
            fluids,
            self.density_floor,
            self.energy_floor,
        )

    def update_from_params(self, params: dict):
        """
        Update floor values from simulation parameters.

        Args:
            params: Dictionary of simulation parameters
        """
        self.density_floor = params.get('DENSITYFLOOR', self.density_floor)
        self.energy_floor = params.get('ENERGYFLOOR', self.energy_floor)
        self.pressure_floor = params.get('PRESSUREFLOOR', self.pressure_floor)