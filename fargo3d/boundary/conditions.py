"""
Boundary conditions implementation for FARGO3D Python.

Translated from: boundary.c, closed_bc.c, ShearingPeriodicBC.c

This module implements various boundary conditions for the simulation.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from enum import Enum
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.field import Field

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BoundaryType(Enum):
    """Types of boundary conditions."""
    PERIODIC = "periodic"
    OPEN = "open"
    REFLECTING = "reflecting"
    SHEARING = "shearing"
    FIXED = "fixed"
    DAMPING = "damping"


class BoundaryConditions:
    """
    Class for managing boundary conditions.
    
    Translated from boundary.c.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize boundary conditions.
        
        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params
        
        # Get boundary types from parameters
        self.inner_boundary = params.get('INNERBOUNDARY', 'open')
        self.outer_boundary = params.get('OUTERBOUNDARY', 'open')
        
        # Boundary indices
        self.bounl = 0  # Left boundary
        self.bounr = grid.ny - 1  # Right boundary
        self.bounu = 0  # Upper boundary
        self.bound = grid.nz - 1  # Lower boundary
    
    def apply(self, field: 'Field', direction: str = 'all'):
        """
        Apply boundary conditions to a field.
        
        Args:
            field: Field object
            direction: Direction to apply ('x', 'y', 'z', 'all')
        """
        if direction in ('x', 'all'):
            self._apply_x_boundary(field)
        
        if direction in ('y', 'all'):
            self._apply_y_boundary(field)
        
        if direction in ('z', 'all'):
            self._apply_z_boundary(field)
    
    def _apply_x_boundary(self, field: 'Field'):
        """Apply X boundary conditions (typically periodic)."""
        apply_periodic_x(field.data, self.grid)
    
    def _apply_y_boundary(self, field: 'Field'):
        """Apply Y boundary conditions."""
        if self.inner_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=True)
        elif self.inner_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=True)
        
        if self.outer_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=False)
        elif self.outer_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=False)
    
    def _apply_z_boundary(self, field: 'Field'):
        """Apply Z boundary conditions."""
        # Typically reflecting or periodic
        pass


def apply_periodic_x(field: np.ndarray, grid: 'Grid'):
    """
    Apply periodic boundary conditions in X direction.
    
    Translated from boundary.c.
    
    Args:
        field: 3D field array
        grid: Grid object
    """
    # Periodic in X is automatic for most operations
    # This function can be used for explicit enforcement
    pass


def apply_open_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply open (outflow) boundary conditions in Y direction.
    
    Translated from boundary.c.
    
    Open boundaries allow material to flow out of the domain.
    
    Args:
        field: 3D field array
        grid: Grid object
        inner: True for inner boundary, False for outer
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape
    
    if inner:
        # Inner boundary (j = 0)
        for j in range(nghost):
            for i in range(nx):
                for k in range(nz):
                    # Copy from first active cell
                    field[i, j, k] = field[i, nghost, k]
    else:
        # Outer boundary (j = ny-1)
        for j in range(ny - nghost, ny):
            for i in range(nx):
                for k in range(nz):
                    # Copy from last active cell
                    field[i, j, k] = field[i, ny - nghost - 1, k]


def apply_reflecting_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply reflecting boundary conditions in Y direction.
    
    Translated from closed_bc.c.
    
    Reflecting boundaries bounce material back into the domain.
    
    Args:
        field: 3D field array
        grid: Grid object
        inner: True for inner boundary, False for outer
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape
    
    if inner:
        # Inner boundary
        for j in range(nghost):
            j_src = 2 * nghost - 1 - j  # Mirror index
            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] = field[i, j_src, k]
    else:
        # Outer boundary
        for j in range(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j  # Mirror index
            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] = field[i, j_src, k]


def apply_shearing_periodic(
    field: np.ndarray,
    grid: 'Grid',
    shear: float,
    time: float,
    y_boundary: bool = False,
):
    """
    Apply shearing periodic boundary conditions.
    
    Translated from ShearingPeriodicBC.c.
    
    Shearing periodic boundaries are used for shearing box simulations.
    The X boundaries are periodic but with a shear offset.
    
    Args:
        field: 3D field array
        grid: Grid object
        shear: Shear rate
        time: Current simulation time
        y_boundary: Also apply Y boundary conditions
    """
    nx, ny, nz = field.shape
    
    # Compute shear offset
    delta_y = shear * time
    
    # Shift in Y index
    dy = grid.dy[0] if hasattr(grid, 'dy') else 1.0
    shift = int(delta_y / dy)
    
    # Apply shearing periodic in X
    # This requires interpolation for non-integer shifts
    # Simplified version: just roll
    if shift != 0:
        for k in range(nz):
            for j in range(ny):
                field[:, j, k] = np.roll(field[:, j, k], shift)


@jit(nopython=True, parallel=True)
def apply_open_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for open boundary conditions.
    """
    if inner:
        for j in prange(nghost):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, nghost, k]
    else:
        for j in prange(ny - nghost, ny):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, ny - nghost - 1, k]


@jit(nopython=True, parallel=True)
def apply_reflecting_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for reflecting boundary conditions.
    """
    if inner:
        for j in prange(nghost):
            j_src = 2 * nghost - 1 - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]
    else:
        for j in prange(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]


def apply_damping_zone(
    field: np.ndarray,
    target: np.ndarray,
    grid: 'Grid',
    damping_rate: float,
    dt: float,
    inner: bool = True,
    width: float = 0.1,
):
    """
    Apply damping zone (Stockholm boundary).
    
    Translated from stockholm.c.
    
    Damping zones gradually drive the solution toward a target state.
    
    Args:
        field: 3D field array to damp
        target: Target field values
        grid: Grid object
        damping_rate: Damping timescale
        dt: Time step
        inner: True for inner boundary, False for outer
        width: Width of damping zone as fraction of domain
    """
    nx, ny, nz = field.shape
    
    # Compute damping zone extent
    if inner:
        y_min = grid.ymin[0]
        y_max = y_min + width * (grid.ymax[-1] - grid.ymin[0])
    else:
        y_max = grid.ymax[-1]
        y_min = y_max - width * (grid.ymax[-1] - grid.ymin[0])
    
    # Apply damping
    for j in range(ny):
        y = grid.ymed[j]
        
        if inner and y < y_max:
            # Compute damping coefficient
            frac = (y_max - y) / (y_max - y_min)
            kappa = damping_rate * frac * frac
            
            # Apply damping
            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] += dt * kappa * (target[i, j, k] - field[i, j, k])
        
        elif not inner and y > y_min:
            frac = (y - y_min) / (y_max - y_min)
            kappa = damping_rate * frac * frac
            
            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] += dt * kappa * (target[i, j, k] - field[i, j, k])