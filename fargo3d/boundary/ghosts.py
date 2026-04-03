"""
Ghost cells handling for FARGO3D Python.

Translated from: fill_ghostsx.c, checkmute_y.c, checkmute_z.c

This module handles the filling of ghost cells at domain boundaries.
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


def fill_ghost_cells(
    fluid: 'Fluid',
    grid: 'Grid',
    variables: str = 'primitive',
):
    """
    Fill ghost cells for all fields in a fluid.
    
    Translated from fill_ghostsx.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        variables: Type of variables ('primitive' or 'conservative')
    """
    # Fill ghost cells for density
    _fill_ghosts_y(fluid.density.data, grid)
    
    # Fill ghost cells for velocities
    _fill_ghosts_y(fluid.vx.data, grid)
    _fill_ghosts_y(fluid.vy.data, grid)
    _fill_ghosts_y(fluid.vz.data, grid)
    
    # Fill ghost cells for energy (if present)
    if fluid.energy is not None:
        _fill_ghosts_y(fluid.energy.data, grid)
    
    # Fill ghost cells in X if using ghost zones
    if grid.nghx > 0:
        _fill_ghosts_x(fluid.density.data, grid)
        _fill_ghosts_x(fluid.vx.data, grid)
        _fill_ghosts_x(fluid.vy.data, grid)
        _fill_ghosts_x(fluid.vz.data, grid)
        if fluid.energy is not None:
            _fill_ghosts_x(fluid.energy.data, grid)


def fill_ghost_cells_x(fluid: 'Fluid', grid: 'Grid'):
    """Fill ghost cells in X direction only."""
    if grid.nghx == 0:
        return
    _fill_ghosts_x(fluid.density.data, grid)
    _fill_ghosts_x(fluid.vx.data, grid)
    _fill_ghosts_x(fluid.vy.data, grid)
    _fill_ghosts_x(fluid.vz.data, grid)
    if fluid.energy is not None:
        _fill_ghosts_x(fluid.energy.data, grid)


def fill_ghost_cells_y(fluid: 'Fluid', grid: 'Grid'):
    """Fill ghost cells in Y direction only."""
    if grid.nghy == 0:
        return
    _fill_ghosts_y(fluid.density.data, grid)
    _fill_ghosts_y(fluid.vx.data, grid)
    _fill_ghosts_y(fluid.vy.data, grid)
    _fill_ghosts_y(fluid.vz.data, grid)
    if fluid.energy is not None:
        _fill_ghosts_y(fluid.energy.data, grid)


def fill_ghost_cells_z(fluid: 'Fluid', grid: 'Grid'):
    """Fill ghost cells in Z direction only."""
    if grid.nghz == 0:
        return
    _fill_ghosts_z(fluid.density.data, grid)
    _fill_ghosts_z(fluid.vx.data, grid)
    _fill_ghosts_z(fluid.vy.data, grid)
    _fill_ghosts_z(fluid.vz.data, grid)
    if fluid.energy is not None:
        _fill_ghosts_z(fluid.energy.data, grid)


def _fill_ghosts_x(field: np.ndarray, grid: 'Grid'):
    """
    Fill ghost cells in X direction.
    
    For periodic boundaries, ghost cells are filled from the opposite side.
    
    Args:
        field: 3D field array
        grid: Grid object
    """
    nx, ny, nz = field.shape
    nghx = grid.nghx
    
    if nghx == 0:
        return
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        _fill_ghosts_x_torch(field, nx, ny, nz, nghx)
    else:
        _fill_ghosts_x_numpy(field, nx, ny, nz, nghx)


def _fill_ghosts_x_numpy(field: np.ndarray, nx: int, ny: int, nz: int, nghx: int):
    """NumPy implementation of X ghost cell filling."""
    # Left ghost cells <- right active cells
    for i in range(nghx):
        i_src = nx - 2 * nghx + i
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field[i_src, j, k]
    
    # Right ghost cells <- left active cells
    for i in range(nx - nghx, nx):
        i_src = i - (nx - 2 * nghx)
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field[i_src, j, k]


def _fill_ghosts_x_torch(field, nx: int, ny: int, nz: int, nghx: int):
    """PyTorch implementation of X ghost cell filling."""
    # Left ghost cells
    for i in range(nghx):
        i_src = nx - 2 * nghx + i
        field[i, :, :] = field[i_src, :, :]
    
    # Right ghost cells
    for i in range(nx - nghx, nx):
        i_src = i - (nx - 2 * nghx)
        field[i, :, :] = field[i_src, :, :]


def _fill_ghosts_y(field: np.ndarray, grid: 'Grid'):
    """
    Fill ghost cells in Y direction.
    
    Uses open (outflow) boundary conditions by default.
    
    Args:
        field: 3D field array
        grid: Grid object
    """
    nx, ny, nz = field.shape
    nghy = grid.nghy
    
    if nghy == 0:
        return
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        _fill_ghosts_y_torch(field, nx, ny, nz, nghy)
    else:
        _fill_ghosts_y_numpy(field, nx, ny, nz, nghy)


def _fill_ghosts_y_numpy(field: np.ndarray, nx: int, ny: int, nz: int, nghy: int):
    """NumPy implementation of Y ghost cell filling."""
    # Inner boundary (j < nghy): copy from first active cell
    for j in range(nghy):
        j_src = nghy
        for i in range(nx):
            for k in range(nz):
                field[i, j, k] = field[i, j_src, k]
    
    # Outer boundary (j >= ny - nghy): copy from last active cell
    for j in range(ny - nghy, ny):
        j_src = ny - nghy - 1
        for i in range(nx):
            for k in range(nz):
                field[i, j, k] = field[i, j_src, k]


def _fill_ghosts_y_torch(field, nx: int, ny: int, nz: int, nghy: int):
    """PyTorch implementation of Y ghost cell filling."""
    # Inner boundary
    for j in range(nghy):
        field[:, j, :] = field[:, nghy, :]
    
    # Outer boundary
    for j in range(ny - nghy, ny):
        field[:, j, :] = field[:, ny - nghy - 1, :]


def _fill_ghosts_z(field: np.ndarray, grid: 'Grid'):
    """
    Fill ghost cells in Z direction.
    
    Args:
        field: 3D field array
        grid: Grid object
    """
    nx, ny, nz = field.shape
    nghz = grid.nghz
    
    if nghz == 0:
        return
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        _fill_ghosts_z_torch(field, nx, ny, nz, nghz)
    else:
        _fill_ghosts_z_numpy(field, nx, ny, nz, nghz)


def _fill_ghosts_z_numpy(field: np.ndarray, nx: int, ny: int, nz: int, nghz: int):
    """NumPy implementation of Z ghost cell filling."""
    # Lower boundary (k < nghz): copy from first active cell
    for k in range(nghz):
        k_src = nghz
        for i in range(nx):
            for j in range(ny):
                field[i, j, k] = field[i, j, k_src]
    
    # Upper boundary (k >= nz - nghz): copy from last active cell
    for k in range(nz - nghz, nz):
        k_src = nz - nghz - 1
        for i in range(nx):
            for j in range(ny):
                field[i, j, k] = field[i, j, k_src]


def _fill_ghosts_z_torch(field, nx: int, ny: int, nz: int, nghz: int):
    """PyTorch implementation of Z ghost cell filling."""
    # Lower boundary
    for k in range(nghz):
        field[:, :, k] = field[:, :, nghz]
    
    # Upper boundary
    for k in range(nz - nghz, nz):
        field[:, :, k] = field[:, :, nz - nghz - 1]


def check_mute_y(fluid: 'Fluid', grid: 'Grid'):
    """
    Check if Y dimension is mute (NY = 1).
    
    Translated from checkmute_y.c.
    
    In 2D simulations with NY = 1, the Y dimension should be treated
    as a single layer with no variation.
    
    Args:
        fluid: Fluid object
        grid: Grid object
    """
    if grid.ny != 1:
        return
    
    # Set Y velocity to zero
    fluid.vy.fill(0.0)
    
    # Ensure no variation in Y
    nx, ny, nz = fluid.density.shape
    for i in range(nx):
        for k in range(nz):
            avg_density = fluid.density.data[i, 0, k]
            fluid.density.data[i, :, k] = avg_density


def check_mute_z(fluid: 'Fluid', grid: 'Grid'):
    """
    Check if Z dimension is mute (NZ = 1).
    
    Translated from checkmute_z.c.
    
    In 2D simulations with NZ = 1, the Z dimension should be treated
    as a single layer with no variation.
    
    Args:
        fluid: Fluid object
        grid: Grid object
    """
    if grid.nz != 1:
        return
    
    # Set Z velocity to zero
    fluid.vz.fill(0.0)
    
    # Ensure no variation in Z
    nx, ny, nz = fluid.density.shape
    for i in range(nx):
        for j in range(ny):
            avg_density = fluid.density.data[i, j, 0]
            fluid.density.data[i, j, :] = avg_density


@jit(nopython=True, parallel=True)
def fill_ghosts_x_kernel(
    field: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    nghx: int,
):
    """
    JIT-compiled kernel for filling X ghost cells.
    """
    # Left ghost cells
    for i in prange(nghx):
        i_src = nx - 2 * nghx + i
        for j in prange(ny):
            for k in prange(nz):
                field[i, j, k] = field[i_src, j, k]
    
    # Right ghost cells
    for i in prange(nx - nghx, nx):
        i_src = i - (nx - 2 * nghx)
        for j in prange(ny):
            for k in prange(nz):
                field[i, j, k] = field[i_src, j, k]


@jit(nopython=True, parallel=True)
def fill_ghosts_y_kernel(
    field: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    nghy: int,
):
    """
    JIT-compiled kernel for filling Y ghost cells.
    """
    # Inner boundary
    for j in prange(nghy):
        j_src = nghy
        for i in prange(nx):
            for k in prange(nz):
                field[i, j, k] = field[i, j_src, k]
    
    # Outer boundary
    for j in prange(ny - nghy, ny):
        j_src = ny - nghy - 1
        for i in prange(nx):
            for k in prange(nz):
                field[i, j, k] = field[i, j_src, k]