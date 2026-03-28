"""
FARGO algorithm implementation for FARGO3D Python.

Translated from: advect_shift.c, compute_vmed.c, change_frame.c,
                 compute_residual.c

The FARGO algorithm (Fast Advection in Rotating Gaseous Objects) is the
key innovation that makes FARGO3D efficient for simulating rotating disks.

Key idea:
- In a rotating disk, the azimuthal velocity is dominated by the Keplerian
  rotation, which is nearly uniform at each radius.
- Standard advection schemes require very small time steps due to the
  Courant condition in the azimuthal direction.
- FARGO splits the velocity into a mean (azimuthally averaged) component
  and a residual component.
- The mean component is handled by a simple shift operation.
- The residual component is advected with a standard scheme.
- This allows much larger time steps while maintaining accuracy.
"""

import numpy as np
from typing import Optional, Tuple, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field, Field2D

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def fargo_step(
    fluid: 'Fluid',
    grid: 'Grid',
    dt: float,
    omega_frame: float = 0.0,
):
    """
    Perform one FARGO step.
    
    This is the main entry point for the FARGO algorithm.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate
    """
    # Step 1: Compute azimuthal average of velocity
    vx_med = compute_vmed(fluid.vx.data, grid)
    
    # Store in fluid's 2D field
    if HAS_TORCH and isinstance(vx_med, torch.Tensor):
        fluid.vx_med.data = vx_med
    else:
        np.copyto(fluid.vx_med.data, vx_med)
    
    # Step 2: Compute residual velocity
    vx_residual = compute_residual_velocity(fluid.vx.data, vx_med, grid)
    
    # Step 3: Advect with residual velocity (standard advection)
    # This is handled by the transport module
    
    # Step 4: Shift by mean velocity
    nshift = compute_nshift(vx_med, dt, grid)
    advect_shift(fluid.density.data, nshift, grid)
    advect_shift(fluid.vx.data, nshift, grid)
    advect_shift(fluid.vy.data, nshift, grid)
    advect_shift(fluid.vz.data, nshift, grid)
    
    if fluid.energy is not None:
        advect_shift(fluid.energy.data, nshift, grid)


def compute_vmed(
    vx: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute azimuthal average of X velocity.
    
    Translated from compute_vmed.c.
    
    This computes the mean velocity at each (y, z) location by
    averaging over the X (azimuthal) direction.
    
    Args:
        vx: X velocity field (3D array)
        grid: Grid object
    
    Returns:
        2D array of azimuthally averaged velocity
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        return _compute_vmed_torch(vx, nx, ny, nz)
    else:
        return _compute_vmed_numpy(vx, nx, ny, nz)


def _compute_vmed_numpy(vx: np.ndarray, nx: int, ny: int, nz: int) -> np.ndarray:
    """
    NumPy implementation of azimuthal averaging.
    
    vx_med[j, k] = (1/nx) * sum_i vx[i, j, k]
    """
    # Average over X (axis 0)
    vx_med = np.mean(vx, axis=0)
    return vx_med


def _compute_vmed_torch(vx, nx: int, ny: int, nz: int):
    """
    PyTorch implementation of azimuthal averaging.
    """
    # Average over X (dim 0)
    vx_med = torch.mean(vx, dim=0)
    return vx_med


@jit(nopython=True, parallel=True)
def compute_vmed_kernel(
    vx: np.ndarray,
    vx_med: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for azimuthal averaging.
    """
    for j in prange(ny):
        for k in range(nz):
            total = 0.0
            for i in range(nx):
                total += vx[i, j, k]
            vx_med[j, k] = total / nx


def change_frame(
    vx: np.ndarray,
    vx_med: np.ndarray,
    direction: int,
    grid: 'Grid',
) -> np.ndarray:
    """
    Change between total and residual velocity frames.
    
    Translated from change_frame.c.
    
    direction = +1: residual -> total (add mean)
    direction = -1: total -> residual (subtract mean)
    
    Args:
        vx: X velocity field
        vx_med: Azimuthal average of velocity (2D)
        direction: +1 or -1
        grid: Grid object
    
    Returns:
        Velocity in new frame
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        return _change_frame_torch(vx, vx_med, direction, nx, ny, nz)
    else:
        return _change_frame_numpy(vx, vx_med, direction, nx, ny, nz)


def _change_frame_numpy(
    vx: np.ndarray,
    vx_med: np.ndarray,
    direction: int,
    nx: int,
    ny: int,
    nz: int,
) -> np.ndarray:
    """NumPy implementation of frame change."""
    vx_new = vx.copy()
    
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                vx_new[i, j, k] = vx[i, j, k] + direction * vx_med[j, k]
    
    return vx_new


def _change_frame_torch(
    vx,
    vx_med,
    direction: int,
    nx: int,
    ny: int,
    nz: int,
):
    """PyTorch implementation of frame change."""
    vx_new = vx.clone()
    
    for j in range(ny):
        for k in range(nz):
            vx_new[:, j, k] = vx[:, j, k] + direction * vx_med[j, k]
    
    return vx_new


def compute_residual_velocity(
    vx: np.ndarray,
    vx_med: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute residual velocity (deviation from mean).
    
    Args:
        vx: Total X velocity
        vx_med: Azimuthal average
        grid: Grid object
    
    Returns:
        Residual velocity
    """
    return change_frame(vx, vx_med, -1, grid)


def compute_nshift(
    vx_med: np.ndarray,
    dt: float,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute number of cells to shift.
    
    The shift amount is determined by the mean velocity and time step:
    nshift = vx_med * dt / dx
    
    Args:
        vx_med: Azimuthal average of velocity (2D)
        dt: Time step
        grid: Grid object
    
    Returns:
        Integer array of shift amounts
    """
    ny, nz = vx_med.shape
    
    if HAS_TORCH and isinstance(vx_med, torch.Tensor):
        nshift = torch.zeros((ny, nz), dtype=torch.int32, device=vx_med.device)
    else:
        nshift = np.zeros((ny, nz), dtype=np.int32)
    
    # Compute shift for each (j, k)
    dx = grid.dx[0]  # Assuming uniform spacing in X
    
    for j in range(ny):
        # Account for radial dependence in cylindrical/spherical
        if hasattr(grid, 'ymed'):
            r = grid.ymed[j]
            dx_physical = dx * r
        else:
            dx_physical = dx
        
        for k in range(nz):
            # Number of cells to shift
            shift = int(vx_med[j, k] * dt / dx_physical)
            nshift[j, k] = shift
    
    return nshift


def advect_shift(
    field: np.ndarray,
    nshift: np.ndarray,
    grid: 'Grid',
):
    """
    Advect field by shifting in X direction.
    
    Translated from advect_shift.c.
    
    This is the key FARGO operation: instead of advecting with the
    mean velocity using a standard scheme, we simply shift the array
    by an integer number of cells.
    
    Args:
        field: 3D field to shift
        nshift: Integer shift amounts (2D array)
        grid: Grid object
    """
    nx, ny, nz = field.shape
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        _advect_shift_torch(field, nshift, nx, ny, nz)
    else:
        _advect_shift_numpy(field, nshift, nx, ny, nz)


def _advect_shift_numpy(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """NumPy implementation of shift advection."""
    # Create a copy for the shifted field
    field_new = field.copy()
    
    for j in range(ny):
        for k in range(nz):
            shift = nshift[j, k]
            
            # Shift by rolling (periodic in X)
            if shift != 0:
                # Python roll: positive shift moves elements to the right
                # We want: if vx_med > 0, material moves in +X direction
                # So we roll by -shift
                field_new[:, j, k] = np.roll(field[:, j, k], -shift)
    
    # Copy back
    np.copyto(field, field_new)


def _advect_shift_torch(
    field,
    nshift,
    nx: int,
    ny: int,
    nz: int,
):
    """PyTorch implementation of shift advection."""
    field_new = field.clone()
    
    for j in range(ny):
        for k in range(nz):
            shift = nshift[j, k].item()
            
            if shift != 0:
                field_new[:, j, k] = torch.roll(field[:, j, k], -shift)
    
    field.copy_(field_new)


@jit(nopython=True, parallel=True)
def advect_shift_kernel(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for shift advection.
    """
    field_new = field.copy()
    
    for j in prange(ny):
        for k in range(nz):
            shift = nshift[j, k]
            
            if shift > 0:
                # Shift right (positive velocity)
                for i in range(nx):
                    i_src = (i + shift) % nx
                    field_new[i, j, k] = field[i_src, j, k]
            elif shift < 0:
                # Shift left (negative velocity)
                for i in range(nx):
                    i_src = (i + shift + nx) % nx
                    field_new[i, j, k] = field[i_src, j, k]
    
    # Copy back
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field_new[i, j, k]


def compute_vmed_weighted(
    vx: np.ndarray,
    density: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute density-weighted azimuthal average of velocity.
    
    vx_med = sum_i(rho * vx) / sum_i(rho)
    
    Args:
        vx: X velocity field
        density: Density field
        grid: Grid object
    
    Returns:
        Density-weighted azimuthal average
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # Weighted sum
        numerator = torch.sum(density * vx, dim=0)
        denominator = torch.sum(density, dim=0) + 1e-30
        vx_med = numerator / denominator
    else:
        numerator = np.sum(density * vx, axis=0)
        denominator = np.sum(density, axis=0) + 1e-30
        vx_med = numerator / denominator
    
    return vx_med