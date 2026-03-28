"""
Lorentz force module for FARGO3D Python.

Translated from: lorentz_force.c

This module computes the Lorentz force for MHD simulations.

All operations use PyTorch for GPU acceleration.
"""

import numpy as np
from typing import TYPE_CHECKING

# Import GPU utilities
from ..gpu_utils import (
    HAS_TORCH,
    ensure_tensor,
    ensure_numpy,
    gpu_roll,
)

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid


def compute_lorentz_force(
    jx,
    jy,
    jz,
    bx,
    by,
    bz,
    fx,
    fy,
    fz,
    grid: 'Grid',
):
    """
    Compute Lorentz force F = J x B.
    
    Translated from lorentz_force.c.
    
    Fx = Jy * Bz - Jz * By
    Fy = Jz * Bx - Jx * Bz
    Fz = Jx * By - Jy * Bx
    
    Args:
        jx, jy, jz: Current density components
        bx, by, bz: Magnetic field components
        fx, fy, fz: Force output arrays
        grid: Grid object
    """
    # Convert to tensors
    jx = ensure_tensor(jx)
    jy = ensure_tensor(jy)
    jz = ensure_tensor(jz)
    bx = ensure_tensor(bx)
    by = ensure_tensor(by)
    bz = ensure_tensor(bz)
    fx = ensure_tensor(fx)
    fy = ensure_tensor(fy)
    fz = ensure_tensor(fz)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    if HAS_TORCH and isinstance(bx, torch.Tensor):
        _compute_lorentz_torch(jx, jy, jz, bx, by, bz, fx, fy, fz, nx, ny, nz)
    else:
        _compute_lorentz_numpy(jx, jy, jz, bx, by, bz, fx, fy, fz, nx, ny, nz)


def _compute_lorentz_torch(jx, jy, jz, bx, by, bz, fx, fy, fz, nx, ny, nz):
    """
    PyTorch/GPU implementation of Lorentz force computation.
    
    The Lorentz force is computed at cell centers by averaging
    current density and magnetic field from their respective
    staggered locations.
    """
    # Average J to cell centers
    # jx is at (i, j+0.5, k+0.5)
    # jy is at (i+0.5, j, k+0.5)
    # jz is at (i+0.5, j+0.5, k)
    
    # Roll operations for averaging
    jx_roll_j = torch.roll(jx, -1, dims=1)
    jx_roll_k = torch.roll(jx, -1, dims=2)
    jx_roll_jk = torch.roll(jx, -1, dims=(1, 2))
    
    jy_roll_i = torch.roll(jy, -1, dims=0)
    jy_roll_k = torch.roll(jy, -1, dims=2)
    jy_roll_ik = torch.roll(jy, -1, dims=(0, 2))
    
    jz_roll_i = torch.roll(jz, -1, dims=0)
    jz_roll_j = torch.roll(jz, -1, dims=1)
    jz_roll_ij = torch.roll(jz, -1, dims=(0, 1))
    
    # Average B to cell centers
    # bx is at (i+0.5, j, k)
    # by is at (i, j+0.5, k)
    # bz is at (i, j, k+0.5)
    
    bx_roll_i = torch.roll(bx, -1, dims=0)
    by_roll_j = torch.roll(by, -1, dims=1)
    bz_roll_k = torch.roll(bz, -1, dims=2)
    
    # Compute averages at cell centers
    # jx_c = 0.25 * (jx[i,j,k] + jx[i,j+1,k] + jx[i,j,k+1] + jx[i,j+1,k+1])
    jx_c = 0.25 * (jx[:nx, :ny, :nz] + jx_roll_j[:nx, :ny, :nz] + 
                   jx_roll_k[:nx, :ny, :nz] + jx_roll_jk[:nx, :ny, :nz])
    
    # jy_c = 0.25 * (jy[i,j,k] + jy[i+1,j,k] + jy[i,j,k+1] + jy[i+1,j,k+1])
    jy_c = 0.25 * (jy[:nx, :ny, :nz] + jy_roll_i[:nx, :ny, :nz] + 
                   jy_roll_k[:nx, :ny, :nz] + jy_roll_ik[:nx, :ny, :nz])
    
    # jz_c = 0.25 * (jz[i,j,k] + jz[i+1,j,k] + jz[i,j+1,k] + jz[i+1,j+1,k])
    jz_c = 0.25 * (jz[:nx, :ny, :nz] + jz_roll_i[:nx, :ny, :nz] + 
                   jz_roll_j[:nx, :ny, :nz] + jz_roll_ij[:nx, :ny, :nz])
    
    # bx_c = 0.5 * (bx[i,j,k] + bx[i+1,j,k])
    bx_c = 0.5 * (bx[:nx, :ny, :nz] + bx_roll_i[:nx, :ny, :nz])
    
    # by_c = 0.5 * (by[i,j,k] + by[i,j+1,k])
    by_c = 0.5 * (by[:nx, :ny, :nz] + by_roll_j[:nx, :ny, :nz])
    
    # bz_c = 0.5 * (bz[i,j,k] + bz[i,j,k+1])
    bz_c = 0.5 * (bz[:nx, :ny, :nz] + bz_roll_k[:nx, :ny, :nz])
    
    # Compute Lorentz force at cell centers
    # Fx = Jy * Bz - Jz * By
    fx[:nx, :ny, :nz] = jy_c * bz_c - jz_c * by_c
    
    # Fy = Jz * Bx - Jx * Bz
    fy[:nx, :ny, :nz] = jz_c * bx_c - jx_c * bz_c
    
    # Fz = Jx * By - Jy * Bx
    fz[:nx, :ny, :nz] = jx_c * by_c - jy_c * bx_c


def _compute_lorentz_numpy(jx, jy, jz, bx, by, bz, fx, fy, fz, nx, ny, nz):
    """
    NumPy implementation of Lorentz force computation.
    """
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Average J to cell centers
                jx_c = 0.25 * (jx[i, j, k] + jx[i, min(j+1, ny), k] + 
                              jx[i, j, min(k+1, nz)] + jx[i, min(j+1, ny), min(k+1, nz)])
                jy_c = 0.25 * (jy[i, j, k] + jy[min(i+1, nx), j, k] + 
                              jy[i, j, min(k+1, nz)] + jy[min(i+1, nx), j, min(k+1, nz)])
                jz_c = 0.25 * (jz[i, j, k] + jz[min(i+1, nx), j, k] + 
                              jz[i, min(j+1, ny), k] + jz[min(i+1, nx), min(j+1, ny), k])
                
                # Average B to cell centers
                bx_c = 0.5 * (bx[i, j, k] + bx[min(i+1, nx+1), j, k])
                by_c = 0.5 * (by[i, j, k] + by[i, min(j+1, ny+1), k])
                bz_c = 0.5 * (bz[i, j, k] + bz[i, j, min(k+1, nz+1)])
                
                # Lorentz force
                fx[i, j, k] = jy_c * bz_c - jz_c * by_c
                fy[i, j, k] = jz_c * bx_c - jx_c * bz_c
                fz[i, j, k] = jx_c * by_c - jy_c * bx_c


def apply_lorentz_force(
    density,
    vx,
    vy,
    vz,
    fx,
    fy,
    fz,
    dt: float,
):
    """
    Apply Lorentz force to update velocities.
    
    The momentum equation with Lorentz force:
    d(vx)/dt = Fx / rho
    d(vy)/dt = Fy / rho
    d(vz)/dt = Fz / rho
    
    Args:
        density: Density field
        vx, vy, vz: Velocity fields (modified in place)
        fx, fy, fz: Lorentz force components
        dt: Time step
    """
    # Convert to tensors
    density = ensure_tensor(density)
    vx = ensure_tensor(vx)
    vy = ensure_tensor(vy)
    vz = ensure_tensor(vz)
    fx = ensure_tensor(fx)
    fy = ensure_tensor(fy)
    fz = ensure_tensor(fz)
    
    if HAS_TORCH and isinstance(density, torch.Tensor):
        # GPU implementation
        # Update velocities: v += dt * F / rho
        vx += dt * fx / (density + 1e-30)
        vy += dt * fy / (density + 1e-30)
        vz += dt * fz / (density + 1e-30)
    else:
        # NumPy implementation
        vx += dt * fx / (density + 1e-30)
        vy += dt * fy / (density + 1e-30)
        vz += dt * fz / (density + 1e-30)