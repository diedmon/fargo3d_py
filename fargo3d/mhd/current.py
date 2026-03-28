"""
Current density and Lorentz force modules for FARGO3D Python.

Translated from: compute_jx.c, compute_jy.c, compute_jz.c, lorentz_force.c

This module handles current density computation and Lorentz force.

All operations use PyTorch for GPU acceleration.
"""

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.grid import Grid


def compute_current_density(
    bx,
    by,
    bz,
    jx,
    jy,
    jz,
    grid: 'Grid',
):
    """
    Compute current density J = curl(B).
    
    Translated from compute_jx.c, compute_jy.c, compute_jz.c.
    
    Jx = dBz/dy - dBy/dz
    Jy = dBx/dz - dBz/dx
    Jz = dBy/dx - dBx/dy
    
    Args:
        bx, by, bz: Magnetic field components
        jx, jy, jz: Current density output arrays
        grid: Grid object
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(bx):
        bx = torch.tensor(bx, dtype=torch.float32)
    if not torch.is_tensor(by):
        by = torch.tensor(by, dtype=torch.float32)
    if not torch.is_tensor(bz):
        bz = torch.tensor(bz, dtype=torch.float32)
    if not torch.is_tensor(jx):
        jx = torch.tensor(jx, dtype=torch.float32)
    if not torch.is_tensor(jy):
        jy = torch.tensor(jy, dtype=torch.float32)
    if not torch.is_tensor(jz):
        jz = torch.tensor(jz, dtype=torch.float32)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Get cell sizes
    dy = grid.dy
    dz = grid.dz
    dx = grid.dx
    
    device = bx.device
    dtype = bx.dtype
    
    # Create dx, dy, dz as tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
    
    # Jx = dBz/dy - dBy/dz at (i, j+0.5, k+0.5)
    # dBz/dy = (bz[i, j+1, k] - bz[i, j, k]) / dy[j]
    bz_roll_j = torch.roll(bz, -1, dims=1)
    by_roll_k = torch.roll(by, -1, dims=2)
    
    dbz_dy = (bz_roll_j[:nx, :ny+1, :nz+1] - bz[:nx, :ny+1, :nz+1]) / dy_t[:, :ny+1, :]
    dby_dz = (by_roll_k[:nx, :ny+1, :nz+1] - by[:nx, :ny+1, :nz+1]) / dz_t[:, :, :nz+1]
    
    jx[:nx, :ny+1, :nz+1] = dbz_dy - dby_dz
    
    # Jy = dBx/dz - dBz/dx at (i+0.5, j, k+0.5)
    bx_roll_k = torch.roll(bx, -1, dims=2)
    bz_roll_i = torch.roll(bz, -1, dims=0)
    
    dbx_dz = (bx_roll_k[:nx+1, :ny, :nz+1] - bx[:nx+1, :ny, :nz+1]) / dz_t[:, :, :nz+1]
    dbz_dx = (bz_roll_i[:nx+1, :ny, :nz+1] - bz[:nx+1, :ny, :nz+1]) / dx_t[:nx+1, :, :]
    
    jy[:nx+1, :ny, :nz+1] = dbx_dz - dbz_dx
    
    # Jz = dBy/dx - dBx/dy at (i+0.5, j+0.5, k)
    by_roll_i = torch.roll(by, -1, dims=0)
    bx_roll_j = torch.roll(bx, -1, dims=1)
    
    dby_dx = (by_roll_i[:nx+1, :ny+1, :nz] - by[:nx+1, :ny+1, :nz]) / dx_t[:nx+1, :, :]
    dbx_dy = (bx_roll_j[:nx+1, :ny+1, :nz] - bx[:nx+1, :ny+1, :nz]) / dy_t[:, :ny+1, :]
    
    jz[:nx+1, :ny+1, :nz] = dby_dx - dbx_dy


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
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(jx):
        jx = torch.tensor(jx, dtype=torch.float32)
    if not torch.is_tensor(jy):
        jy = torch.tensor(jy, dtype=torch.float32)
    if not torch.is_tensor(jz):
        jz = torch.tensor(jz, dtype=torch.float32)
    if not torch.is_tensor(bx):
        bx = torch.tensor(bx, dtype=torch.float32)
    if not torch.is_tensor(by):
        by = torch.tensor(by, dtype=torch.float32)
    if not torch.is_tensor(bz):
        bz = torch.tensor(bz, dtype=torch.float32)
    if not torch.is_tensor(fx):
        fx = torch.tensor(fx, dtype=torch.float32)
    if not torch.is_tensor(fy):
        fy = torch.tensor(fy, dtype=torch.float32)
    if not torch.is_tensor(fz):
        fz = torch.tensor(fz, dtype=torch.float32)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Average J to cell centers
    # jx is at (i, j+0.5, k+0.5)
    # jy is at (i+0.5, j, k+0.5)
    # jz is at (i+0.5, j+0.5, k)
    
    # Roll operations
    jx_roll_j = torch.roll(jx, -1, dims=1)
    jx_roll_k = torch.roll(jx, -1, dims=2)
    jx_roll_jk = torch.roll(jx, -1, dims=(1, 2))
    
    jy_roll_i = torch.roll(jy, -1, dims=0)
    jy_roll_k = torch.roll(jy, -1, dims=2)
    jy_roll_ik = torch.roll(jy, -1, dims=(0, 2))
    
    jz_roll_i = torch.roll(jz, -1, dims=0)
    jz_roll_j = torch.roll(jz, -1, dims=1)
    jz_roll_ij = torch.roll(jz, -1, dims=(0, 1))
    
    bx_roll_i = torch.roll(bx, -1, dims=0)
    by_roll_j = torch.roll(by, -1, dims=1)
    bz_roll_k = torch.roll(bz, -1, dims=2)
    
    # Average J to cell centers
    # jx_c = 0.25 * (jx[i,j,k] + jx[i,j+1,k] + jx[i,j,k+1] + jx[i,j+1,k+1])
    jx_c = 0.25 * (jx[:nx, :ny, :nz] + jx_roll_j[:nx, :ny, :nz] + 
                   jx_roll_k[:nx, :ny, :nz] + jx_roll_jk[:nx, :ny, :nz])
    
    # jy_c = 0.25 * (jy[i,j,k] + jy[i+1,j,k] + jy[i,j,k+1] + jy[i+1,j,k+1])
    jy_c = 0.25 * (jy[:nx, :ny, :nz] + jy_roll_i[:nx, :ny, :nz] + 
                   jy_roll_k[:nx, :ny, :nz] + jy_roll_ik[:nx, :ny, :nz])
    
    # jz_c = 0.25 * (jz[i,j,k] + jz[i+1,j,k] + jz[i,j+1,k] + jz[i+1,j+1,k])
    jz_c = 0.25 * (jz[:nx, :ny, :nz] + jz_roll_i[:nx, :ny, :nz] + 
                   jz_roll_j[:nx, :ny, :nz] + jz_roll_ij[:nx, :ny, :nz])
    
    # Average B to cell centers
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