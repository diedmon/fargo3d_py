"""
EMF computation module for FARGO3D Python.

Translated from: compute_emf.c, integrate_emf.c

This module handles the computation and integration of electromotive force
in MHD simulations.

All operations use PyTorch for GPU acceleration.
"""

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.grid import Grid


def compute_emf(
    vx,
    vy,
    vz,
    bx,
    by,
    bz,
    emfx,
    emfy,
    emfz,
    grid: 'Grid',
):
    """
    Compute electromotive force.
    
    Translated from compute_emf.c.
    
    EMF = v x B (cross product)
    
    EMFx = vy * Bz - vz * By
    EMFy = vz * Bx - vx * Bz
    EMFz = vx * By - vy * Bx
    
    Args:
        vx, vy, vz: Velocity components
        bx, by, bz: Magnetic field components
        emfx, emfy, emfz: EMF output arrays
        grid: Grid object
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(bx):
        bx = torch.tensor(bx, dtype=torch.float64)
    if not torch.is_tensor(by):
        by = torch.tensor(by, dtype=torch.float64)
    if not torch.is_tensor(bz):
        bz = torch.tensor(bz, dtype=torch.float64)
    if not torch.is_tensor(emfx):
        emfx = torch.tensor(emfx, dtype=torch.float64)
    if not torch.is_tensor(emfy):
        emfy = torch.tensor(emfy, dtype=torch.float64)
    if not torch.is_tensor(emfz):
        emfz = torch.tensor(emfz, dtype=torch.float64)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # EMFx at (i, j+0.5, k+0.5)
    # vy_edge = 0.5 * (vy[i, j, k] + vy[(i+1) % nx, j, k])
    # vz_edge = 0.5 * (vz[i, j, k] + vz[i, j, (k+1) % nz])
    # by_edge = 0.5 * (by[i, j, k] + by[i, j, (k+1) % nz])
    # bz_edge = 0.5 * (bz[i, j, k] + bz[i, (j+1) % (ny+1), k])
    # emfx[i, j, k] = vy_edge * bz_edge - vz_edge * by_edge
    
    # Roll operations for periodic boundaries
    vx_roll = torch.roll(vx, -1, dims=0)  # (i+1, j, k)
    vy_roll = torch.roll(vy, -1, dims=0)  # (i+1, j, k)
    vz_roll = torch.roll(vz, -1, dims=2)  # (i, j, k+1)
    by_roll = torch.roll(by, -1, dims=2)  # (i, j, k+1)
    bz_roll = torch.roll(bz, -1, dims=1)  # (i, j+1, k)
    
    # EMFx: shape (nx, ny+1, nz+1)
    # Average vy to edge (i+0.5, j, k)
    vy_edge = 0.5 * (vy[:, :ny, :nz] + vy_roll[:, :ny, :nz])
    # Average vz to edge (i, j, k+0.5)
    vz_edge = 0.5 * (vz[:, :ny, :nz] + vz_roll[:, :ny, :nz])
    # Average by to edge (i, j, k+0.5)
    by_edge = 0.5 * (by[:, :ny, :nz] + by_roll[:, :ny, :nz])
    # Average bz to edge (i, j+0.5, k)
    bz_edge = 0.5 * (bz[:, :ny, :nz] + bz_roll[:, :ny, :nz])
    
    emfx[:, :ny, :nz] = vy_edge * bz_edge - vz_edge * by_edge
    
    # EMFy at (i+0.5, j, k+0.5)
    # vx_edge = 0.5 * (vx[i, j, k] + vx[i, (j+1) % ny, k])
    # vz_edge = 0.5 * (vz[i, j, k] + vz[i, j, (k+1) % nz])
    # bx_edge = 0.5 * (bx[i, j, k] + bx[i, j, (k+1) % nz])
    # bz_edge = 0.5 * (bz[i, j, k] + bz[(i+1) % (nx+1), j, k])
    
    vx_roll_j = torch.roll(vx, -1, dims=1)  # (i, j+1, k)
    vz_roll = torch.roll(vz, -1, dims=2)  # (i, j, k+1)
    bx_roll = torch.roll(bx, -1, dims=2)  # (i, j, k+1)
    bz_roll_i = torch.roll(bz, -1, dims=0)  # (i+1, j, k)
    
    vx_edge = 0.5 * (vx[:nx, :, :nz] + vx_roll_j[:nx, :, :nz])
    vz_edge = 0.5 * (vz[:nx, :, :nz] + vz_roll[:nx, :, :nz])
    bx_edge = 0.5 * (bx[:nx, :, :nz] + bx_roll[:nx, :, :nz])
    bz_edge = 0.5 * (bz[:nx, :, :nz] + bz_roll_i[:nx, :, :nz])
    
    emfy[:nx, :, :nz] = vz_edge * bx_edge - vx_edge * bz_edge
    
    # EMFz at (i+0.5, j+0.5, k)
    # vx_edge = 0.5 * (vx[i, j, k] + vx[i, (j+1) % ny, k])
    # vy_edge = 0.5 * (vy[i, j, k] + vy[(i+1) % nx, j, k])
    # bx_edge = 0.5 * (bx[i, j, k] + bx[i, (j+1) % (ny+1), k])
    # by_edge = 0.5 * (by[i, j, k] + by[(i+1) % (nx+1), j, k])
    
    vx_roll_j = torch.roll(vx, -1, dims=1)  # (i, j+1, k)
    vy_roll_i = torch.roll(vy, -1, dims=0)  # (i+1, j, k)
    bx_roll_j = torch.roll(bx, -1, dims=1)  # (i, j+1, k)
    by_roll_i = torch.roll(by, -1, dims=0)  # (i+1, j, k)
    
    vx_edge = 0.5 * (vx[:nx, :ny, :] + vx_roll_j[:nx, :ny, :])
    vy_edge = 0.5 * (vy[:nx, :ny, :] + vy_roll_i[:nx, :ny, :])
    bx_edge = 0.5 * (bx[:nx, :ny, :] + bx_roll_j[:nx, :ny, :])
    by_edge = 0.5 * (by[:nx, :ny, :] + by_roll_i[:nx, :ny, :])
    
    emfz[:nx, :ny, :] = vx_edge * by_edge - vy_edge * bx_edge


def integrate_emf(
    bx,
    by,
    bz,
    emfx,
    emfy,
    emfz,
    grid: 'Grid',
    dt: float,
):
    """
    Integrate EMF to update magnetic field.
    
    Translated from integrate_emf.c.
    
    Uses Faraday's law: dB/dt = -curl(EMF)
    
    dBx/dt = -(dEMFz/dy - dEMFy/dz)
    dBy/dt = -(dEMFx/dz - dEMFz/dx)
    dBz/dt = -(dEMFy/dx - dEMFx/dy)
    
    Args:
        bx, by, bz: Magnetic field components (modified in place)
        emfx, emfy, emfz: EMF components
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(bx):
        bx = torch.tensor(bx, dtype=torch.float64)
    if not torch.is_tensor(by):
        by = torch.tensor(by, dtype=torch.float64)
    if not torch.is_tensor(bz):
        bz = torch.tensor(bz, dtype=torch.float64)
    if not torch.is_tensor(emfx):
        emfx = torch.tensor(emfx, dtype=torch.float64)
    if not torch.is_tensor(emfy):
        emfy = torch.tensor(emfy, dtype=torch.float64)
    if not torch.is_tensor(emfz):
        emfz = torch.tensor(emfz, dtype=torch.float64)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Get cell sizes
    dx = grid.dx
    dy = grid.dy
    dz = grid.dz
    
    device = bx.device
    dtype = bx.dtype
    
    # Create dx, dy, dz as tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
    
    # Update Bx: dBx/dt = -(dEMFz/dy - dEMFy/dz)
    # dEMFz/dy = (emfz[i, j+1, k] - emfz[i, j, k]) / dy[j]
    # dEMFy/dz = (emfy[i, j, k+1] - emfy[i, j, k]) / dz[k]
    
    emfz_roll_j = torch.roll(emfz, -1, dims=1)
    emfy_roll_k = torch.roll(emfy, -1, dims=2)
    
    demfz_dy = (emfz_roll_j[:nx+1, :ny, :nz] - emfz[:nx+1, :ny, :nz]) / dy_t[:, :ny, :]
    demfy_dz = (emfy_roll_k[:nx+1, :ny, :nz] - emfy[:nx+1, :ny, :nz]) / dz_t[:, :, :nz]
    
    bx[:nx+1, :ny, :nz] -= dt * (demfz_dy - demfy_dz)
    
    # Update By: dBy/dt = -(dEMFx/dz - dEMFz/dx)
    emfx_roll_k = torch.roll(emfx, -1, dims=2)
    emfz_roll_i = torch.roll(emfz, -1, dims=0)
    
    demfx_dz = (emfx_roll_k[:nx, :ny+1, :nz] - emfx[:nx, :ny+1, :nz]) / dz_t[:, :, :nz]
    demfz_dx = (emfz_roll_i[:nx, :ny+1, :nz] - emfz[:nx, :ny+1, :nz]) / dx_t[:nx, :, :]
    
    by[:nx, :ny+1, :nz] -= dt * (demfx_dz - demfz_dx)
    
    # Update Bz: dBz/dt = -(dEMFy/dx - dEMFx/dy)
    emfy_roll_i = torch.roll(emfy, -1, dims=0)
    emfx_roll_j = torch.roll(emfx, -1, dims=1)
    
    demfy_dx = (emfy_roll_i[:nx, :ny, :nz+1] - emfy[:nx, :ny, :nz+1]) / dx_t[:nx, :, :]
    demfx_dy = (emfx_roll_j[:nx, :ny, :nz+1] - emfx[:nx, :ny, :nz+1]) / dy_t[:, :ny, :]
    
    bz[:nx, :ny, :nz+1] -= dt * (demfy_dx - demfx_dy)