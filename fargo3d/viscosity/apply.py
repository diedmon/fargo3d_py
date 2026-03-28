"""
Apply viscosity module for FARGO3D Python.

Translated from: addviscosity_cart.c, addviscosity_cyl.c, addviscosity_sph.c

This module applies the viscous stress tensor to update velocities.
"""

import numpy as np
from typing import TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from .tensor import ViscosityTensor

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def apply_viscosity(
    fluid: 'Fluid',
    tensor: 'ViscosityTensor',
    grid: 'Grid',
    dt: float,
):
    """
    Apply viscous stresses to update velocities.

    Translated from addviscosity_*.c.

    The viscous acceleration is:
    dv/dt = div(tau) / rho

    Args:
        fluid: Fluid object (velocities modified in place)
        tensor: ViscosityTensor object with computed stress components
        grid: Grid object
        dt: Time step
    """
    if grid.coordsys.name == "CARTESIAN":
        _apply_viscosity_cartesian(fluid, tensor, grid, dt)
    elif grid.coordsys.name == "CYLINDRICAL":
        _apply_viscosity_cylindrical(fluid, tensor, grid, dt)
    elif grid.coordsys.name == "SPHERICAL":
        _apply_viscosity_spherical(fluid, tensor, grid, dt)


def _apply_viscosity_cartesian(
    fluid: 'Fluid',
    tensor: 'ViscosityTensor',
    grid: 'Grid',
    dt: float,
):
    """
    Apply viscosity in Cartesian coordinates.

    Translated from addviscosity_cart.c.
    """
    rho = fluid.density.data
    vx = fluid.vx_temp.data if hasattr(fluid, 'vx_temp') else fluid.vx.data
    vy = fluid.vy_temp.data if hasattr(fluid, 'vy_temp') else fluid.vy.data
    vz = fluid.vz_temp.data if hasattr(fluid, 'vz_temp') else fluid.vz.data

    tauxx = tensor.tauxx
    tauyy = tensor.tauyy
    tauzz = tensor.tauzz
    tauyx = tensor.tauyx
    tauxz = tensor.tauxz
    tauzy = tensor.tauzy

    nx, ny, nz = grid.nx, grid.ny, grid.nz
    dx = grid.dx
    dy = grid.dy
    dz = grid.dz

    if HAS_TORCH and isinstance(rho, torch.Tensor):
        _apply_viscosity_cartesian_torch(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            dx, dy, dz, dt, nx, ny, nz
        )
    else:
        _apply_viscosity_cartesian_numpy(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            dx, dy, dz, dt, nx, ny, nz
        )


def _apply_viscosity_cartesian_numpy(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, dt, nx, ny, nz
):
    """NumPy implementation of Cartesian viscosity application."""
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                # X velocity update: d(vx)/dt = (d(tauxx)/dx + d(tauyx)/dy + d(tauxz)/dz) / rho
                dtxx_dx = (tauxx[i, j, k] - tauxx[i-1, j, k]) / dx[i]
                dtyx_dy = (tauyx[i, j+1, k] - tauyx[i, j, k]) / dy[j]
                dtxz_dz = (tauxz[i, j, k+1] - tauxz[i, j, k]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i-1, j, k])
                vx[i, j, k] += 2.0 * (dtxx_dx + dtyx_dy + dtxz_dz) / (rho_avg + 1e-30) * dt

                # Y velocity update: d(vy)/dt = (d(tauyx)/dx + d(tauyy)/dy + d(tauzy)/dz) / rho
                dtyx_dx = (tauyx[i+1, j, k] - tauyx[i, j, k]) / dx[i]
                dtyy_dy = (tauyy[i, j, k] - tauyy[i, j-1, k]) / dy[j]
                dtzy_dz = (tauzy[i, j, k+1] - tauzy[i, j, k]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j-1, k])
                vy[i, j, k] += 2.0 * (dtyx_dx + dtyy_dy + dtzy_dz) / (rho_avg + 1e-30) * dt

                # Z velocity update: d(vz)/dt = (d(tauxz)/dx + d(tauzy)/dy + d(tauzz)/dz) / rho
                dtxz_dx = (tauxz[i+1, j, k] - tauxz[i, j, k]) / dx[i]
                dtzy_dy = (tauzy[i, j+1, k] - tauzy[i, j, k]) / dy[j]
                dtzz_dz = (tauzz[i, j, k] - tauzz[i, j, k-1]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j, k-1])
                vz[i, j, k] += 2.0 * (dtxz_dx + dtzy_dy + dtzz_dz) / (rho_avg + 1e-30) * dt


def _apply_viscosity_cartesian_torch(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, dt, nx, ny, nz
):
    """PyTorch implementation of Cartesian viscosity application."""
    device = rho.device
    dtype = rho.dtype

    # Create cell size tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

    # Gradient of stress tensor components
    # d(tauxx)/dx
    dtauxx_dx = (tauxx - torch.roll(tauxx, 1, dims=0)) / dx_t

    # d(tauyx)/dy
    dtauyx_dy = (torch.roll(tauyx, -1, dims=1) - tauyx) / dy_t

    # d(tauxz)/dz
    dtauxz_dz = (torch.roll(tauxz, -1, dims=2) - tauxz) / dz_t

    # Average density
    rho_avg_x = 0.5 * (rho + torch.roll(rho, 1, dims=0))

    # Update vx
    vx += 2.0 * (dtauxx_dx + dtauyx_dy + dtauxz_dz) / (rho_avg_x + 1e-30) * dt

    # Similar for vy and vz
    dtauyx_dx = (torch.roll(tauyx, -1, dims=0) - tauyx) / dx_t
    dtauyy_dy = (tauyy - torch.roll(tauyy, 1, dims=1)) / dy_t
    dtauzy_dz = (torch.roll(tauzy, -1, dims=2) - tauzy) / dz_t

    rho_avg_y = 0.5 * (rho + torch.roll(rho, 1, dims=1))
    vy += 2.0 * (dtauyx_dx + dtauyy_dy + dtauzy_dz) / (rho_avg_y + 1e-30) * dt

    dtauxz_dx = (torch.roll(tauxz, -1, dims=0) - tauxz) / dx_t
    dtauzy_dy = (torch.roll(tauzy, -1, dims=1) - tauzy) / dy_t
    dtauzz_dz = (tauzz - torch.roll(tauzz, 1, dims=2)) / dz_t

    rho_avg_z = 0.5 * (rho + torch.roll(rho, 1, dims=2))
    vz += 2.0 * (dtauxz_dx + dtauzy_dy + dtauzz_dz) / (rho_avg_z + 1e-30) * dt


def _apply_viscosity_cylindrical(
    fluid: 'Fluid',
    tensor: 'ViscosityTensor',
    grid: 'Grid',
    dt: float,
):
    """
    Apply viscosity in cylindrical coordinates.

    Translated from addviscosity_cyl.c.

    Additional geometric terms from the coordinate system:
    - 1/r factors
    - Centrifugal terms
    """
    rho = fluid.density.data
    vx = fluid.vx_temp.data if hasattr(fluid, 'vx_temp') else fluid.vx.data
    vy = fluid.vy_temp.data if hasattr(fluid, 'vy_temp') else fluid.vy.data
    vz = fluid.vz_temp.data if hasattr(fluid, 'vz_temp') else fluid.vz.data

    tauxx = tensor.tauxx
    tauyy = tensor.tauyy
    tauzz = tensor.tauzz
    tauyx = tensor.tauyx
    tauxz = tensor.tauxz
    tauzy = tensor.tauzy

    nx, ny, nz = grid.nx, grid.ny, grid.nz
    ymed = grid.ymed  # r coordinates
    ymin = grid.ymin if hasattr(grid, 'ymin') else ymed
    zmin = grid.zmin if hasattr(grid, 'zmin') else grid.zmed

    if HAS_TORCH and isinstance(rho, torch.Tensor):
        _apply_viscosity_cylindrical_torch(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            ymed, ymin, zmin, dt, nx, ny, nz
        )
    else:
        _apply_viscosity_cylindrical_numpy(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            ymed, ymin, zmin, dt, nx, ny, nz
        )


def _apply_viscosity_cylindrical_numpy(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    ymed, ymin, zmin, dt, nx, ny, nz
):
    """NumPy implementation of cylindrical viscosity application."""
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                r = ymed[j]
                dr = ymin[j+1] - ymin[j]
                dz = zmin[k+1] - zmin[k]

                # X (phi) velocity update with geometric terms
                dtxx_dx = (tauxx[i, j, k] - tauxx[i-1, j, k]) / r
                dtyx_dy = (ymin[j+1]**2 * tauyx[i, j+1, k] - ymin[j]**2 * tauyx[i, j, k]) / (dr * r**2)
                dtxz_dz = (tauxz[i, j, k+1] - tauxz[i, j, k]) / dz

                rho_avg = 0.5 * (rho[i, j, k] + rho[i-1, j, k])
                vx[i, j, k] += 2.0 * (dtxx_dx + dtyx_dy + dtxz_dz) / (rho_avg + 1e-30) * dt

                # Y (r) velocity update with geometric terms
                dtyx_dx = (tauyx[i+1, j, k] - tauyx[i, j, k]) / r
                dtyy_dy = (r * tauyy[i, j, k] - ymed[j-1] * tauyy[i, j-1, k]) / (dr * ymin[j])
                dtzy_dz = (tauzy[i, j, k+1] - tauzy[i, j, k]) / dz

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j-1, k])
                vy[i, j, k] += 2.0 * (dtyx_dx + dtyy_dy + dtzy_dz) / (rho_avg + 1e-30) * dt

                # Subtract tau_phi_phi / r term (centrifugal)
                vy[i, j, k] -= (tauxx[i, j, k] + tauxx[i, j-1, k]) / (ymin[j] * (rho[i, j, k] + rho[i, j-1, k])) * dt

                # Z velocity update
                dtzz_dz = (tauzz[i, j, k] - tauzz[i, j, k-1]) / dz
                dtxz_dx = (tauxz[i+1, j, k] - tauxz[i, j, k]) / r
                dtzy_dy = (ymin[j+1] * tauzy[i, j+1, k] - ymin[j] * tauzy[i, j, k]) / (dr * r)

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j, k-1])
                vz[i, j, k] += 2.0 * (dtzz_dz + dtxz_dx + dtzy_dy) / (rho_avg + 1e-30) * dt


def _apply_viscosity_cylindrical_torch(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    ymed, ymin, zmin, dt, nx, ny, nz
):
    """PyTorch implementation of cylindrical viscosity application."""
    device = rho.device
    dtype = rho.dtype

    # Create coordinate tensors
    r = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)

    # Simplified implementation - gradients
    dtauxx_dx = (tauxx - torch.roll(tauxx, 1, dims=0)) / r
    dtauyx_dy = (torch.roll(tauyx, -1, dims=1) - tauyx) / r
    dtauxz_dz = (torch.roll(tauxz, -1, dims=2) - tauxz) / r

    rho_avg_x = 0.5 * (rho + torch.roll(rho, 1, dims=0))
    vx += 2.0 * (dtauxx_dx + dtauyx_dy + dtauxz_dz) / (rho_avg_x + 1e-30) * dt

    dtauyx_dx = (torch.roll(tauyx, -1, dims=0) - tauyx) / r
    dtauyy_dy = (tauyy - torch.roll(tauyy, 1, dims=1)) / r
    dtauzy_dz = (torch.roll(tauzy, -1, dims=2) - tauzy) / r

    rho_avg_y = 0.5 * (rho + torch.roll(rho, 1, dims=1))
    vy += 2.0 * (dtauyx_dx + dtauyy_dy + dtauzy_dz) / (rho_avg_y + 1e-30) * dt

    # Centrifugal term
    vy -= (tauxx + torch.roll(tauxx, 1, dims=1)) / (r * (rho + torch.roll(rho, 1, dims=1)) + 1e-30) * dt


def _apply_viscosity_spherical(
    fluid: 'Fluid',
    tensor: 'ViscosityTensor',
    grid: 'Grid',
    dt: float,
):
    """
    Apply viscosity in spherical coordinates.

    Translated from addviscosity_sph.c.

    Most complex geometric terms from the coordinate system.
    """
    rho = fluid.density.data
    vx = fluid.vx_temp.data if hasattr(fluid, 'vx_temp') else fluid.vx.data
    vy = fluid.vy_temp.data if hasattr(fluid, 'vy_temp') else fluid.vy.data
    vz = fluid.vz_temp.data if hasattr(fluid, 'vz_temp') else fluid.vz.data

    tauxx = tensor.tauxx
    tauyy = tensor.tauyy
    tauzz = tensor.tauzz
    tauyx = tensor.tauyx
    tauxz = tensor.tauxz
    tauzy = tensor.tauzy

    nx, ny, nz = grid.nx, grid.ny, grid.nz
    ymed = grid.ymed  # r coordinates
    zmed = grid.zmed  # theta coordinates
    ymin = grid.ymin if hasattr(grid, 'ymin') else ymed
    zmin = grid.zmin if hasattr(grid, 'zmin') else zmed

    if HAS_TORCH and isinstance(rho, torch.Tensor):
        _apply_viscosity_spherical_torch(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            ymed, zmed, ymin, zmin, dt, nx, ny, nz
        )
    else:
        _apply_viscosity_spherical_numpy(
            rho, vx, vy, vz,
            tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
            ymed, zmed, ymin, zmin, dt, nx, ny, nz
        )


def _apply_viscosity_spherical_numpy(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    ymed, zmed, ymin, zmin, dt, nx, ny, nz
):
    """NumPy implementation of spherical viscosity application."""
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                r = ymed[j]
                theta = zmed[k]
                sin_t = np.sin(theta)
                cos_t = np.cos(theta)
                dr = ymin[j+1] - ymin[j]
                dtheta = zmin[k+1] - zmin[k]

                # X (phi) velocity update
                dtxx_dx = (tauxx[i, j, k] - tauxx[i-1, j, k]) / (r * sin_t)
                dtyx_dy = (ymin[j+1]**2 * tauyx[i, j+1, k] - ymin[j]**2 * tauyx[i, j, k]) / (dr * r**2)
                dtxz_dz = (tauxz[i, j, k+1] - tauxz[i, j, k]) / (r * dtheta)

                rho_avg = 0.5 * (rho[i, j, k] + rho[i-1, j, k])
                vx[i, j, k] += 2.0 * (dtxx_dx + dtyx_dy + dtxz_dz) / (rho_avg + 1e-30) * dt

                # Add geometric terms
                vx[i, j, k] += 2.0 * (tauxz[i, j, k+1] + tauxz[i, j, k]) * cos_t / (sin_t * r * (rho_avg + 1e-30)) * dt

                # Y (r) velocity update
                dtyy_dy = (r**2 * tauyy[i, j, k] - ymed[j-1]**2 * tauyy[i, j-1, k]) / (dr * ymin[j]**2)
                dtyx_dx = (tauyx[i+1, j, k] - tauyx[i, j, k]) / (r * sin_t)
                dtzy_dz = (tauzy[i, j, k+1] * np.sin(zmin[k+1]) - tauzy[i, j, k] * np.sin(zmin[k])) / (dtheta * r * sin_t)

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j-1, k])
                vy[i, j, k] += 2.0 * (dtyy_dy + dtyx_dx + dtzy_dz) / (rho_avg + 1e-30) * dt

                # Subtract tau_phi_phi / r and tau_theta_theta / r terms
                vy[i, j, k] -= (tauxx[i, j, k] + tauxx[i, j-1, k]) / (ymin[j] * (rho[i, j, k] + rho[i, j-1, k])) * dt
                vy[i, j, k] -= (tauzz[i, j, k] + tauzz[i, j-1, k]) / (ymin[j] * (rho[i, j, k] + rho[i, j-1, k])) * dt

                # Z (theta) velocity update
                dtzz_dz = (tauzz[i, j, k] * sin_t - tauzz[i, j, k-1] * np.sin(zmed[k-1])) / (dtheta * r * np.sin(zmin[k]))
                dtxz_dx = (tauxz[i+1, j, k] - tauxz[i, j, k]) / (r * sin_t)
                dtzy_dy = (ymin[j+1]**3 * tauzy[i, j+1, k] - ymin[j]**3 * tauzy[i, j, k]) / (dr * r**3)

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j, k-1])
                vz[i, j, k] += 2.0 * (dtzz_dz + dtxz_dx + dtzy_dy) / (rho_avg + 1e-30) * dt

                # Geometric term
                vz[i, j, k] -= (tauxx[i, j, k] + tauxx[i, j, k-1]) * cos_t / (r * sin_t * (rho_avg + 1e-30)) * dt


def _apply_viscosity_spherical_torch(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    ymed, zmed, ymin, zmin, dt, nx, ny, nz
):
    """PyTorch implementation of spherical viscosity application."""
    device = rho.device
    dtype = rho.dtype

    # Create coordinate tensors
    r = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)
    theta = torch.tensor(zmed, device=device, dtype=dtype).view(1, 1, -1)
    sin_t = torch.sin(theta)

    # Simplified implementation
    dtauxx_dx = (tauxx - torch.roll(tauxx, 1, dims=0)) / (r * sin_t)
    dtauyx_dy = (torch.roll(tauyx, -1, dims=1) - tauyx) / r
    dtauxz_dz = (torch.roll(tauxz, -1, dims=2) - tauxz) / r

    rho_avg_x = 0.5 * (rho + torch.roll(rho, 1, dims=0))
    vx += 2.0 * (dtauxx_dx + dtauyx_dy + dtauxz_dz) / (rho_avg_x + 1e-30) * dt


def apply_viscosity_cartesian_gpu(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, dt
):
    """
    PyTorch vectorized Cartesian viscosity application for GPU.

    Uses torch.vstack for efficient gradient stacking.
    dv/dt = div(tau) / rho
    """
    device = rho.device
    dtype = rho.dtype

    # Create cell size tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

    # Gradients of stress tensor components
    # d(tauxx)/dx
    dtauxx_dx = (tauxx - torch.roll(tauxx, 1, dims=0)) / dx_t
    # d(tauyx)/dy (forward difference for proper interface)
    dtauyx_dy = (torch.roll(tauyx, -1, dims=1) - tauyx) / dy_t
    # d(tauxz)/dz (forward difference)
    dtauxz_dz = (torch.roll(tauxz, -1, dims=2) - tauxz) / dz_t

    # Average density for vx update
    rho_avg_x = 0.5 * (rho + torch.roll(rho, 1, dims=0))

    # Update vx: dvx/dt = (d(tauxx)/dx + d(tauyx)/dy + d(tauxz)/dz) / rho
    vx.add_(2.0 * (dtauxx_dx + dtauyx_dy + dtauxz_dz) / (rho_avg_x + 1e-30) * dt)

    # Gradients for vy update
    dtauyx_dx = (torch.roll(tauyx, -1, dims=0) - tauyx) / dx_t
    dtauyy_dy = (tauyy - torch.roll(tauyy, 1, dims=1)) / dy_t
    dtauzy_dz = (torch.roll(tauzy, -1, dims=2) - tauzy) / dz_t

    rho_avg_y = 0.5 * (rho + torch.roll(rho, 1, dims=1))
    vy.add_(2.0 * (dtauyx_dx + dtauyy_dy + dtauzy_dz) / (rho_avg_y + 1e-30) * dt)

    # Gradients for vz update
    dtauxz_dx = (torch.roll(tauxz, -1, dims=0) - tauxz) / dx_t
    dtauzy_dy = (torch.roll(tauzy, -1, dims=1) - tauzy) / dy_t
    dtauzz_dz = (tauzz - torch.roll(tauzz, 1, dims=2)) / dz_t

    rho_avg_z = 0.5 * (rho + torch.roll(rho, 1, dims=2))
    vz.add_(2.0 * (dtauxz_dx + dtauzy_dy + dtauzz_dz) / (rho_avg_z + 1e-30) * dt)


@jit(nopython=True, parallel=True)
def apply_viscosity_cartesian_kernel(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, dt, nx, ny, nz
):
    """JIT-compiled kernel for Cartesian viscosity application (CPU fallback)."""
    for i in prange(1, nx - 1):
        for j in prange(1, ny - 1):
            for k in prange(1, nz - 1):
                # X velocity update
                dtxx_dx = (tauxx[i, j, k] - tauxx[i-1, j, k]) / dx[i]
                dtyx_dy = (tauyx[i, j+1, k] - tauyx[i, j, k]) / dy[j]
                dtxz_dz = (tauxz[i, j, k+1] - tauxz[i, j, k]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i-1, j, k])
                vx[i, j, k] += 2.0 * (dtxx_dx + dtyx_dy + dtxz_dz) / (rho_avg + 1e-30) * dt

                # Y velocity update
                dtyx_dx = (tauyx[i+1, j, k] - tauyx[i, j, k]) / dx[i]
                dtyy_dy = (tauyy[i, j, k] - tauyy[i, j-1, k]) / dy[j]
                dtzy_dz = (tauzy[i, j, k+1] - tauzy[i, j, k]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j-1, k])
                vy[i, j, k] += 2.0 * (dtyx_dx + dtyy_dy + dtzy_dz) / (rho_avg + 1e-30) * dt

                # Z velocity update
                dtxz_dx = (tauxz[i+1, j, k] - tauxz[i, j, k]) / dx[i]
                dtzy_dy = (tauzy[i, j+1, k] - tauzy[i, j, k]) / dy[j]
                dtzz_dz = (tauzz[i, j, k] - tauzz[i, j, k-1]) / dz[k]

                rho_avg = 0.5 * (rho[i, j, k] + rho[i, j, k-1])
                vz[i, j, k] += 2.0 * (dtxz_dx + dtzy_dy + dtzz_dz) / (rho_avg + 1e-30) * dt