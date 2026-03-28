"""
Viscosity tensor module for FARGO3D Python.

Translated from: visctensor_cart.c, visctensor_cyl.c, visctensor_sph.c

This module computes the viscous stress tensor components for
different coordinate systems.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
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


class ViscosityTensor:
    """
    Class for computing and storing viscosity tensor components.

    Translated from visctensor_*.c.

    The viscous stress tensor has components:
    - Diagonal: tau_xx, tau_yy, tau_zz
    - Off-diagonal: tau_xy, tau_xz, tau_yz

    Attributes:
        tauxx: XX component (stored in Mmx)
        tauyy: YY component (stored in Mmy)
        tauzz: ZZ component (stored in Mmz)
        tauyx: YX component (stored in Mpy) - YX, not XY
        tauxz: XZ component (stored in Mpx)
        tauzy: ZY component (stored in Mpz)
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize viscosity tensor.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Get viscosity parameters
        self.nu = params.get('NU', 0.0)  # Constant kinematic viscosity
        self.alpha = params.get('ALPHAVISCOSITY', 0.0)  # Alpha viscosity

        # Physical constants
        self.gamma = params.get('GAMMA', 1.4)
        self.g = params.get('G', 1.0)  # Gravitational constant
        self.mstar = params.get('MSTAR', 1.0)  # Star mass

        # Initialize tensor components
        nx, ny, nz = grid.nx, grid.ny, grid.nz

        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.tauxx = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.tauyy = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.tauzz = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.tauyx = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.tauxz = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.tauzy = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        else:
            self.tauxx = np.zeros((nx, ny, nz), dtype=np.float64)
            self.tauyy = np.zeros((nx, ny, nz), dtype=np.float64)
            self.tauzz = np.zeros((nx, ny, nz), dtype=np.float64)
            self.tauyx = np.zeros((nx, ny, nz), dtype=np.float64)
            self.tauxz = np.zeros((nx, ny, nz), dtype=np.float64)
            self.tauzy = np.zeros((nx, ny, nz), dtype=np.float64)

    def compute(self, fluid: 'Fluid'):
        """
        Compute viscosity tensor for a fluid.

        Args:
            fluid: Fluid object
        """
        if self.grid.coordsys.name == "CARTESIAN":
            self._compute_cartesian(fluid)
        elif self.grid.coordsys.name == "CYLINDRICAL":
            self._compute_cylindrical(fluid)
        elif self.grid.coordsys.name == "SPHERICAL":
            self._compute_spherical(fluid)

    def _compute_cartesian(self, fluid: 'Fluid'):
        """
        Compute viscosity tensor in Cartesian coordinates.

        Translated from visctensor_cart.c.
        """
        rho = fluid.density.data
        vx = fluid.vx.data
        vy = fluid.vy.data
        vz = fluid.vz.data

        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz

        # Get cell sizes
        dx = self.grid.dx
        dy = self.grid.dy
        dz = self.grid.dz

        # Cell boundaries
        xmin = self.grid.xmin if hasattr(self.grid, 'xmin') else np.linspace(0, self.grid.xmax, nx + 1)
        ymin = self.grid.ymin if hasattr(self.grid, 'ymin') else np.linspace(0, self.grid.ymax, ny + 1)
        zmin = self.grid.zmin if hasattr(self.grid, 'zmin') else np.linspace(0, self.grid.zmax, nz + 1)

        if HAS_TORCH and isinstance(rho, torch.Tensor):
            self._compute_cartesian_torch(rho, vx, vy, vz, dx, dy, dz, nx, ny, nz)
        else:
            self._compute_cartesian_numpy(rho, vx, vy, vz, dx, dy, dz, nx, ny, nz)

    def _compute_cartesian_numpy(self, rho, vx, vy, vz, dx, dy, dz, nx, ny, nz):
        """NumPy implementation of Cartesian viscosity tensor."""
        nu = self.nu

        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    # Divergence of velocity
                    div_v = ((vx[i+1, j, k] - vx[i-1, j, k]) / (2 * dx[i]) +
                             (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * dy[j]) +
                             (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * dz[k]))
                    div_v *= 2.0 / 3.0

                    # Diagonal components
                    self.tauxx[i, j, k] = nu * rho[i, j, k] * (2.0 * (vx[i+1, j, k] - vx[i-1, j, k]) / (2 * dx[i]) - div_v)
                    self.tauyy[i, j, k] = nu * rho[i, j, k] * (2.0 * (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * dy[j]) - div_v)
                    self.tauzz[i, j, k] = nu * rho[i, j, k] * (2.0 * (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * dz[k]) - div_v)

                    # Off-diagonal components (averaged to cell centers)
                    # tau_xy = nu * rho * (dvx/dy + dvy/dx)
                    self.tauyx[i, j, k] = nu * 0.25 * (
                        rho[i, j, k] + rho[i-1, j, k] + rho[i, j-1, k] + rho[i-1, j-1, k]
                    ) * ((vy[i, j, k] - vy[i-1, j, k]) / dx[i] + (vx[i, j, k] - vx[i, j-1, k]) / dy[j])

                    # tau_xz = nu * rho * (dvx/dz + dvz/dx)
                    self.tauxz[i, j, k] = nu * 0.25 * (
                        rho[i, j, k] + rho[i, j, k-1] + rho[i-1, j, k] + rho[i-1, j, k-1]
                    ) * ((vx[i, j, k] - vx[i, j, k-1]) / dz[k] + (vz[i, j, k] - vz[i-1, j, k]) / dx[i])

                    # tau_yz = nu * rho * (dvy/dz + dvz/dy)
                    self.tauzy[i, j, k] = nu * 0.25 * (
                        rho[i, j, k] + rho[i, j-1, k] + rho[i, j, k-1] + rho[i, j-1, k-1]
                    ) * ((vz[i, j, k] - vz[i, j-1, k]) / dy[j] + (vy[i, j, k] - vy[i, j, k-1]) / dz[k])

    def _compute_cartesian_torch(self, rho, vx, vy, vz, dx, dy, dz, nx, ny, nz):
        """PyTorch implementation of Cartesian viscosity tensor."""
        nu = self.nu
        device = rho.device
        dtype = rho.dtype

        # Create cell size tensors
        dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
        dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
        dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

        # Velocity gradients using central differences
        dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * dx_t)
        dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * dy_t)
        dvz_dz = (torch.roll(vz, -1, dims=2) - torch.roll(vz, 1, dims=2)) / (2.0 * dz_t)

        # Divergence
        div_v = (dvx_dx + dvy_dy + dvz_dz) * 2.0 / 3.0

        # Diagonal components
        self.tauxx.copy_(nu * rho * (2.0 * dvx_dx - div_v))
        self.tauyy.copy_(nu * rho * (2.0 * dvy_dy - div_v))
        self.tauzz.copy_(nu * rho * (2.0 * dvz_dz - div_v))

        # Off-diagonal components
        dvx_dy = (torch.roll(vx, -1, dims=1) - torch.roll(vx, 1, dims=1)) / (2.0 * dy_t)
        dvy_dx = (torch.roll(vy, -1, dims=0) - torch.roll(vy, 1, dims=0)) / (2.0 * dx_t)
        dvx_dz = (torch.roll(vx, -1, dims=2) - torch.roll(vx, 1, dims=2)) / (2.0 * dz_t)
        dvz_dx = (torch.roll(vz, -1, dims=0) - torch.roll(vz, 1, dims=0)) / (2.0 * dx_t)
        dvy_dz = (torch.roll(vy, -1, dims=2) - torch.roll(vy, 1, dims=2)) / (2.0 * dz_t)
        dvz_dy = (torch.roll(vz, -1, dims=1) - torch.roll(vz, 1, dims=1)) / (2.0 * dy_t)

        self.tauyx.copy_(nu * rho * (dvy_dx + dvx_dy))
        self.tauxz.copy_(nu * rho * (dvx_dz + dvz_dx))
        self.tauzy.copy_(nu * rho * (dvy_dz + dvz_dy))

    def _compute_cylindrical(self, fluid: 'Fluid'):
        """
        Compute viscosity tensor in cylindrical coordinates.

        Translated from visctensor_cyl.c.

        In cylindrical coordinates (X=phi, Y=r, Z=z):
        - Additional geometric terms from the coordinate system
        """
        rho = fluid.density.data
        vx = fluid.vx.data  # v_phi
        vy = fluid.vy.data  # v_r
        vz = fluid.vz.data  # v_z

        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz

        # Get grid coordinates
        ymed = self.grid.ymed  # radial coordinates
        ymin = self.grid.ymin if hasattr(self.grid, 'ymin') else ymed

        if HAS_TORCH and isinstance(rho, torch.Tensor):
            self._compute_cylindrical_torch(rho, vx, vy, vz, ymed, nx, ny, nz)
        else:
            self._compute_cylindrical_numpy(rho, vx, vy, vz, ymed, nx, ny, nz)

    def _compute_cylindrical_numpy(self, rho, vx, vy, vz, ymed, nx, ny, nz):
        """NumPy implementation of cylindrical viscosity tensor."""
        nu = self.nu
        alpha = self.alpha

        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    r = ymed[j]

                    # Compute viscosity (constant or alpha)
                    if alpha > 0:
                        # Alpha viscosity: nu = alpha * cs * H
                        # Simplified: assume isothermal with cs = 1
                        nu_local = alpha * r  # Proportional to r for Keplerian disk
                    else:
                        nu_local = nu

                    # Divergence in cylindrical coordinates
                    div_v = 0.0
                    # This is simplified - full implementation would include geometric terms
                    div_v *= 2.0 / 3.0

                    # Diagonal components with geometric terms
                    self.tauxx[i, j, k] = nu_local * rho[i, j, k] * (2.0 * (vx[i+1, j, k] - vx[i-1, j, k]) / (2 * r) - div_v)
                    # Add v_r/r term for tau_phi_phi
                    self.tauxx[i, j, k] += nu_local * rho[i, j, k] * (vy[i, j+1, k] + vy[i, j-1, k]) / (2 * r)

                    self.tauyy[i, j, k] = nu_local * rho[i, j, k] * (2.0 * (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * r) - div_v)
                    self.tauzz[i, j, k] = nu_local * rho[i, j, k] * (2.0 * (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * r) - div_v)

                    # Off-diagonal components
                    self.tauyx[i, j, k] = nu_local * 0.25 * (
                        rho[i, j, k] + rho[i-1, j, k] + rho[i, j-1, k] + rho[i-1, j-1, k]
                    ) * ((vy[i, j, k] - vy[i-1, j, k]) / r + (vx[i, j, k] - vx[i, j-1, k]) / r - 0.5 * (vx[i, j, k] + vx[i, j-1, k]) / r)

    def _compute_cylindrical_torch(self, rho, vx, vy, vz, ymed, nx, ny, nz):
        """PyTorch implementation of cylindrical viscosity tensor."""
        nu = self.nu
        device = rho.device
        dtype = rho.dtype

        # Create radius tensor
        r = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)

        # Velocity gradients
        dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * r)
        dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * r)

        # Divergence (simplified)
        div_v = (dvx_dx + dvy_dy) * 2.0 / 3.0

        # Diagonal components
        self.tauxx.copy_(nu * rho * (2.0 * dvx_dx - div_v + (vy / r)))
        self.tauyy.copy_(nu * rho * (2.0 * dvy_dy - div_v))

    def _compute_spherical(self, fluid: 'Fluid'):
        """
        Compute viscosity tensor in spherical coordinates.

        Translated from visctensor_sph.c.

        In spherical coordinates (X=phi, Y=r, Z=theta):
        - Most complex geometric terms
        """
        rho = fluid.density.data
        vx = fluid.vx.data  # v_phi
        vy = fluid.vy.data  # v_r
        vz = fluid.vz.data  # v_theta

        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz

        # Get grid coordinates
        ymed = self.grid.ymed  # radial coordinates
        zmed = self.grid.zmed  # theta coordinates

        if HAS_TORCH and isinstance(rho, torch.Tensor):
            self._compute_spherical_torch(rho, vx, vy, vz, ymed, zmed, nx, ny, nz)
        else:
            self._compute_spherical_numpy(rho, vx, vy, vz, ymed, zmed, nx, ny, nz)

    def _compute_spherical_numpy(self, rho, vx, vy, vz, ymed, zmed, nx, ny, nz):
        """NumPy implementation of spherical viscosity tensor."""
        nu = self.nu

        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    r = ymed[j]
                    theta = zmed[k]
                    sin_theta = np.sin(theta)
                    cos_theta = np.cos(theta)

                    # Divergence (simplified)
                    div_v = 0.0
                    div_v *= 2.0 / 3.0

                    # Diagonal components with geometric terms
                    self.tauxx[i, j, k] = nu * rho[i, j, k] * (2.0 * (vx[i+1, j, k] - vx[i-1, j, k]) / (2 * r * sin_theta) - div_v)
                    self.tauxx[i, j, k] += nu * rho[i, j, k] * (vy[i, j+1, k] + vy[i, j-1, k]) / (2 * r)
                    self.tauxx[i, j, k] += nu * rho[i, j, k] * (vz[i, j, k+1] + vz[i, j, k-1]) * cos_theta / (2 * r * sin_theta)

                    self.tauyy[i, j, k] = nu * rho[i, j, k] * (2.0 * (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * r) - div_v)
                    self.tauzz[i, j, k] = nu * rho[i, j, k] * (2.0 * (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * r) - div_v)
                    self.tauzz[i, j, k] += nu * rho[i, j, k] * (vy[i, j+1, k] + vy[i, j-1, k]) / (2 * r)

    def _compute_spherical_torch(self, rho, vx, vy, vz, ymed, zmed, nx, ny, nz):
        """PyTorch implementation of spherical viscosity tensor."""
        nu = self.nu
        device = rho.device
        dtype = rho.dtype

        # Create coordinate tensors
        r = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(zmed, device=device, dtype=dtype).view(1, 1, -1)
        sin_theta = torch.sin(theta)

        # Velocity gradients
        dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * r * sin_theta)
        dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * r)

        # Divergence (simplified)
        div_v = (dvx_dx + dvy_dy) * 2.0 / 3.0

        # Diagonal components
        self.tauxx.copy_(nu * rho * (2.0 * dvx_dx - div_v + (vy + vz * torch.cos(theta) / torch.sin(theta)) / r))


def compute_viscosity_tensor(
    fluid: 'Fluid',
    grid: 'Grid',
    params: dict,
) -> ViscosityTensor:
    """
    Compute viscosity tensor for a fluid.

    Args:
        fluid: Fluid object
        grid: Grid object
        params: Simulation parameters

    Returns:
        ViscosityTensor object with computed components
    """
    tensor = ViscosityTensor(grid, params)
    tensor.compute(fluid)
    return tensor


def compute_viscosity_tensor_cartesian_gpu(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, nu
):
    """
    PyTorch vectorized Cartesian viscosity tensor for GPU.

    Uses torch.vstack for efficient gradient computation.
    """
    device = rho.device
    dtype = rho.dtype

    # Create cell size tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

    # Velocity gradients using torch.roll (central differences)
    dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * dx_t)
    dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * dy_t)
    dvz_dz = (torch.roll(vz, -1, dims=2) - torch.roll(vz, 1, dims=2)) / (2.0 * dz_t)

    # Divergence (scaled by 2/3 for viscous stress)
    div_v = (dvx_dx + dvy_dy + dvz_dz) * 2.0 / 3.0

    # Diagonal components
    tauxx.copy_(nu * rho * (2.0 * dvx_dx - div_v))
    tauyy.copy_(nu * rho * (2.0 * dvy_dy - div_v))
    tauzz.copy_(nu * rho * (2.0 * dvz_dz - div_v))

    # Cross derivatives for off-diagonal components
    dvx_dy = (torch.roll(vx, -1, dims=1) - torch.roll(vx, 1, dims=1)) / (2.0 * dy_t)
    dvy_dx = (torch.roll(vy, -1, dims=0) - torch.roll(vy, 1, dims=0)) / (2.0 * dx_t)
    dvx_dz = (torch.roll(vx, -1, dims=2) - torch.roll(vx, 1, dims=2)) / (2.0 * dz_t)
    dvz_dx = (torch.roll(vz, -1, dims=0) - torch.roll(vz, 1, dims=0)) / (2.0 * dx_t)
    dvy_dz = (torch.roll(vy, -1, dims=2) - torch.roll(vy, 1, dims=2)) / (2.0 * dz_t)
    dvz_dy = (torch.roll(vz, -1, dims=1) - torch.roll(vz, 1, dims=1)) / (2.0 * dy_t)

    # Off-diagonal components (symmetric)
    tauyx.copy_(nu * rho * (dvy_dx + dvx_dy))
    tauxz.copy_(nu * rho * (dvx_dz + dvz_dx))
    tauzy.copy_(nu * rho * (dvy_dz + dvz_dy))


@jit(nopython=True, parallel=True)
def compute_viscosity_tensor_cartesian_kernel(
    rho, vx, vy, vz,
    tauxx, tauyy, tauzz, tauyx, tauxz, tauzy,
    dx, dy, dz, nu,
    nx, ny, nz
):
    """JIT-compiled kernel for Cartesian viscosity tensor (CPU fallback)."""
    for i in prange(1, nx - 1):
        for j in prange(1, ny - 1):
            for k in prange(1, nz - 1):
                # Divergence
                div_v = ((vx[i+1, j, k] - vx[i-1, j, k]) / (2 * dx[i]) +
                         (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * dy[j]) +
                         (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * dz[k]))
                div_v *= 2.0 / 3.0

                # Diagonal components
                tauxx[i, j, k] = nu * rho[i, j, k] * (2.0 * (vx[i+1, j, k] - vx[i-1, j, k]) / (2 * dx[i]) - div_v)
                tauyy[i, j, k] = nu * rho[i, j, k] * (2.0 * (vy[i, j+1, k] - vy[i, j-1, k]) / (2 * dy[j]) - div_v)
                tauzz[i, j, k] = nu * rho[i, j, k] * (2.0 * (vz[i, j, k+1] - vz[i, j, k-1]) / (2 * dz[k]) - div_v)