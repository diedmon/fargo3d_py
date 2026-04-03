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

        # Tensor storage is allocated lazily to match the fluid backend and the
        # full field shape, including ghost zones.
        self.tauxx = None
        self.tauyy = None
        self.tauzz = None
        self.tauyx = None
        self.tauxz = None
        self.tauzy = None

    def _ensure_storage(self, reference):
        """Allocate tensor storage that matches the backend and shape of a field."""
        shape = reference.shape
        if HAS_TORCH and isinstance(reference, torch.Tensor):
            need_new = (
                not isinstance(self.tauxx, torch.Tensor)
                or self.tauxx.shape != shape
                or self.tauxx.device != reference.device
                or self.tauxx.dtype != reference.dtype
            )
            if need_new:
                kwargs = {"device": reference.device, "dtype": reference.dtype}
                self.tauxx = torch.zeros(shape, **kwargs)
                self.tauyy = torch.zeros(shape, **kwargs)
                self.tauzz = torch.zeros(shape, **kwargs)
                self.tauyx = torch.zeros(shape, **kwargs)
                self.tauxz = torch.zeros(shape, **kwargs)
                self.tauzy = torch.zeros(shape, **kwargs)
            else:
                self.tauxx.zero_()
                self.tauyy.zero_()
                self.tauzz.zero_()
                self.tauyx.zero_()
                self.tauxz.zero_()
                self.tauzy.zero_()
        else:
            dtype = reference.dtype
            need_new = (
                isinstance(self.tauxx, torch.Tensor)
                or self.tauxx is None
                or self.tauxx.shape != shape
                or self.tauxx.dtype != dtype
            )
            if need_new:
                self.tauxx = np.zeros(shape, dtype=dtype)
                self.tauyy = np.zeros(shape, dtype=dtype)
                self.tauzz = np.zeros(shape, dtype=dtype)
                self.tauyx = np.zeros(shape, dtype=dtype)
                self.tauxz = np.zeros(shape, dtype=dtype)
                self.tauzy = np.zeros(shape, dtype=dtype)
            else:
                self.tauxx.fill(0.0)
                self.tauyy.fill(0.0)
                self.tauzz.fill(0.0)
                self.tauyx.fill(0.0)
                self.tauxz.fill(0.0)
                self.tauzy.fill(0.0)

    def compute(self, fluid: 'Fluid'):
        """
        Compute viscosity tensor for a fluid.

        Args:
            fluid: Fluid object
        """
        self._ensure_storage(fluid.density.data)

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
        energy = fluid.energy.data if fluid.energy is not None else None

        if HAS_TORCH and isinstance(rho, torch.Tensor):
            self._compute_spherical_torch(rho, vx, vy, vz, energy)
        else:
            self._compute_spherical_numpy(rho, vx, vy, vz, energy)

    def _compute_spherical_numpy(self, rho, vx, vy, vz, energy):
        """NumPy implementation of visctensor_sph.c."""
        dx = self.grid.dx
        ymed = self.grid.ymed
        ymin = self.grid.ymin
        zmed = self.grid.zmed
        zmin = self.grid.zmin

        isothermal = not self.params.get('ADIABATIC', False)
        alpha = self.alpha
        nu = self.nu

        nx, ny, nz = rho.shape
        for i in range(nx):
            ip = (i + 1) % nx
            im = (i - 1) % nx
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if alpha > 0.0 and energy is not None:
                        if isothermal:
                            viscosity = alpha * energy[i, j, k] * energy[i, j, k] * np.sqrt(ymed[j] ** 3 / (self.g * self.mstar))
                            e4 = energy[i, j, k] + energy[im, j, k] + energy[i, j - 1, k] + energy[im, j - 1, k]
                            viscositym = alpha * 0.0625 * e4 * e4 * np.sqrt(ymin[j] ** 3 / (self.g * self.mstar))
                            e4 = energy[i, j, k] + energy[i, j, k - 1] + energy[im, j, k] + energy[im, j, k - 1]
                            viscosityzm = alpha * 0.0625 * e4 * e4 * np.sqrt(ymed[j] ** 3 / (self.g * self.mstar))
                            e4 = energy[i, j, k] + energy[i, j - 1, k] + energy[i, j, k - 1] + energy[i, j - 1, k - 1]
                            viscosityzmym = alpha * 0.0625 * e4 * e4 * np.sqrt(ymin[j] ** 3 / (self.g * self.mstar))
                        else:
                            pref = alpha * self.gamma * (self.gamma - 1.0)
                            viscosity = pref * energy[i, j, k] / rho[i, j, k] * np.sqrt(ymed[j] ** 3 / (self.g * self.mstar))
                            viscositym = pref * (
                                energy[i, j, k] + energy[im, j, k] + energy[i, j - 1, k] + energy[im, j - 1, k]
                            ) / (
                                rho[i, j, k] + rho[im, j, k] + rho[i, j - 1, k] + rho[im, j - 1, k]
                            ) * np.sqrt(ymin[j] ** 3 / (self.g * self.mstar))
                            viscosityzm = pref * (
                                energy[i, j, k] + energy[i, j, k - 1] + energy[im, j, k] + energy[im, j, k - 1]
                            ) / (
                                rho[i, j, k] + rho[i, j, k - 1] + rho[im, j, k] + rho[im, j, k - 1]
                            ) * np.sqrt(ymed[j] ** 3 / (self.g * self.mstar))
                            viscosityzmym = pref * (
                                energy[i, j, k] + energy[i, j - 1, k] + energy[i, j, k - 1] + energy[i, j - 1, k - 1]
                            ) / (
                                rho[i, j, k] + rho[i, j - 1, k] + rho[i, j, k - 1] + rho[i, j - 1, k - 1]
                            ) * np.sqrt(ymin[j] ** 3 / (self.g * self.mstar))
                    else:
                        viscosity = viscositym = viscosityzm = viscosityzmym = nu

                    surfx = 0.5 * (ymin[j + 1] ** 2 - ymin[j] ** 2) * (zmin[k + 1] - zmin[k])
                    surfy = ymin[j] ** 2 * (np.cos(zmin[k]) - np.cos(zmin[k + 1])) * dx[i]
                    surfy_p = ymin[j + 1] ** 2 * (np.cos(zmin[k]) - np.cos(zmin[k + 1])) * dx[i]
                    surfz = 0.5 * (ymin[j + 1] ** 2 - ymin[j] ** 2) * np.sin(zmin[k]) * dx[i]
                    surfz_p = 0.5 * (ymin[j + 1] ** 2 - ymin[j] ** 2) * np.sin(zmin[k + 1]) * dx[i]
                    invvol = 3.0 / (ymin[j + 1] ** 3 - ymin[j] ** 3) / ((np.cos(zmin[k]) - np.cos(zmin[k + 1])) * dx[i])

                    div_v = (vx[ip, j, k] - vx[i, j, k]) * surfx
                    div_v += vy[i, j + 1, k] * surfy_p - vy[i, j, k] * surfy
                    div_v += vz[i, j, k + 1] * surfz_p - vz[i, j, k] * surfz
                    div_v *= 2.0 / 3.0 * invvol

                    self.tauxx[i, j, k] = viscosity * rho[i, j, k] * (2.0 * (vx[ip, j, k] - vx[i, j, k]) / (dx[i] * ymed[j] * np.sin(zmed[k])) - div_v)
                    self.tauxx[i, j, k] += viscosity * rho[i, j, k] * (vy[i, j + 1, k] + vy[i, j, k]) / ymed[j]
                    self.tauxx[i, j, k] += viscosity * rho[i, j, k] * (vz[i, j, k + 1] + vz[i, j, k]) * np.cos(zmed[k]) / (np.sin(zmed[k]) * ymed[j])

                    self.tauyy[i, j, k] = viscosity * rho[i, j, k] * (2.0 * (vy[i, j + 1, k] - vy[i, j, k]) / (ymin[j + 1] - ymin[j]) - div_v)
                    self.tauzz[i, j, k] = viscosity * rho[i, j, k] * (2.0 * (vz[i, j, k + 1] - vz[i, j, k]) / (ymed[j] * (zmin[k + 1] - zmin[k])) - div_v)
                    self.tauzz[i, j, k] += viscosity * rho[i, j, k] * (vy[i, j, k] + vy[i, j + 1, k]) / ymed[j]

                    rho4 = 0.25 * (rho[i, j, k] + rho[i, j, k - 1] + rho[im, j, k] + rho[im, j, k - 1])
                    self.tauxz[i, j, k] = viscosityzm * rho4 * (
                        (vx[i, j, k] / np.sin(zmed[k]) - vx[i, j, k - 1] / np.sin(zmed[k - 1])) * np.sin(zmin[k]) / (ymed[j] * (zmed[k] - zmed[k - 1]))
                        + (vz[i, j, k] - vz[im, j, k]) / dx[i] / (np.sin(zmin[k]) * ymed[j])
                    )

                    rho4 = 0.25 * (rho[i, j, k] + rho[im, j, k] + rho[i, j - 1, k] + rho[im, j - 1, k])
                    self.tauyx[i, j, k] = viscositym * rho4 * (
                        (vy[i, j, k] - vy[im, j, k]) / dx[i] / (ymin[j] * np.sin(zmed[k]))
                        + (vx[i, j, k] - vx[i, j - 1, k]) / (ymed[j] - ymed[j - 1])
                        - 0.5 * (vx[i, j, k] + vx[i, j - 1, k]) / ymin[j]
                    )

                    rho4 = 0.25 * (rho[i, j, k] + rho[i, j - 1, k] + rho[i, j, k - 1] + rho[i, j - 1, k - 1])
                    self.tauzy[i, j, k] = viscosityzmym * rho4 * (
                        (vz[i, j, k] - vz[i, j - 1, k]) / (ymed[j] - ymed[j - 1])
                        - 0.5 * (vz[i, j, k] + vz[i, j - 1, k]) / ymin[j]
                        + (vy[i, j, k] - vy[i, j, k - 1]) / (ymin[j] * (zmed[k] - zmed[k - 1]))
                    )

    def _compute_spherical_torch(self, rho, vx, vy, vz, energy):
        """PyTorch implementation of visctensor_sph.c."""
        device = rho.device
        dtype = rho.dtype
        dx = torch.as_tensor(self.grid.dx, device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.as_tensor(self.grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        ymin = torch.as_tensor(self.grid.ymin, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.as_tensor(self.grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        zmin = torch.as_tensor(self.grid.zmin, device=device, dtype=dtype).view(1, 1, -1)

        j_slice = slice(1, -1)
        k_slice = slice(1, -1)
        vx_xp = torch.roll(vx, -1, dims=0)
        vx_xm = torch.roll(vx, 1, dims=0)
        vy_yp = vy[:, 2:, 1:-1]
        vz_zp = vz[:, 1:-1, 2:]
        rho_cur = rho[:, 1:-1, 1:-1]

        sxi = dx
        sxj = 0.5 * (ymin[:, 1:, :] ** 2 - ymin[:, :-1, :] ** 2)
        syj = ymin[:, :-1, :] ** 2
        szj = sxj
        sxk = zmin[:, :, 1:] - zmin[:, :, :-1]
        syk = torch.cos(zmin[:, :, :-1]) - torch.cos(zmin[:, :, 1:])
        szk = torch.sin(zmin[:, :, :-1])
        invvj = 3.0 / (ymin[:, 1:, :] ** 3 - ymin[:, :-1, :] ** 3)

        surfx = sxj[:, 1:-1, :] * sxk[:, :, 1:-1]
        surfy = syj[:, 1:-1, :] * syk[:, :, 1:-1] * sxi
        surfy_p = syj[:, 2:, :] * syk[:, :, 1:-1] * sxi
        surfz = szj[:, 1:-1, :] * szk[:, :, 1:-1] * sxi
        surfz_p = szj[:, 1:-1, :] * szk[:, :, 2:] * sxi
        invvol = invvj[:, 1:-1, :] / (syk[:, :, 1:-1] * sxi)

        div_v = (vx_xp[:, 1:-1, 1:-1] - vx[:, 1:-1, 1:-1]) * surfx
        div_v = div_v + vy_yp * surfy_p - vy[:, 1:-1, 1:-1] * surfy
        div_v = div_v + vz_zp * surfz_p - vz[:, 1:-1, 1:-1] * surfz
        div_v = div_v * (2.0 / 3.0) * invvol

        ymed_cur = ymed[:, 1:-1, :]
        ymed_prev = ymed[:, :-2, :]
        ymin_face = ymin[:, 1:-2, :]
        zmed_cur = zmed[:, :, 1:-1]
        zmed_prev = zmed[:, :, :-2]
        zmin_face = zmin[:, :, 1:-2]
        inv_diff_x = 1.0 / dx

        if self.alpha > 0.0 and energy is not None:
            e = energy
            if not self.params.get('ADIABATIC', False):
                viscosity = self.alpha * e[:, 1:-1, 1:-1] * e[:, 1:-1, 1:-1] * torch.sqrt(ymed_cur ** 3 / (self.g * self.mstar))
                e4 = e[:, 1:-1, 1:-1] + torch.roll(e, 1, 0)[:, 1:-1, 1:-1] + e[:, :-2, 1:-1] + torch.roll(e, 1, 0)[:, :-2, 1:-1]
                viscositym = self.alpha * 0.0625 * e4 * e4 * torch.sqrt(ymin_face ** 3 / (self.g * self.mstar))
                e4 = e[:, 1:-1, 1:-1] + e[:, 1:-1, :-2] + torch.roll(e, 1, 0)[:, 1:-1, 1:-1] + torch.roll(e, 1, 0)[:, 1:-1, :-2]
                viscosityzm = self.alpha * 0.0625 * e4 * e4 * torch.sqrt(ymed_cur ** 3 / (self.g * self.mstar))
                e4 = e[:, 1:-1, 1:-1] + e[:, :-2, 1:-1] + e[:, 1:-1, :-2] + e[:, :-2, :-2]
                viscosityzmym = self.alpha * 0.0625 * e4 * e4 * torch.sqrt(ymin_face ** 3 / (self.g * self.mstar))
            else:
                pref = self.alpha * self.gamma * (self.gamma - 1.0)
                viscosity = pref * e[:, 1:-1, 1:-1] / rho_cur * torch.sqrt(ymed_cur ** 3 / (self.g * self.mstar))
                viscositym = pref * (
                    e[:, 1:-1, 1:-1] + torch.roll(e, 1, 0)[:, 1:-1, 1:-1] + e[:, :-2, 1:-1] + torch.roll(e, 1, 0)[:, :-2, 1:-1]
                ) / (
                    rho_cur + torch.roll(rho, 1, 0)[:, 1:-1, 1:-1] + rho[:, :-2, 1:-1] + torch.roll(rho, 1, 0)[:, :-2, 1:-1]
                ) * torch.sqrt(ymin_face ** 3 / (self.g * self.mstar))
                viscosityzm = pref * (
                    e[:, 1:-1, 1:-1] + e[:, 1:-1, :-2] + torch.roll(e, 1, 0)[:, 1:-1, 1:-1] + torch.roll(e, 1, 0)[:, 1:-1, :-2]
                ) / (
                    rho_cur + rho[:, 1:-1, :-2] + torch.roll(rho, 1, 0)[:, 1:-1, 1:-1] + torch.roll(rho, 1, 0)[:, 1:-1, :-2]
                ) * torch.sqrt(ymed_cur ** 3 / (self.g * self.mstar))
                viscosityzmym = pref * (
                    e[:, 1:-1, 1:-1] + e[:, :-2, 1:-1] + e[:, 1:-1, :-2] + e[:, :-2, :-2]
                ) / (
                    rho_cur + rho[:, :-2, 1:-1] + rho[:, 1:-1, :-2] + rho[:, :-2, :-2]
                ) * torch.sqrt(ymin_face ** 3 / (self.g * self.mstar))
        else:
            viscosity = viscositym = viscosityzm = viscosityzmym = torch.full_like(rho_cur, self.nu)

        self.tauxx[:, j_slice, k_slice] = viscosity * rho_cur * (
            2.0 * (vx_xp[:, 1:-1, 1:-1] - vx[:, 1:-1, 1:-1]) / (dx * ymed_cur * torch.sin(zmed_cur)) - div_v
        )
        self.tauxx[:, j_slice, k_slice] += viscosity * rho_cur * (vy[:, 2:, 1:-1] + vy[:, 1:-1, 1:-1]) / ymed_cur
        self.tauxx[:, j_slice, k_slice] += viscosity * rho_cur * (vz[:, 1:-1, 2:] + vz[:, 1:-1, 1:-1]) * torch.cos(zmed_cur) / (torch.sin(zmed_cur) * ymed_cur)

        self.tauyy[:, j_slice, k_slice] = viscosity * rho_cur * (
            2.0 * (vy[:, 2:, 1:-1] - vy[:, 1:-1, 1:-1]) / (ymin[:, 2:-1, :] - ymin[:, 1:-2, :]) - div_v
        )
        self.tauzz[:, j_slice, k_slice] = viscosity * rho_cur * (
            2.0 * (vz[:, 1:-1, 2:] - vz[:, 1:-1, 1:-1]) / (ymed_cur * (zmin[:, :, 2:-1] - zmin[:, :, 1:-2])) - div_v
        )
        self.tauzz[:, j_slice, k_slice] += viscosity * rho_cur * (vy[:, 1:-1, 1:-1] + vy[:, 2:, 1:-1]) / ymed_cur

        rho4 = 0.25 * (rho_cur + rho[:, 1:-1, :-2] + torch.roll(rho, 1, 0)[:, 1:-1, 1:-1] + torch.roll(rho, 1, 0)[:, 1:-1, :-2])
        self.tauxz[:, j_slice, k_slice] = viscosityzm * rho4 * (
            (vx[:, 1:-1, 1:-1] / torch.sin(zmed_cur) - vx[:, 1:-1, :-2] / torch.sin(zmed_prev)) * torch.sin(zmin_face) / (ymed_cur * (zmed_cur - zmed_prev))
            + (vz[:, 1:-1, 1:-1] - torch.roll(vz, 1, 0)[:, 1:-1, 1:-1]) * inv_diff_x / (torch.sin(zmin_face) * ymed_cur)
        )

        rho4 = 0.25 * (rho_cur + torch.roll(rho, 1, 0)[:, 1:-1, 1:-1] + rho[:, :-2, 1:-1] + torch.roll(rho, 1, 0)[:, :-2, 1:-1])
        self.tauyx[:, j_slice, k_slice] = viscositym * rho4 * (
            (vy[:, 1:-1, 1:-1] - torch.roll(vy, 1, 0)[:, 1:-1, 1:-1]) * inv_diff_x / (ymin_face * torch.sin(zmed_cur))
            + (vx[:, 1:-1, 1:-1] - vx[:, :-2, 1:-1]) / (ymed_cur - ymed_prev)
            - 0.5 * (vx[:, 1:-1, 1:-1] + vx[:, :-2, 1:-1]) / ymin_face
        )

        rho4 = 0.25 * (rho_cur + rho[:, :-2, 1:-1] + rho[:, 1:-1, :-2] + rho[:, :-2, :-2])
        self.tauzy[:, j_slice, k_slice] = viscosityzmym * rho4 * (
            (vz[:, 1:-1, 1:-1] - vz[:, :-2, 1:-1]) / (ymed_cur - ymed_prev)
            - 0.5 * (vz[:, 1:-1, 1:-1] + vz[:, :-2, 1:-1]) / ymin_face
            + (vy[:, 1:-1, 1:-1] - vy[:, 1:-1, :-2]) / (ymin_face * (zmed_cur - zmed_prev))
        )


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
