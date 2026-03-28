"""
Non-ideal MHD module for FARGO3D Python.

Translated from: nimhd_ohmic_diffusion.c, nimhd_ambipolar_diffusion.c,
                 nimhd_hall_effect.c

This module implements non-ideal MHD effects:
- Ohmic diffusion: E = eta_O * J (resistive diffusion)
- Ambipolar diffusion: E = eta_A * (J x B) x B / B^2 (ion-neutral drift)
- Hall effect: E = eta_H * J x B (Hall drift)

These effects are important in protoplanetary disks where the ionization
fraction is low and the magnetic field is only partially coupled to the gas.

References:
- Balbus & Terquem (2001) - Linear analysis of non-ideal MHD
- Lesur et al. (2014) - Non-ideal MHD in protoplanetary disks
"""

import numpy as np
from typing import TYPE_CHECKING, Optional, Tuple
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


class NonIdealMHD:
    """
    Non-ideal MHD effects handler.

    Translated from nimhd_*.c files.

    This class manages:
    - Ohmic diffusion coefficient (eta_O)
    - Ambipolar diffusion coefficient (eta_A)
    - Hall coefficient (eta_H)

    Attributes:
        grid: Grid object
        eta_ohm: Ohmic resistivity field
        eta_ad: Ambipolar diffusion coefficient field
        eta_hall: Hall coefficient field
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize non-ideal MHD.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        nx, ny, nz = grid.nx, grid.ny, grid.nz

        # Get coefficients (can be constants or functions)
        self.eta_ohm_const = params.get('ETAOHM', 0.0)
        self.eta_ad_const = params.get('ETAAD', 0.0)
        self.eta_hall_const = params.get('ETAHALL', 0.0)

        # Initialize coefficient fields
        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.eta_ohm = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.eta_ad = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.eta_hall = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        else:
            self.eta_ohm = np.zeros((nx, ny, nz), dtype=np.float64)
            self.eta_ad = np.zeros((nx, ny, nz), dtype=np.float64)
            self.eta_hall = np.zeros((nx, ny, nz), dtype=np.float64)

        # EMF storage for Hall effect (needs separate storage)
        if self.eta_hall_const > 0:
            if HAS_TORCH and params.get('USE_GPU', False):
                self.emfx_hall = torch.zeros((nx, ny + 1, nz + 1), device=device, dtype=torch.float32)
                self.emfy_hall = torch.zeros((nx + 1, ny, nz + 1), device=device, dtype=torch.float32)
                self.emfz_hall = torch.zeros((nx + 1, ny + 1, nz), device=device, dtype=torch.float32)
            else:
                self.emfx_hall = np.zeros((nx, ny + 1, nz + 1), dtype=np.float64)
                self.emfy_hall = np.zeros((nx + 1, ny, nz + 1), dtype=np.float64)
                self.emfz_hall = np.zeros((nx + 1, ny + 1, nz), dtype=np.float64)

    def compute_coefficients(self, fluid: 'Fluid'):
        """
        Compute non-ideal MHD coefficients.

        Translated from nimhd_*_coeff.c.

        The coefficients can depend on:
        - Density (for collisional coupling)
        - Temperature (for ionization)
        - Magnetic field strength

        Args:
            fluid: Fluid object (for density, temperature info)
        """
        if HAS_TORCH and isinstance(self.eta_ohm, torch.Tensor):
            self.eta_ohm.fill_(self.eta_ohm_const)
            self.eta_ad.fill_(self.eta_ad_const)
            self.eta_hall.fill_(self.eta_hall_const)
        else:
            self.eta_ohm.fill(self.eta_ohm_const)
            self.eta_ad.fill(self.eta_ad_const)
            self.eta_hall.fill(self.eta_hall_const)

    def compute_ohmic_emf(
        self,
        bx, by, bz,
        emfx, emfy, emfz,
        grid: 'Grid',
    ):
        """
        Compute EMF from Ohmic diffusion.

        Translated from nimhd_ohmic_diffusion.c.

        Ohmic diffusion adds to EMF:
        E_ohm = eta_O * J = eta_O * curl(B)

        For each EMF component:
        Emf_x += eta_O * (dBz/dy - dBy/dz)
        Emf_y += eta_O * (dBx/dz - dBz/dx)
        Emf_z += eta_O * (dBy/dx - dBx/dy)

        Args:
            bx, by, bz: Magnetic field components
            emfx, emfy, emfz: EMF components (modified in place)
            grid: Grid object
        """
        if self.eta_ohm_const <= 0:
            return

        if HAS_TORCH and isinstance(bx, torch.Tensor):
            self._compute_ohmic_emf_torch(bx, by, bz, emfx, emfy, emfz, grid)
        else:
            self._compute_ohmic_emf_numpy(bx, by, bz, emfx, emfy, emfz, grid)

    def _compute_ohmic_emf_numpy(self, bx, by, bz, emfx, emfy, emfz, grid):
        """NumPy implementation of Ohmic EMF."""
        eta = self.eta_ohm
        nx, ny, nz = grid.nx, grid.ny, grid.nz

        # Get cell sizes
        dx = grid.dx if hasattr(grid, 'dx') else np.ones(nx)
        dy = grid.dy if hasattr(grid, 'dy') else np.ones(ny)
        dz = grid.dz if hasattr(grid, 'dz') else np.ones(nz)

        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    # Current density: J = curl(B)
                    # At cell edges where EMF is defined

                    # EMF_x at (i, j+1/2, k+1/2): Jx averaged
                    if j < ny and k < nz:
                        dby_dz = (by[i, j, k] - by[i, j, k-1]) / dz[k-1] if k > 0 else 0
                        dbz_dy = (bz[i, j, k] - bz[i, j-1, k]) / dy[j-1] if j > 0 else 0
                        emfx[i, j, k] += eta[i, j, k] * (dbz_dy - dby_dz)

                    # EMF_y at (i+1/2, j, k+1/2): Jy averaged
                    if i < nx and k < nz:
                        dbz_dx = (bz[i, j, k] - bz[i-1, j, k]) / dx[i-1] if i > 0 else 0
                        dbx_dz = (bx[i, j, k] - bx[i, j, k-1]) / dz[k-1] if k > 0 else 0
                        emfy[i, j, k] += eta[i, j, k] * (dbx_dz - dbz_dx)

                    # EMF_z at (i+1/2, j+1/2, k): Jz averaged
                    if i < nx and j < ny:
                        dbx_dy = (bx[i, j, k] - bx[i, j-1, k]) / dy[j-1] if j > 0 else 0
                        dby_dx = (by[i, j, k] - by[i-1, j, k]) / dx[i-1] if i > 0 else 0
                        emfz[i, j, k] += eta[i, j, k] * (dby_dx - dbx_dy)

    def _compute_ohmic_emf_torch(self, bx, by, bz, emfx, emfy, emfz, grid):
        """PyTorch implementation of Ohmic EMF."""
        eta = self.eta_ohm
        device = eta.device
        dtype = eta.dtype

        # Create cell size tensors
        dx = torch.tensor(grid.dx, device=device, dtype=dtype).view(-1, 1, 1)
        dy = torch.tensor(grid.dy, device=device, dtype=dtype).view(1, -1, 1)
        dz = torch.tensor(grid.dz, device=device, dtype=dtype).view(1, 1, -1)

        # Current density components (simplified)
        # Jx = dBz/dy - dBy/dz
        dbz_dy = (torch.roll(bz, -1, dims=1) - torch.roll(bz, 1, dims=1)) / (2.0 * dy)
        dby_dz = (torch.roll(by, -1, dims=2) - torch.roll(by, 1, dims=2)) / (2.0 * dz)
        jx = dbz_dy - dby_dz

        # Jy = dBx/dz - dBz/dx
        dbx_dz = (torch.roll(bx, -1, dims=2) - torch.roll(bx, 1, dims=2)) / (2.0 * dz)
        dbz_dx = (torch.roll(bz, -1, dims=0) - torch.roll(bz, 1, dims=0)) / (2.0 * dx)
        jy = dbx_dz - dbz_dx

        # Jz = dBy/dx - dBx/dy
        dby_dx = (torch.roll(by, -1, dims=0) - torch.roll(by, 1, dims=0)) / (2.0 * dx)
        dbx_dy = (torch.roll(bx, -1, dims=1) - torch.roll(bx, 1, dims=1)) / (2.0 * dy)
        jz = dby_dx - dbx_dy

        # Add to EMF
        emfx += eta * jx
        emfy += eta * jy
        emfz += eta * jz

    def compute_ambipolar_emf(
        self,
        bx, by, bz,
        jx, jy, jz,
        emfx, emfy, emfz,
        grid: 'Grid',
    ):
        """
        Compute EMF from ambipolar diffusion.

        Translated from nimhd_ambipolar_diffusion.c.

        Ambipolar diffusion adds to EMF:
        E_AD = eta_A * (J x B) x B / B^2

        This is perpendicular to both J and B, and represents
        the drift of magnetic field lines relative to the neutral gas.

        Args:
            bx, by, bz: Magnetic field components
            jx, jy, jz: Current density components
            emfx, emfy, emfz: EMF components (modified in place)
            grid: Grid object
        """
        if self.eta_ad_const <= 0:
            return

        if HAS_TORCH and isinstance(bx, torch.Tensor):
            self._compute_ambipolar_emf_torch(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid)
        else:
            self._compute_ambipolar_emf_numpy(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid)

    def _compute_ambipolar_emf_numpy(self, bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid):
        """NumPy implementation of ambipolar EMF."""
        eta = self.eta_ad
        nx, ny, nz = grid.nx, grid.ny, grid.nz

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # B^2
                    b2 = bx[i, j, k]**2 + by[i, j, k]**2 + bz[i, j, k]**2
                    if b2 < 1e-30:
                        continue

                    # J x B
                    jxb_x = jy[i, j, k] * bz[i, j, k] - jz[i, j, k] * by[i, j, k]
                    jxb_y = jz[i, j, k] * bx[i, j, k] - jx[i, j, k] * bz[i, j, k]
                    jxb_z = jx[i, j, k] * by[i, j, k] - jy[i, j, k] * bx[i, j, k]

                    # (J x B) x B
                    jxbxb_x = jxb_y * bz[i, j, k] - jxb_z * by[i, j, k]
                    jxbxb_y = jxb_z * bx[i, j, k] - jxb_x * bz[i, j, k]
                    jxbxb_z = jxb_x * by[i, j, k] - jxb_y * bx[i, j, k]

                    # Add to EMF
                    emfx[i, j, k] += eta[i, j, k] * jxbxb_x / b2
                    emfy[i, j, k] += eta[i, j, k] * jxbxb_y / b2
                    emfz[i, j, k] += eta[i, j, k] * jxbxb_z / b2

    def _compute_ambipolar_emf_torch(self, bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid):
        """PyTorch implementation of ambipolar EMF."""
        eta = self.eta_ad

        # B^2
        b2 = bx**2 + by**2 + bz**2
        b2 = torch.clamp(b2, min=1e-30)

        # J x B
        jxb_x = jy * bz - jz * by
        jxb_y = jz * bx - jx * bz
        jxb_z = jx * by - jy * bx

        # (J x B) x B
        jxbxb_x = jxb_y * bz - jxb_z * by
        jxbxb_y = jxb_z * bx - jxb_x * bz
        jxbxb_z = jxb_x * by - jxb_y * bx

        # Add to EMF
        emfx += eta * jxbxb_x / b2
        emfy += eta * jxbxb_y / b2
        emfz += eta * jxbxb_z / b2

    def compute_hall_emf(
        self,
        bx, by, bz,
        jx, jy, jz,
        emfx, emfy, emfz,
        grid: 'Grid',
        dt: float,
    ):
        """
        Compute EMF from Hall effect.

        Translated from nimhd_hall_effect.c.

        Hall effect adds to EMF:
        E_H = eta_H * (J x B)

        This is distinct from Ohmic and ambipolar diffusion in that
        it does not lead to dissipation but can cause whistler waves.

        Note: Hall effect requires a more complex time integration
        due to its dispersive nature.

        Args:
            bx, by, bz: Magnetic field components
            jx, jy, jz: Current density components
            emfx, emfy, emfz: EMF components (modified in place)
            grid: Grid object
            dt: Time step
        """
        if self.eta_hall_const <= 0:
            return

        if HAS_TORCH and isinstance(bx, torch.Tensor):
            self._compute_hall_emf_torch(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid, dt)
        else:
            self._compute_hall_emf_numpy(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid, dt)

    def _compute_hall_emf_numpy(self, bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid, dt):
        """NumPy implementation of Hall EMF."""
        eta = self.eta_hall
        nx, ny, nz = grid.nx, grid.ny, grid.nz

        # Reset Hall EMF storage
        self.emfx_hall.fill(0)
        self.emfy_hall.fill(0)
        self.emfz_hall.fill(0)

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # J x B
                    jxb_x = jy[i, j, k] * bz[i, j, k] - jz[i, j, k] * by[i, j, k]
                    jxb_y = jz[i, j, k] * bx[i, j, k] - jx[i, j, k] * bz[i, j, k]
                    jxb_z = jx[i, j, k] * by[i, j, k] - jy[i, j, k] * bx[i, j, k]

                    # Store in Hall EMF
                    self.emfx_hall[i, j, k] = eta[i, j, k] * jxb_x
                    self.emfy_hall[i, j, k] = eta[i, j, k] * jxb_y
                    self.emfz_hall[i, j, k] = eta[i, j, k] * jxb_z

        # Add to main EMF
        emfx += self.emfx_hall
        emfy += self.emfy_hall
        emfz += self.emfz_hall

    def _compute_hall_emf_torch(self, bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid, dt):
        """PyTorch implementation of Hall EMF."""
        eta = self.eta_hall

        # J x B
        jxb_x = jy * bz - jz * by
        jxb_y = jz * bx - jx * bz
        jxb_z = jx * by - jy * bx

        # Add to EMF
        emfx += eta * jxb_x
        emfy += eta * jxb_y
        emfz += eta * jxb_z


def apply_non_ideal_mhd(
    bx, by, bz,
    jx, jy, jz,
    emfx, emfy, emfz,
    grid: 'Grid',
    params: dict,
    dt: float,
    non_ideal: Optional[NonIdealMHD] = None,
):
    """
    Apply all non-ideal MHD effects to EMF.

    Args:
        bx, by, bz: Magnetic field components
        jx, jy, jz: Current density components
        emfx, emfy, emfz: EMF components (modified in place)
        grid: Grid object
        params: Simulation parameters
        dt: Time step
        non_ideal: Optional pre-initialized NonIdealMHD object

    Returns:
        NonIdealMHD object used
    """
    if non_ideal is None:
        non_ideal = NonIdealMHD(grid, params)

    # Apply each effect
    non_ideal.compute_ohmic_emf(bx, by, bz, emfx, emfy, emfz, grid)
    non_ideal.compute_ambipolar_emf(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid)
    non_ideal.compute_hall_emf(bx, by, bz, jx, jy, jz, emfx, emfy, emfz, grid, dt)

    return non_ideal


def ohmic_diffusion_gpu(
    bx, by, bz,
    emfx, emfy, emfz,
    eta,
    dx, dy, dz
):
    """
    PyTorch vectorized Ohmic diffusion EMF for GPU.

    Uses torch.vstack for efficient gradient stacking.

    J = curl(B), so:
    Jx = dBz/dy - dBy/dz
    Jy = dBx/dz - dBz/dx
    Jz = dBy/dx - dBx/dy
    """
    device = bx.device
    dtype = bx.dtype

    # Create cell size tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

    # Compute gradients using torch.roll (central differences)
    # dBz/dy
    dbz_dy = (torch.roll(bz, -1, dims=1) - torch.roll(bz, 1, dims=1)) / (2.0 * dy_t)
    # dBy/dz
    dby_dz = (torch.roll(by, -1, dims=2) - torch.roll(by, 1, dims=2)) / (2.0 * dz_t)
    # dBx/dz
    dbx_dz = (torch.roll(bx, -1, dims=2) - torch.roll(bx, 1, dims=2)) / (2.0 * dz_t)
    # dBz/dx
    dbz_dx = (torch.roll(bz, -1, dims=0) - torch.roll(bz, 1, dims=0)) / (2.0 * dx_t)
    # dBx/dy
    dbx_dy = (torch.roll(bx, -1, dims=1) - torch.roll(bx, 1, dims=1)) / (2.0 * dy_t)
    # dBy/dx
    dby_dx = (torch.roll(by, -1, dims=0) - torch.roll(by, 1, dims=0)) / (2.0 * dx_t)

    # Stack gradients and compute current density
    # Jx = dBz/dy - dBy/dz
    jx = dbz_dy - dby_dz
    # Jy = dBx/dz - dBz/dx
    jy = dbx_dz - dbz_dx
    # Jz = dBy/dx - dBx/dy
    jz = dby_dx - dbx_dy

    # Add to EMF: E = eta * J
    emfx.add_(eta * jx)
    emfy.add_(eta * jy)
    emfz.add_(eta * jz)


@jit(nopython=True, parallel=True)
def ohmic_diffusion_kernel(
    bx, by, bz,
    emfx, emfy, emfz,
    eta,
    dx, dy, dz,
    nx, ny, nz
):
    """
    JIT-compiled kernel for Ohmic diffusion EMF (CPU fallback).
    """
    for i in prange(1, nx - 1):
        for j in prange(1, ny - 1):
            for k in prange(1, nz - 1):
                # Current density
                dby_dz = (by[i, j, k] - by[i, j, k-1]) / dz[k-1]
                dbz_dy = (bz[i, j, k] - bz[i, j-1, k]) / dy[j-1]
                jx = dbz_dy - dby_dz

                dbz_dx = (bz[i, j, k] - bz[i-1, j, k]) / dx[i-1]
                dbx_dz = (bx[i, j, k] - bx[i, j, k-1]) / dz[k-1]
                jy = dbx_dz - dbz_dx

                dbx_dy = (bx[i, j, k] - bx[i, j-1, k]) / dy[j-1]
                dby_dx = (by[i, j, k] - by[i-1, j, k]) / dx[i-1]
                jz = dby_dx - dbx_dy

                # Add to EMF
                emfx[i, j, k] += eta[i, j, k] * jx
                emfy[i, j, k] += eta[i, j, k] * jy
                emfz[i, j, k] += eta[i, j, k] * jz