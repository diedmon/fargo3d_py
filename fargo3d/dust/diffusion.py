"""
Dust diffusion module for FARGO3D Python.

Translated from: dust_diffusion_main.c, dust_diffusion_core.c, dust_diffusion_coefficients.c

This module handles turbulent diffusion of dust particles in protoplanetary disks.

All operations use PyTorch for GPU acceleration.
"""

import numpy as np
from typing import List, TYPE_CHECKING

# Import GPU utilities
from ..gpu_utils import (
    HAS_TORCH,
    ensure_tensor,
    ensure_numpy,
    gpu_roll,
    gpu_zeros_like,
)

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid


class DustDiffusion:
    """
    Class for handling dust diffusion.
    
    Translated from dust_diffusion_main.c.
    
    Dust particles diffuse due to turbulent motions in the gas.
    The diffusion coefficient depends on the Stokes number and
    the gas turbulent viscosity.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize dust diffusion.
        
        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params
        
        # Diffusion coefficients
        self.alpha = params.get('ALPHAVISCOSITY', 0.01)
        self.stokes_number = params.get('STOKESNUMBER', 0.01)
        
        # Storage for diffusion coefficients
        if HAS_TORCH:
            self.diff_coeff_x = torch.zeros((grid.nx, grid.ny, grid.nz))
            self.diff_coeff_y = torch.zeros((grid.nx, grid.ny, grid.nz))
            self.diff_coeff_z = torch.zeros((grid.nx, grid.ny, grid.nz))
        else:
            self.diff_coeff_x = np.zeros((grid.nx, grid.ny, grid.nz))
            self.diff_coeff_y = np.zeros((grid.nx, grid.ny, grid.nz))
            self.diff_coeff_z = np.zeros((grid.nx, grid.ny, grid.nz))
    
    def compute_coefficients(
        self,
        gas_fluid: 'Fluid',
        dust_fluid: 'Fluid',
    ):
        """
        Compute diffusion coefficients.
        
        Translated from dust_diffusion_coefficients.c.
        
        The diffusion coefficient for dust is:
        D_d = nu_turb / (1 + St^2)
        
        where nu_turb = alpha * cs * H is the turbulent viscosity
        and St is the Stokes number.
        
        Args:
            gas_fluid: Gas fluid
            dust_fluid: Dust fluid
        """
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        
        # Get gas properties
        rho_gas = ensure_tensor(gas_fluid.density.data)
        
        # Compute sound speed (isothermal)
        cs = self.params.get('CS', 1.0)
        aspect_ratio = self.params.get('ASPECTRATIO', 0.05)
        
        if HAS_TORCH and isinstance(rho_gas, torch.Tensor):
            _compute_diffusion_coefficients_torch(
                self.diff_coeff_x, self.diff_coeff_y, self.diff_coeff_z,
                self.alpha, self.stokes_number, cs, aspect_ratio,
                self.grid.ymed, nx, ny, nz
            )
        else:
            _compute_diffusion_coefficients_numpy(
                self.diff_coeff_x, self.diff_coeff_y, self.diff_coeff_z,
                self.alpha, self.stokes_number, cs, aspect_ratio,
                self.grid.ymed, nx, ny, nz
            )
    
    def step(
        self,
        dust_fluid: 'Fluid',
        gas_fluid: 'Fluid',
        dt: float,
    ):
        """
        Perform one diffusion step.
        
        Translated from dust_diffusion_main.c.
        
        Args:
            dust_fluid: Dust fluid
            gas_fluid: Gas fluid
            dt: Time step
        """
        # Compute diffusion coefficients
        self.compute_coefficients(gas_fluid, dust_fluid)
        
        # Apply diffusion
        self._diffuse_dust(dust_fluid, dt)
    
    def _diffuse_dust(self, dust_fluid: 'Fluid', dt: float):
        """Apply diffusion to dust density."""
        density = ensure_tensor(dust_fluid.density.data)
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        
        dx = self.grid.dx
        
        if HAS_TORCH and isinstance(density, torch.Tensor):
            _diffuse_dust_torch(density, self.diff_coeff_x, dx, dt, nx, ny, nz)
        else:
            _diffuse_dust_numpy(density, self.diff_coeff_x, dx, dt, nx, ny, nz)


def _compute_diffusion_coefficients_torch(
    diff_coeff_x, diff_coeff_y, diff_coeff_z,
    alpha, stokes, cs, aspect_ratio,
    ymed, nx, ny, nz
):
    """
    PyTorch/GPU implementation of diffusion coefficient computation.
    """
    device = diff_coeff_x.device
    dtype = diff_coeff_x.dtype
    
    # Create ymed tensor
    ymed_t = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)
    
    # Compute scale height H = aspect_ratio * r
    H = aspect_ratio * ymed_t
    
    # Compute turbulent viscosity nu_turb = alpha * cs * H
    nu_turb = alpha * cs * H
    
    # Compute diffusion coefficient D = nu_turb / (1 + St^2)
    diff_coeff = nu_turb / (1.0 + stokes * stokes)
    
    # Broadcast to full array
    diff_coeff_x.copy_(diff_coeff.expand(nx, ny, nz))
    diff_coeff_y.copy_(diff_coeff.expand(nx, ny, nz))
    diff_coeff_z.copy_(diff_coeff.expand(nx, ny, nz))


def _compute_diffusion_coefficients_numpy(
    diff_coeff_x, diff_coeff_y, diff_coeff_z,
    alpha, stokes, cs, aspect_ratio,
    ymed, nx, ny, nz
):
    """
    NumPy implementation of diffusion coefficient computation.
    """
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                r = ymed[j]
                H = aspect_ratio * r
                nu_turb = alpha * cs * H
                diff_coeff_x[i, j, k] = nu_turb / (1.0 + stokes * stokes)
                diff_coeff_y[i, j, k] = nu_turb / (1.0 + stokes * stokes)
                diff_coeff_z[i, j, k] = nu_turb / (1.0 + stokes * stokes)


def _diffuse_dust_torch(density, diff_coeff, dx, dt, nx, ny, nz):
    """
    PyTorch/GPU implementation of dust diffusion.
    
    Uses explicit diffusion scheme:
    d(rho)/dt = div(D * grad(rho))
    
    In 1D (X direction):
    d(rho)/dt = D * (d^2 rho / dx^2)
    
    Using finite differences:
    rho_new = rho + dt * D * (rho[i+1] - 2*rho[i] + rho[i-1]) / dx^2
    """
    device = density.device
    dtype = density.dtype
    
    # Create dx tensor
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    
    # Roll for periodic boundaries
    density_roll_plus = torch.roll(density, -1, dims=0)  # i+1
    density_roll_minus = torch.roll(density, 1, dims=0)  # i-1
    
    # Compute second derivative: (rho[i+1] - 2*rho[i] + rho[i-1]) / dx^2
    d2rho_dx2 = (density_roll_plus - 2.0 * density + density_roll_minus) / (dx_t * dx_t)
    
    # Update density
    density.copy_(density + dt * diff_coeff * d2rho_dx2)


def _diffuse_dust_numpy(density, diff_coeff, dx, dt, nx, ny, nz):
    """
    NumPy implementation of dust diffusion.
    """
    density_new = density.copy()
    
    for i in range(nx):
        ip = (i + 1) % nx
        im = (i - 1) % nx
        
        for j in range(ny):
            for k in range(nz):
                dxi = dx[i]
                D = diff_coeff[i, j, k]
                
                flux_right = -D * (density[ip, j, k] - density[i, j, k]) / dxi
                flux_left = -D * (density[i, j, k] - density[im, j, k]) / dxi
                
                density_new[i, j, k] = density[i, j, k] - dt / dxi * (flux_right - flux_left)
    
    np.copyto(density, density_new)


def dust_diffusion_step(
    dust_fluid: 'Fluid',
    gas_fluid: 'Fluid',
    grid: 'Grid',
    params: dict,
    dt: float,
):
    """
    Perform one dust diffusion step.
    
    Args:
        dust_fluid: Dust fluid
        gas_fluid: Gas fluid
        grid: Grid object
        params: Simulation parameters
        dt: Time step
    """
    diffusion = DustDiffusion(grid, params)
    diffusion.step(dust_fluid, gas_fluid, dt)


def compute_dust_diffusion_coefficient(
    alpha: float,
    stokes: float,
    cs: float,
    aspect_ratio: float,
    r: float,
) -> float:
    """
    Compute dust diffusion coefficient at a given radius.
    
    Args:
        alpha: Turbulent viscosity parameter
        stokes: Stokes number
        cs: Sound speed
        aspect_ratio: Disk aspect ratio H/r
        r: Radius
    
    Returns:
        Diffusion coefficient D_d
    """
    H = aspect_ratio * r
    nu_turb = alpha * cs * H
    D_d = nu_turb / (1.0 + stokes * stokes)
    return D_d