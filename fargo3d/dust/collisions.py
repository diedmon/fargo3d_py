"""
Dust collisions module for FARGO3D Python.

Translated from: collisions.c, colrate.c

This module handles dust-gas drag and dust-dust collisions.

All operations use PyTorch for GPU acceleration.
"""

import numpy as np
from typing import List, TYPE_CHECKING

# Import GPU utilities
from ..gpu_utils import (
    HAS_TORCH,
    ensure_tensor,
    ensure_numpy,
    gpu_zeros_like,
)

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid


class DustCollisions:
    """
    Class for handling dust-gas drag interactions.
    
    Translated from collisions.c.
    
    Dust particles experience drag from the gas, which couples
    the dust and gas momentum equations.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize dust collisions.
        
        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params
        
        # Drag parameters
        self.stokes_number = params.get('STOKESNUMBER', 0.01)
        self.dust_to_gas = params.get('DUSTTOGAS', 0.01)
    
    def compute_drag(
        self,
        gas_fluid: 'Fluid',
        dust_fluids: List['Fluid'],
        dt: float,
    ):
        """
        Compute drag force between gas and dust.
        
        Translated from collisions.c.
        
        The drag force is:
        F_drag = -rho_d * (v_d - v_g) / t_s
        
        where t_s is the stopping time.
        
        Args:
            gas_fluid: Gas fluid
            dust_fluids: List of dust fluids
            dt: Time step
        """
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        
        # Get gas velocities and density as tensors
        vx_gas = ensure_tensor(gas_fluid.vx.data)
        vy_gas = ensure_tensor(gas_fluid.vy.data)
        vz_gas = ensure_tensor(gas_fluid.vz.data)
        rho_gas = ensure_tensor(gas_fluid.density.data)
        
        # Stopping time
        omega_k = 1.0  # In code units
        t_s = self.stokes_number / omega_k
        
        if HAS_TORCH and isinstance(vx_gas, torch.Tensor):
            _compute_drag_torch(
                vx_gas, vy_gas, vz_gas, rho_gas,
                dust_fluids, t_s, dt, nx, ny, nz
            )
        else:
            _compute_drag_numpy(
                vx_gas, vy_gas, vz_gas, rho_gas,
                dust_fluids, t_s, dt, nx, ny, nz
            )


def _compute_drag_torch(
    vx_gas, vy_gas, vz_gas, rho_gas,
    dust_fluids, t_s, dt, nx, ny, nz
):
    """
    PyTorch/GPU implementation of drag computation.
    
    The drag acceleration is:
    a_d = -(v_d - v_g) / t_s
    
    The back-reaction on gas is:
    a_g = -rho_d / rho_g * a_d
    """
    if t_s <= 0:
        return
    
    # Compute total dust density for back-reaction
    rho_dust_total = torch.zeros_like(rho_gas)
    for dust_fluid in dust_fluids:
        rho_dust = ensure_tensor(dust_fluid.density.data)
        rho_dust_total += rho_dust
    
    # Process each dust fluid
    for dust_fluid in dust_fluids:
        vx_dust = ensure_tensor(dust_fluid.vx.data)
        vy_dust = ensure_tensor(dust_fluid.vy.data)
        vz_dust = ensure_tensor(dust_fluid.vz.data)
        rho_dust = ensure_tensor(dust_fluid.density.data)
        
        # Relative velocity
        dvx = vx_dust - vx_gas
        dvy = vy_dust - vy_gas
        dvz = vz_dust - vz_gas
        
        # Drag acceleration on dust
        ax = -dvx / t_s
        ay = -dvy / t_s
        az = -dvz / t_s
        
        # Update dust velocity
        vx_dust += dt * ax
        vy_dust += dt * ay
        vz_dust += dt * az
        
        # Back-reaction on gas (weighted by dust-to-gas ratio)
        factor = rho_dust / (rho_gas + 1e-30)
        vx_gas -= dt * ax * factor
        vy_gas -= dt * ay * factor
        vz_gas -= dt * az * factor


def _compute_drag_numpy(
    vx_gas, vy_gas, vz_gas, rho_gas,
    dust_fluids, t_s, dt, nx, ny, nz
):
    """
    NumPy implementation of drag computation.
    """
    if t_s <= 0:
        return
    
    for dust_fluid in dust_fluids:
        vx_dust = dust_fluid.vx.data
        vy_dust = dust_fluid.vy.data
        vz_dust = dust_fluid.vz.data
        rho_dust = dust_fluid.density.data
        
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # Relative velocity
                    dvx = vx_dust[i, j, k] - vx_gas[i, j, k]
                    dvy = vy_dust[i, j, k] - vy_gas[i, j, k]
                    dvz = vz_dust[i, j, k] - vz_gas[i, j, k]
                    
                    # Drag acceleration
                    ax = -dvx / t_s
                    ay = -dvy / t_s
                    az = -dvz / t_s
                    
                    # Update dust velocity
                    vx_dust[i, j, k] += dt * ax
                    vy_dust[i, j, k] += dt * ay
                    vz_dust[i, j, k] += dt * az
                    
                    # Back-reaction on gas
                    factor = rho_dust[i, j, k] / (rho_gas[i, j, k] + 1e-30)
                    vx_gas[i, j, k] -= dt * ax * factor
                    vy_gas[i, j, k] -= dt * ay * factor
                    vz_gas[i, j, k] -= dt * az * factor


def compute_collisions(
    gas_fluid: 'Fluid',
    dust_fluids: List['Fluid'],
    grid: 'Grid',
    params: dict,
    dt: float,
):
    """
    Compute dust-gas drag interactions.
    
    Args:
        gas_fluid: Gas fluid
        dust_fluids: List of dust fluids
        grid: Grid object
        params: Simulation parameters
        dt: Time step
    """
    collisions = DustCollisions(grid, params)
    collisions.compute_drag(gas_fluid, dust_fluids, dt)


def compute_stopping_time(
    stokes_number: float,
    omega_k: float = 1.0,
) -> float:
    """
    Compute stopping time from Stokes number.
    
    t_s = St / Omega_K
    
    Args:
        stokes_number: Stokes number
        omega_k: Keplerian angular velocity
    
    Returns:
        Stopping time
    """
    return stokes_number / omega_k


def compute_drag_coefficient(
    rho_gas: float,
    rho_dust: float,
    t_s: float,
) -> float:
    """
    Compute drag coefficient.
    
    K = rho_d * rho_g / t_s
    
    Args:
        rho_gas: Gas density
        rho_dust: Dust density
        t_s: Stopping time
    
    Returns:
        Drag coefficient
    """
    return rho_dust * rho_gas / t_s


def implicit_drag_step(
    vx_gas, vy_gas, vz_gas, rho_gas,
    vx_dust, vy_dust, vz_dust, rho_dust,
    t_s, dt
):
    """
    Perform implicit drag step for better stability.
    
    For large Stokes numbers, explicit drag can be unstable.
    The implicit solution is:
    
    v_d_new = (v_d + dt/t_s * v_g) / (1 + dt/t_s)
    v_g_new = (v_g + dt/t_s * rho_d/rho_g * v_d) / (1 + dt/t_s * rho_d/rho_g)
    
    Args:
        vx_gas, vy_gas, vz_gas: Gas velocities (modified in place)
        rho_gas: Gas density
        vx_dust, vy_dust, vz_dust: Dust velocities (modified in place)
        rho_dust: Dust density
        t_s: Stopping time
        dt: Time step
    """
    # Convert to tensors
    vx_gas = ensure_tensor(vx_gas)
    vy_gas = ensure_tensor(vy_gas)
    vz_gas = ensure_tensor(vz_gas)
    rho_gas = ensure_tensor(rho_gas)
    vx_dust = ensure_tensor(vx_dust)
    vy_dust = ensure_tensor(vy_dust)
    vz_dust = ensure_tensor(vz_dust)
    rho_dust = ensure_tensor(rho_dust)
    
    if HAS_TORCH and isinstance(vx_gas, torch.Tensor):
        # GPU implementation
        eps = dt / t_s
        factor = rho_dust / (rho_gas + 1e-30)
        
        # Implicit update for dust
        vx_dust_new = (vx_dust + eps * vx_gas) / (1.0 + eps)
        vy_dust_new = (vy_dust + eps * vy_gas) / (1.0 + eps)
        vz_dust_new = (vz_dust + eps * vz_gas) / (1.0 + eps)
        
        # Implicit update for gas (back-reaction)
        eps_g = eps * factor
        vx_gas_new = (vx_gas + eps_g * vx_dust) / (1.0 + eps_g)
        vy_gas_new = (vy_gas + eps_g * vy_dust) / (1.0 + eps_g)
        vz_gas_new = (vz_gas + eps_g * vz_dust) / (1.0 + eps_g)
        
        # Copy back
        vx_dust.copy_(vx_dust_new)
        vy_dust.copy_(vy_dust_new)
        vz_dust.copy_(vz_dust_new)
        vx_gas.copy_(vx_gas_new)
        vy_gas.copy_(vy_gas_new)
        vz_gas.copy_(vz_gas_new)
    else:
        # NumPy implementation
        eps = dt / t_s
        factor = rho_dust / (rho_gas + 1e-30)
        
        vx_dust_new = (vx_dust + eps * vx_gas) / (1.0 + eps)
        vy_dust_new = (vy_dust + eps * vy_gas) / (1.0 + eps)
        vz_dust_new = (vz_dust + eps * vz_gas) / (1.0 + eps)
        
        eps_g = eps * factor
        vx_gas_new = (vx_gas + eps_g * vx_dust) / (1.0 + eps_g)
        vy_gas_new = (vy_gas + eps_g * vy_dust) / (1.0 + eps_g)
        vz_gas_new = (vz_gas + eps_g * vz_dust) / (1.0 + eps_g)
        
        np.copyto(vx_dust, vx_dust_new)
        np.copyto(vy_dust, vy_dust_new)
        np.copyto(vz_dust, vz_dust_new)
        np.copyto(vx_gas, vx_gas_new)
        np.copyto(vy_gas, vy_gas_new)
        np.copyto(vz_gas, vz_gas_new)