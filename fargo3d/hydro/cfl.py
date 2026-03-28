"""
CFL module for FARGO3D Python.

Translated from: cfl.c, cfl_b.c, cfl_fluids_min.c

This module handles the CFL (Courant-Friedrichs-Lewy) condition for
determining the time step in hydrodynamic simulations.

All operations use PyTorch for GPU acceleration.
"""

import torch
from typing import Optional, List

# CFL constants (from define.h)
CVNR = 1.41  # Courant number for radial direction
CVNL = 0.05  # Courant number for azimuthal direction


def compute_cfl(
    density,
    vx,
    vy,
    vz,
    grid,
    cs: float = 1.0,
    cfl_factor: float = 0.5,
    energy=None,
    gamma: float = 1.4,
    isothermal: bool = True,
) -> float:
    """
    Compute the CFL time step.
    
    Translated from cfl.c.
    
    The CFL condition requires that the time step is small enough that
    information does not travel more than one cell per time step:
    
    dt < min(dx / (|v| + cs))
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        grid: Grid object
        cs: Sound speed (for isothermal)
        cfl_factor: CFL safety factor (typically 0.3-0.5)
        energy: Energy field (for adiabatic)
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
    
    Returns:
        Time step satisfying CFL condition
    """
    # Convert to tensors if needed
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    
    # Compute sound speed field
    if isothermal:
        cs_field = cs * torch.ones_like(density)
    else:
        # Adiabatic: cs = sqrt(gamma * P / rho)
        if energy is not None:
            if not torch.is_tensor(energy):
                energy = torch.tensor(energy, dtype=torch.float32)
            pressure = (gamma - 1) * energy
            cs_field = torch.sqrt(gamma * pressure / (density + 1e-30))
        else:
            cs_field = cs * torch.ones_like(density)
    
    # Get cell sizes
    dx = grid.dx
    dy = grid.dy
    dz = grid.dz
    
    device = density.device
    dtype = density.dtype
    
    # Compute maximum signal speeds
    # In cylindrical/spherical, need to account for geometry
    if hasattr(grid, 'ymed'):
        # Non-Cartesian: scale dx by radius
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
        dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1) * ymed.view(1, -1, 1)
        if grid.coordsys.name == "SPHERICAL":
            zmed = torch.tensor(grid.zmed, device=device, dtype=dtype)
            dx_3d = dx_3d * torch.sin(zmed.view(1, 1, -1))
    else:
        dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    
    dy_3d = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_3d = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
    
    # Compute time step from each direction
    # dt_x = dx / (|vx| + cs)
    speed_x = torch.abs(vx) + cs_field
    dt_x = torch.min(dx_3d / (speed_x + 1e-30))
    
    speed_y = torch.abs(vy) + cs_field
    dt_y = torch.min(dy_3d / (speed_y + 1e-30))
    
    speed_z = torch.abs(vz) + cs_field
    dt_z = torch.min(dz_3d / (speed_z + 1e-30))
    
    # Minimum time step
    dt = min(dt_x.item(), dt_y.item(), dt_z.item())
    
    # Apply CFL safety factor
    dt *= cfl_factor
    
    return dt


def cfl_condition(
    vx,
    vy,
    vz,
    cs: float,
    dx,
    dy,
    dz,
    cfl_factor: float = 0.5,
) -> float:
    """
    Simple CFL condition for uniform sound speed.
    
    Args:
        vx: X velocity array
        vy: Y velocity array
        vz: Z velocity array
        cs: Sound speed (scalar)
        dx: X cell sizes
        dy: Y cell sizes
        dz: Z cell sizes
        cfl_factor: CFL safety factor
    
    Returns:
        Time step satisfying CFL condition
    """
    # Convert to tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(dx):
        dx = torch.tensor(dx, dtype=torch.float32)
    if not torch.is_tensor(dy):
        dy = torch.tensor(dy, dtype=torch.float32)
    if not torch.is_tensor(dz):
        dz = torch.tensor(dz, dtype=torch.float32)
    
    # Create sound speed array
    cs_array = cs * torch.ones_like(vx)
    
    nx, ny, nz = vx.shape
    
    # Create 3D cell size arrays
    dx_3d = dx.view(-1, 1, 1)
    dy_3d = dy.view(1, -1, 1)
    dz_3d = dz.view(1, 1, -1)
    
    # Compute CFL time step
    speed_x = torch.abs(vx) + cs_array
    speed_y = torch.abs(vy) + cs_array
    speed_z = torch.abs(vz) + cs_array
    
    dt_x = torch.min(dx_3d / (speed_x + 1e-30))
    dt_y = torch.min(dy_3d / (speed_y + 1e-30))
    dt_z = torch.min(dz_3d / (speed_z + 1e-30))
    
    dt = min(dt_x.item(), dt_y.item(), dt_z.item())
    dt *= cfl_factor
    
    return dt


def cfl_fluids_min(
    fluids: List,
    grid,
    cfl_factor: float = 0.5,
    cs: float = 1.0,
    gamma: float = 1.4,
    isothermal: bool = True,
) -> float:
    """
    Compute minimum CFL time step across all fluids.
    
    Translated from cfl_fluids_min.c.
    
    Args:
        fluids: List of Fluid objects
        grid: Grid object
        cfl_factor: CFL safety factor
        cs: Sound speed
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
    
    Returns:
        Minimum time step across all fluids
    """
    min_dt = float('inf')
    
    for fluid in fluids:
        dt = compute_cfl(
            density=fluid.density.data,
            vx=fluid.vx.data,
            vy=fluid.vy.data,
            vz=fluid.vz.data,
            grid=grid,
            cs=cs,
            cfl_factor=cfl_factor,
            energy=fluid.energy.data if fluid.energy is not None else None,
            gamma=gamma,
            isothermal=isothermal,
        )
        min_dt = min(min_dt, dt)
    
    return min_dt