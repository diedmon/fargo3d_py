"""
CFL module for FARGO3D Python.

Translated from: cfl.c, cfl_b.c, cfl_fluids_min.c

This module handles the CFL (Courant-Friedrichs-Lewy) condition for
determining the time step in hydrodynamic simulations.

All operations use PyTorch for GPU acceleration.
"""

import torch
from typing import Optional, List

# Import compute_vmed for FARGO CFL
from ..fargo.algorithm import compute_vmed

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
    vx_med=None,
) -> float:
    """
    Compute the CFL time step.

    Translated from cfl.c.

    The CFL condition requires that the time step is small enough that
    information does not travel more than one cell per time step:

    dt < min(dx / (|v| + cs))

    For FARGO simulations, the azimuthal (X) direction uses residual velocity
    (vx - vx_med) because the FARGO algorithm handles mean flow by shifting.
    This allows much larger time steps.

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
        vx_med: Azimuthal mean velocity (2D array) for FARGO CFL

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
    # FARGO3D has three EOS types:
    # 1. Globally isothermal: constant cs parameter, no energy field
    # 2. Locally isothermal: energy field contains cs^2 at each cell
    # 3. Adiabatic: energy field contains internal energy, cs = sqrt(gamma*P/rho)
    if energy is not None:
        # Locally isothermal or adiabatic - use energy field
        if not torch.is_tensor(energy):
            energy = torch.tensor(energy, dtype=torch.float32)
        if isothermal:
            # Locally isothermal: energy = cs^2 directly
            cs_field = torch.sqrt(energy + 1e-30)
        else:
            # Adiabatic: cs = sqrt(gamma * P / rho) = sqrt(gamma*(gamma-1)*E/rho)
            pressure = (gamma - 1) * energy
            cs_field = torch.sqrt(gamma * pressure / (density + 1e-30))
    else:
        # Globally isothermal: use constant cs parameter
        cs_field = cs * torch.ones_like(density)
    
    # Get cell sizes
    dx = grid.dx

    device = density.device
    dtype = density.dtype

    # Compute maximum signal speeds
    # In cylindrical/spherical, need to account for geometry
    # Get ghost cell counts for proper indexing
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0

    if hasattr(grid, 'ymed'):
        # Non-Cartesian: scale dx by radius
        # Use only active cell coordinates (excluding ghost cells)
        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        ymed = torch.tensor(ymed_active, device=device, dtype=dtype)
        dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1) * ymed.view(1, -1, 1)
        if grid.coordsys.name == "SPHERICAL":
            zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
            zmed = torch.tensor(zmed_active, device=device, dtype=dtype)
            dx_3d = dx_3d * torch.sin(zmed.view(1, 1, -1))
    else:
        dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)

    # Use only active cell sizes for dy and dz
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz
    dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
    dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)
    
    # Compute time step from each direction
    # For FARGO: X direction uses residual velocity (vx - vx_med)
    # This is the key insight - FARGO handles mean flow by shifting,
    # so only residual velocities need CFL constraint

    if vx_med is not None:
        # FARGO mode: use residual velocity for X direction
        if not torch.is_tensor(vx_med):
            vx_med = torch.tensor(vx_med, device=device, dtype=dtype)
        # Broadcast vx_med (ny, nz) to (nx, ny, nz) and compute residual
        vx_residual = vx - vx_med.view(1, vx_med.shape[0], vx_med.shape[1])
        speed_x = torch.abs(vx_residual) + cs_field
    else:
        # Standard mode: use total velocity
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
    use_fargo: bool = True,
) -> float:
    """
    Compute minimum CFL time step across all fluids.

    Translated from cfl_fluids_min.c.

    For FARGO simulations, computes vx_med (azimuthal mean velocity) and
    uses residual velocity for X-direction CFL constraint.

    Args:
        fluids: List of Fluid objects
        grid: Grid object
        cfl_factor: CFL safety factor
        cs: Sound speed
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
        use_fargo: Whether to use FARGO CFL (residual velocity for X)

    Returns:
        Minimum time step across all fluids
    """
    min_dt = float('inf')

    for fluid in fluids:
        # Compute vx_med for FARGO CFL
        vx_med = None
        if use_fargo and fluid.vx_med is not None:
            vx_med = fluid.vx_med.data
        elif use_fargo:
            # Compute vx_med on the fly
            vx_med = compute_vmed(fluid.vx.data, grid)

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
            vx_med=vx_med,
        )
        min_dt = min(min_dt, dt)
    
    return min_dt