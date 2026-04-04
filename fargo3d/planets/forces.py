"""
Disk-planet forces module for FARGO3D Python.

Translated from: compute_force.c

This module computes forces between the disk and planets.

All operations use PyTorch for GPU acceleration.
"""

import numpy as np
from typing import TYPE_CHECKING

# Import GPU utilities
from ..gpu_utils import (
    HAS_TORCH,
    ensure_tensor,
    ensure_numpy,
    gpu_sum,
    gpu_sqrt,
)

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from .system import Planet, PlanetarySystem


def compute_disk_planet_forces(
    fluid: 'Fluid',
    grid: 'Grid',
    planetary_system: 'PlanetarySystem',
    exclude_hill: bool = True,
):
    """
    Compute forces between disk and planets.
    
    Translated from compute_force.c.
    
    This computes the gravitational force exerted by the disk
    on each planet, which causes planet migration.
    
    Args:
        fluid: Gas fluid
        grid: Grid object
        planetary_system: PlanetarySystem object
        exclude_hill: Whether to exclude Hill sphere from force calculation
    """
    # Convert density to tensor
    density = ensure_tensor(fluid.density.data)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    for planet in planetary_system.planets:
        if not planet.feel_disk:
            continue
        
        # Planet position
        xp = planet.x
        yp = planet.y
        zp = planet.z
        rp = np.sqrt(xp**2 + yp**2)
        
        # Hill radius
        hill_radius = rp * (planet.mass / 3.0) ** (1.0/3.0)
        
        if HAS_TORCH and isinstance(density, torch.Tensor):
            fx_inner, fy_inner, fz_inner, fx_outer, fy_outer, fz_outer = \
                _compute_forces_torch(density, grid, xp, yp, zp, rp, hill_radius, exclude_hill, nx, ny, nz)
        else:
            fx_inner, fy_inner, fz_inner, fx_outer, fy_outer, fz_outer = \
                _compute_forces_numpy(density, grid, xp, yp, zp, rp, hill_radius, exclude_hill, nx, ny, nz)
        
        # Store forces (for torque calculation)
        planet.fx_inner = fx_inner
        planet.fy_inner = fy_inner
        planet.fz_inner = fz_inner
        planet.fx_outer = fx_outer
        planet.fy_outer = fy_outer
        planet.fz_outer = fz_outer


def _compute_forces_torch(density, grid, xp, yp, zp, rp, hill_radius, exclude_hill, nx, ny, nz):
    """
    PyTorch/GPU implementation of force computation.
    """
    device = density.device
    dtype = density.dtype
    
    # Create coordinate arrays
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.cos(phi)
        ymed = r * torch.sin(phi)
        zmed = z
    
    elif grid.coordsys.name == "SPHERICAL":
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.sin(theta) * torch.cos(phi)
        ymed = r * torch.sin(theta) * torch.sin(phi)
        zmed = r * torch.cos(theta)
    
    # Compute cell volumes
    volumes = torch.tensor(grid.volumes, device=device, dtype=dtype)
    
    # Distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    r3d = torch.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Distance from star (radial)
    rc = torch.sqrt(xmed*xmed + ymed*ymed)
    
    # Mass in each cell
    dm = density * volumes
    
    # Force contribution: dm * dx / r^3
    r3 = r3d * r3d * r3d
    r3 = torch.where(r3 > 0, r3, torch.ones_like(r3))  # Avoid division by zero
    
    fx_cell = dm * dx / r3
    fy_cell = dm * dy / r3
    fz_cell = dm * dz / r3
    
    # Mask for Hill sphere exclusion
    if exclude_hill:
        mask = r3d >= hill_radius
        fx_cell = torch.where(mask, fx_cell, torch.zeros_like(fx_cell))
        fy_cell = torch.where(mask, fy_cell, torch.zeros_like(fy_cell))
        fz_cell = torch.where(mask, fz_cell, torch.zeros_like(fz_cell))
    
    # Separate inner and outer disk contributions
    inner_mask = rc < rp
    outer_mask = rc >= rp
    
    fx_inner = torch.sum(torch.where(inner_mask, fx_cell, torch.zeros_like(fx_cell)))
    fy_inner = torch.sum(torch.where(inner_mask, fy_cell, torch.zeros_like(fy_cell)))
    fz_inner = torch.sum(torch.where(inner_mask, fz_cell, torch.zeros_like(fz_cell)))
    
    fx_outer = torch.sum(torch.where(outer_mask, fx_cell, torch.zeros_like(fx_cell)))
    fy_outer = torch.sum(torch.where(outer_mask, fy_cell, torch.zeros_like(fy_cell)))
    fz_outer = torch.sum(torch.where(outer_mask, fz_cell, torch.zeros_like(fz_cell)))
    
    return fx_inner.item(), fy_inner.item(), fz_inner.item(), fx_outer.item(), fy_outer.item(), fz_outer.item()


def _compute_forces_numpy(density, grid, xp, yp, zp, rp, hill_radius, exclude_hill, nx, ny, nz):
    """
    NumPy implementation of force computation.
    """
    fx_inner = 0.0
    fy_inner = 0.0
    fz_inner = 0.0
    fx_outer = 0.0
    fy_outer = 0.0
    fz_outer = 0.0
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Cell position
                xc, yc, zc = grid.get_cell_position(i, j, k)
                
                # Distance to planet
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)
                
                # Skip if inside Hill sphere
                if exclude_hill and r < hill_radius:
                    continue
                
                # Cell volume
                dV = grid.get_volume(i, j, k)
                
                # Mass in cell
                dm = density[i, j, k] * dV
                
                # Force contribution
                if r > 0:
                    # Distance from star
                    rc = np.sqrt(xc**2 + yc**2)
                    
                    # Force
                    force = dm / (r**3)
                    fx = force * dx
                    fy = force * dy
                    fz = force * dz
                    
                    # Separate inner and outer disk contributions
                    if rc < rp:
                        fx_inner += fx
                        fy_inner += fy
                        fz_inner += fz
                    else:
                        fx_outer += fx
                        fy_outer += fy
                        fz_outer += fz
    
    return fx_inner, fy_inner, fz_inner, fx_outer, fy_outer, fz_outer


def compute_torque(
    fluid: 'Fluid',
    grid: 'Grid',
    planet: 'Planet',
) -> float:
    """
    Compute torque on planet from disk.
    
    The torque determines the migration rate of the planet.
    
    Args:
        fluid: Gas fluid
        grid: Grid object
        planet: Planet object
    
    Returns:
        Total torque on planet
    """
    # Convert density to tensor
    density = ensure_tensor(fluid.density.data)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Planet position
    xp = planet.x
    yp = planet.y
    zp = planet.z
    
    if HAS_TORCH and isinstance(density, torch.Tensor):
        return _compute_torque_torch(density, grid, xp, yp, zp, planet.mass, nx, ny, nz)
    else:
        return _compute_torque_numpy(density, grid, xp, yp, zp, planet.mass, nx, ny, nz)


def _compute_torque_torch(density, grid, xp, yp, zp, planet_mass, nx, ny, nz):
    """
    PyTorch/GPU implementation of torque computation.
    """
    device = density.device
    dtype = density.dtype
    
    # Create coordinate arrays
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.cos(phi)
        ymed = r * torch.sin(phi)
        zmed = z
    
    elif grid.coordsys.name == "SPHERICAL":
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.sin(theta) * torch.cos(phi)
        ymed = r * torch.sin(theta) * torch.sin(phi)
        zmed = r * torch.cos(theta)
    
    # Compute cell volumes
    volumes = torch.tensor(grid.volumes, device=device, dtype=dtype)
    
    # Distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    r3d = torch.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Mass in each cell
    dm = density * volumes
    
    # Torque: tau = planet_mass * dm * (xp*dy - yp*dx) / r^3
    r3 = r3d * r3d * r3d
    r3 = torch.where(r3 > 0, r3, torch.ones_like(r3))  # Avoid division by zero
    
    torque_cell = planet_mass * dm * (xp * dy - yp * dx) / r3
    
    # Sum total torque
    total_torque = torch.sum(torque_cell)
    
    return total_torque.item()


def _compute_torque_numpy(density, grid, xp, yp, zp, planet_mass, nx, ny, nz):
    """
    NumPy implementation of torque computation.
    """
    total_torque = 0.0
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Cell position
                xc, yc, zc = grid.get_cell_position(i, j, k)
                
                # Distance to planet
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)
                
                if r > 0:
                    # Cell volume
                    dV = grid.get_volume(i, j, k)
                    
                    # Mass in cell
                    dm = density[i, j, k] * dV
                    
                    # Torque: tau = r x F = (x*Fy - y*Fx)
                    torque = planet_mass * dm * (xp * dy - yp * dx) / (r**3)
                    total_torque += torque
    
    return total_torque


def apply_gravitational_force(
    density,
    vx,
    vy,
    vz,
    potential,
    grid: 'Grid',
    dt: float,
):
    """
    Apply gravitational force from potential to velocities.
    
    F = -grad(Phi)
    
    Args:
        density: Density field
        vx, vy, vz: Velocity fields (modified in place)
        potential: Gravitational potential
        grid: Grid object
        dt: Time step
    """
    # Convert to tensors
    density = ensure_tensor(density)
    vx = ensure_tensor(vx)
    vy = ensure_tensor(vy)
    vz = ensure_tensor(vz)
    potential = ensure_tensor(potential)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Get cell sizes
    dx = grid.dx
    dy = grid.dy
    dz = grid.dz
    
    if HAS_TORCH and isinstance(potential, torch.Tensor):
        _apply_gravity_torch(vx, vy, vz, potential, dx, dy, dz, dt, nx, ny, nz)
    else:
        _apply_gravity_numpy(vx, vy, vz, potential, dx, dy, dz, dt, nx, ny, nz)


def _apply_gravity_torch(vx, vy, vz, potential, dx, dy, dz, dt, nx, ny, nz):
    """
    PyTorch/GPU implementation of gravitational force application.
    """
    device = potential.device
    dtype = potential.dtype
    
    # Create cell size tensors
    dx_t = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
    
    # Compute gradient of potential
    # dPhi/dx = (Phi[i+1] - Phi[i-1]) / (2*dx)
    potential_roll_plus_x = torch.roll(potential, -1, dims=0)
    potential_roll_minus_x = torch.roll(potential, 1, dims=0)
    dphi_dx = (potential_roll_plus_x - potential_roll_minus_x) / (2.0 * dx_t)
    
    potential_roll_plus_y = torch.roll(potential, -1, dims=1)
    potential_roll_minus_y = torch.roll(potential, 1, dims=1)
    dphi_dy = (potential_roll_plus_y - potential_roll_minus_y) / (2.0 * dy_t)
    
    potential_roll_plus_z = torch.roll(potential, -1, dims=2)
    potential_roll_minus_z = torch.roll(potential, 1, dims=2)
    dphi_dz = (potential_roll_plus_z - potential_roll_minus_z) / (2.0 * dz_t)
    
    # Apply force: dv/dt = -dPhi/dx
    vx -= dt * dphi_dx
    vy -= dt * dphi_dy
    vz -= dt * dphi_dz


def _apply_gravity_numpy(vx, vy, vz, potential, dx, dy, dz, dt, nx, ny, nz):
    """
    NumPy implementation of gravitational force application.
    """
    for i in range(nx):
        ip = (i + 1) % nx
        im = (i - 1) % nx
        
        for j in range(ny):
            jp = min(j + 1, ny - 1)
            jm = max(j - 1, 0)
            
            for k in range(nz):
                kp = min(k + 1, nz - 1)
                km = max(k - 1, 0)
                
                # Gradient of potential
                dphi_dx = (potential[ip, j, k] - potential[im, j, k]) / (2.0 * dx[i])
                dphi_dy = (potential[i, jp, k] - potential[i, jm, k]) / (2.0 * dy[j])
                dphi_dz = (potential[i, j, kp] - potential[i, j, km]) / (2.0 * dz[k])
                
                # Apply force
                vx[i, j, k] -= dt * dphi_dx
                vy[i, j, k] -= dt * dphi_dy
                vz[i, j, k] -= dt * dphi_dz
