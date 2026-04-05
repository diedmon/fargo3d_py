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
    params=None,
    density_field=None,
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
        params: Optional parameter set for smoothing/G/radius settings
        density_field: Optional total-density field snapshot to use instead of
            the live fluid density. This matches FARGO3D's Total_Density usage
            in ComputeForce().
    """
    # Convert density to tensor
    density_source = fluid.density.data if density_field is None else density_field
    density = ensure_tensor(density_source)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    gravitational_constant = 1.0 if params is None else params.get("G", 1.0)
    aspect_ratio = 0.05 if params is None else params.get("ASPECTRATIO", 0.05)
    flaring_index = 0.0 if params is None else params.get("FLARINGINDEX", 0.0)
    thickness_smoothing = 0.0 if params is None else params.get("THICKNESSSMOOTHING", 0.0)
    roche_smoothing = 0.0 if params is None else params.get("ROCHESMOOTHING", 0.0)
    reference_radius = 1.0 if params is None else params.get("R0", 1.0)
    star_mass = 1.0 if params is None else params.get("MSTAR", 1.0)
    hill_cut_enabled = False if params is None else bool(params.get("HILLCUT", False))
    setup_name = "" if params is None else str(params.get("SETUP", "")).lower()
    if params is None:
        halfdisk_enabled = False
    else:
        halfdisk_param = params.get("HALFDISK", None)
        if halfdisk_param is None:
            halfdisk_enabled = setup_name in {"p3diso", "p3diso_test"}
        else:
            halfdisk_enabled = bool(halfdisk_param)

    for planet in planetary_system.planets:
        # Planet position
        xp = planet.x
        yp = planet.y
        zp = planet.z
        planet_distance = np.sqrt(xp**2 + yp**2 + zp**2)
        rp = planet_distance
        
        # FARGO3D compute_force.c uses the full 3D distance from the star here.
        hill_radius = planet_distance * (planet.mass / (3.0 * star_mass)) ** (1.0 / 3.0)
        if roche_smoothing != 0.0:
            smoothing = hill_radius * roche_smoothing
        else:
            smoothing = (
                aspect_ratio
                * (planet_distance / reference_radius) ** flaring_index
                * planet_distance
                * thickness_smoothing
            )
        
        if HAS_TORCH and isinstance(density, torch.Tensor):
            (
                fx_inner,
                fy_inner,
                fz_inner,
                fx_ex_inner,
                fy_ex_inner,
                fz_ex_inner,
                fx_outer,
                fy_outer,
                fz_outer,
                fx_ex_outer,
                fy_ex_outer,
                fz_ex_outer,
            ) = \
                _compute_forces_torch(
                    density,
                    grid,
                    xp,
                    yp,
                    zp,
                    rp,
                    hill_radius,
                    smoothing,
                    gravitational_constant,
                    hill_cut_enabled,
                    halfdisk_enabled,
                    exclude_hill,
                    nx,
                    ny,
                    nz,
                )
        else:
            (
                fx_inner,
                fy_inner,
                fz_inner,
                fx_ex_inner,
                fy_ex_inner,
                fz_ex_inner,
                fx_outer,
                fy_outer,
                fz_outer,
                fx_ex_outer,
                fy_ex_outer,
                fz_ex_outer,
            ) = \
                _compute_forces_numpy(
                    density,
                    grid,
                    xp,
                    yp,
                    zp,
                    rp,
                    hill_radius,
                    smoothing,
                    gravitational_constant,
                    hill_cut_enabled,
                    halfdisk_enabled,
                    exclude_hill,
                    nx,
                    ny,
                    nz,
                )
        
        # Store forces exactly like FARGO3D's ComputeForce() output:
        # total inner/outer force and hill-excluded inner/outer force.
        planet.fx_inner = fx_inner
        planet.fy_inner = fy_inner
        planet.fz_inner = fz_inner
        planet.fx_ex_inner = fx_ex_inner
        planet.fy_ex_inner = fy_ex_inner
        planet.fz_ex_inner = fz_ex_inner
        planet.fx_outer = fx_outer
        planet.fy_outer = fy_outer
        planet.fz_outer = fz_outer
        planet.fx_ex_outer = fx_ex_outer
        planet.fy_ex_outer = fy_ex_outer
        planet.fz_ex_outer = fz_ex_outer


def _compute_forces_torch(density, grid, xp, yp, zp, rp, hill_radius, smoothing, gravitational_constant, hill_cut_enabled, halfdisk_enabled, exclude_hill, nx, ny, nz):
    """
    PyTorch/GPU implementation of force computation.
    """
    device = density.device
    dtype = density.dtype
    nghx = getattr(grid, "nghx", 0)
    nghy = getattr(grid, "nghy", 0)
    nghz = getattr(grid, "nghz", 0)
    
    # Create coordinate arrays
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        phi = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.cos(phi)
        ymed = r * torch.sin(phi)
        zmed = z
    
    elif grid.coordsys.name == "SPHERICAL":
        phi = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.sin(theta) * torch.cos(phi)
        ymed = r * torch.sin(theta) * torch.sin(phi)
        zmed = r * torch.cos(theta)
    
    # Compute cell volumes
    volumes = torch.tensor(
        grid.volumes[nghx:nghx + nx, nghy:nghy + ny, nghz:nghz + nz],
        device=device,
        dtype=dtype,
    )
    density = density[nghx:nghx + nx, nghy:nghy + ny, nghz:nghz + nz]
    
    # Distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    r3d = torch.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Mass in each cell
    dm = density * volumes
    
    dist2 = dx * dx + dy * dy + dz * dz
    softened_dist2 = dist2 + smoothing * smoothing
    softened_dist = torch.sqrt(softened_dist2)
    inv_dist3 = gravitational_constant * dm / (softened_dist2 * softened_dist + 1e-30)

    fx_cell = dx * inv_dist3
    fy_cell = dy * inv_dist3
    fz_cell = dz * inv_dist3

    if halfdisk_enabled:
        fz_cell = torch.zeros_like(fz_cell)

    hill_cut = torch.ones_like(fx_cell)
    if hill_cut_enabled and exclude_hill:
        ratio = r3d / (hill_radius + 1e-30)
        hill_cut = torch.where(
            ratio < 0.5,
            torch.zeros_like(hill_cut),
            torch.where(
                ratio > 1.0,
                torch.ones_like(hill_cut),
                torch.sin((ratio - 0.5) * np.pi) ** 2,
            ),
        )

    y_faces = grid.ymin
    nghy = getattr(grid, "nghy", 0)
    outer_face = y_faces[nghy + ny + 1]
    inner_face = y_faces[nghy]
    planet_distance = np.sqrt(xp * xp + yp * yp + zp * zp)
    index = int(((planet_distance - inner_face) / (outer_face - inner_face + 1e-30)) * ny) + nghy
    j_index = torch.arange(ny, device=device).view(1, ny, 1) + nghy
    inner_mask = j_index < index
    outer_mask = ~inner_mask
    
    fx_inner = torch.sum(torch.where(inner_mask, fx_cell, torch.zeros_like(fx_cell)))
    fy_inner = torch.sum(torch.where(inner_mask, fy_cell, torch.zeros_like(fx_cell)))
    fz_inner = torch.sum(torch.where(inner_mask, fz_cell, torch.zeros_like(fx_cell)))
    fx_outer = torch.sum(torch.where(outer_mask, fx_cell, torch.zeros_like(fx_cell)))
    fy_outer = torch.sum(torch.where(outer_mask, fy_cell, torch.zeros_like(fx_cell)))
    fz_outer = torch.sum(torch.where(outer_mask, fz_cell, torch.zeros_like(fx_cell)))

    if hill_cut_enabled and exclude_hill:
        fx_ex_inner = torch.sum(torch.where(inner_mask, fx_cell * hill_cut, torch.zeros_like(fx_cell)))
        fy_ex_inner = torch.sum(torch.where(inner_mask, fy_cell * hill_cut, torch.zeros_like(fx_cell)))
        fz_ex_inner = torch.sum(torch.where(inner_mask, fz_cell * hill_cut, torch.zeros_like(fx_cell)))
        fx_ex_outer = torch.sum(torch.where(outer_mask, fx_cell * hill_cut, torch.zeros_like(fx_cell)))
        fy_ex_outer = torch.sum(torch.where(outer_mask, fy_cell * hill_cut, torch.zeros_like(fx_cell)))
        fz_ex_outer = torch.sum(torch.where(outer_mask, fz_cell * hill_cut, torch.zeros_like(fx_cell)))
    else:
        zero = torch.zeros((), device=device, dtype=dtype)
        fx_ex_inner = zero
        fy_ex_inner = zero
        fz_ex_inner = zero
        fx_ex_outer = zero
        fy_ex_outer = zero
        fz_ex_outer = zero

    return (
        fx_inner.item(),
        fy_inner.item(),
        fz_inner.item(),
        fx_ex_inner.item(),
        fy_ex_inner.item(),
        fz_ex_inner.item(),
        fx_outer.item(),
        fy_outer.item(),
        fz_outer.item(),
        fx_ex_outer.item(),
        fy_ex_outer.item(),
        fz_ex_outer.item(),
    )


def _compute_forces_numpy(density, grid, xp, yp, zp, rp, hill_radius, smoothing, gravitational_constant, hill_cut_enabled, halfdisk_enabled, exclude_hill, nx, ny, nz):
    """
    NumPy implementation of force computation.
    """
    fx_inner = 0.0
    fy_inner = 0.0
    fz_inner = 0.0
    fx_outer = 0.0
    fy_outer = 0.0
    fz_outer = 0.0
    fxhi_inner = 0.0
    fyhi_inner = 0.0
    fzhi_inner = 0.0
    fxhi_outer = 0.0
    fyhi_outer = 0.0
    fzhi_outer = 0.0

    nghx = getattr(grid, "nghx", 0)
    nghy = getattr(grid, "nghy", 0)
    nghz = getattr(grid, "nghz", 0)
    inner_face = grid.ymin[nghy]
    outer_face = grid.ymin[nghy + ny + 1]
    planet_distance = np.sqrt(xp**2 + yp**2 + zp**2)
    index = int(((planet_distance - inner_face) / (outer_face - inner_face + 1e-30)) * ny) + nghy
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                gi = i + nghx
                gj = j + nghy
                gk = k + nghz
                # Cell position
                xc, yc, zc = grid.get_cell_position(gi, gj, gk)
                
                # Distance to planet
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)

                # Cell volume
                dV = grid.get_volume(gi, gj, gk)
                
                # Mass in cell
                dm = density[gi, gj, gk] * dV
                
                # Force contribution
                if r > 0:
                    dist2 = dx**2 + dy**2 + dz**2
                    planet_distance = np.sqrt(dist2)
                    hill_cut = 1.0
                    if hill_cut_enabled and exclude_hill:
                        ratio = planet_distance / (hill_radius + 1e-30)
                        if ratio < 0.5:
                            hill_cut = 0.0
                        elif ratio > 1.0:
                            hill_cut = 1.0
                        else:
                            hill_cut = np.sin((ratio - 0.5) * np.pi) ** 2

                    dist2 += smoothing * smoothing
                    distance = np.sqrt(dist2)
                    inv_dist3 = gravitational_constant * dm / (dist2 * distance)
                    fx = dx * inv_dist3
                    fy = dy * inv_dist3
                    fz = dz * inv_dist3

                    if halfdisk_enabled:
                        fz = 0.0

                    if gj < index:
                        fx_inner += fx
                        fy_inner += fy
                        fz_inner += fz
                        fxhi_inner += fx * hill_cut
                        fyhi_inner += fy * hill_cut
                        fzhi_inner += fz * hill_cut
                    else:
                        fx_outer += fx
                        fy_outer += fy
                        fz_outer += fz
                        fxhi_outer += fx * hill_cut
                        fyhi_outer += fy * hill_cut
                        fzhi_outer += fz * hill_cut

    if not (hill_cut_enabled and exclude_hill):
        fxhi_inner = 0.0
        fyhi_inner = 0.0
        fzhi_inner = 0.0
        fxhi_outer = 0.0
        fyhi_outer = 0.0
        fzhi_outer = 0.0

    return (
        fx_inner,
        fy_inner,
        fz_inner,
        fxhi_inner,
        fyhi_inner,
        fzhi_inner,
        fx_outer,
        fy_outer,
        fz_outer,
        fxhi_outer,
        fyhi_outer,
        fzhi_outer,
    )


def compute_torque(
    fluid: 'Fluid',
    grid: 'Grid',
    planet: 'Planet',
    params=None,
    exclude_hill: bool = False,
) -> float:
    """
    Compute torque on planet from disk.
    
    The torque determines the migration rate of the planet.
    
    Args:
        fluid: Gas fluid
        grid: Grid object
        planet: Planet object
        params: Optional parameter set for smoothing/G/radius settings
        exclude_hill: If True, apply the FARGO3D Hill-cut taper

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
    gravitational_constant = 1.0 if params is None else params.get("G", 1.0)
    aspect_ratio = 0.05 if params is None else params.get("ASPECTRATIO", 0.05)
    flaring_index = 0.0 if params is None else params.get("FLARINGINDEX", 0.0)
    thickness_smoothing = 0.0 if params is None else params.get("THICKNESSSMOOTHING", 0.0)
    roche_smoothing = 0.0 if params is None else params.get("ROCHESMOOTHING", 0.0)
    reference_radius = 1.0 if params is None else params.get("R0", 1.0)
    star_mass = 1.0 if params is None else params.get("MSTAR", 1.0)
    hill_cut_enabled = False if params is None else bool(params.get("HILLCUT", False))
    if exclude_hill and not hill_cut_enabled:
        return 0.0
    planet_distance = np.sqrt(xp**2 + yp**2 + zp**2)
    hill_radius = planet_distance * (planet.mass / (3.0 * star_mass)) ** (1.0 / 3.0)
    if roche_smoothing != 0.0:
        smoothing = hill_radius * roche_smoothing
    else:
        smoothing = (
            aspect_ratio
            * (planet_distance / reference_radius) ** flaring_index
            * planet_distance
            * thickness_smoothing
        )
    
    if HAS_TORCH and isinstance(density, torch.Tensor):
        return _compute_torque_torch(
            density,
            grid,
            xp,
            yp,
            zp,
            smoothing,
            hill_radius,
            gravitational_constant,
            hill_cut_enabled,
            exclude_hill,
            nx,
            ny,
            nz,
        )
    else:
        return _compute_torque_numpy(
            density,
            grid,
            xp,
            yp,
            zp,
            smoothing,
            hill_radius,
            gravitational_constant,
            hill_cut_enabled,
            exclude_hill,
            nx,
            ny,
            nz,
        )


def _compute_torque_torch(density, grid, xp, yp, zp, smoothing, hill_radius, gravitational_constant, hill_cut_enabled, exclude_hill, nx, ny, nz):
    """
    PyTorch/GPU implementation of torque computation.
    """
    device = density.device
    dtype = density.dtype
    nghx = getattr(grid, "nghx", 0)
    nghy = getattr(grid, "nghy", 0)
    nghz = getattr(grid, "nghz", 0)
    
    # Create coordinate arrays
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        phi = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.cos(phi)
        ymed = r * torch.sin(phi)
        zmed = z
    
    elif grid.coordsys.name == "SPHERICAL":
        phi = torch.tensor(grid.xmed[nghx:nghx + nx], device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed[nghy:nghy + ny], device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(grid.zmed[nghz:nghz + nz], device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.sin(theta) * torch.cos(phi)
        ymed = r * torch.sin(theta) * torch.sin(phi)
        zmed = r * torch.cos(theta)
    
    # Compute cell volumes
    volumes = torch.tensor(
        grid.volumes[nghx:nghx + nx, nghy:nghy + ny, nghz:nghz + nz],
        device=device,
        dtype=dtype,
    )
    density = density[nghx:nghx + nx, nghy:nghy + ny, nghz:nghz + nz]
    
    # Distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    r3d = torch.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Mass in each cell
    dm = density * volumes
    dist2 = dx * dx + dy * dy + dz * dz
    softened_dist2 = dist2 + smoothing * smoothing
    softened_dist = torch.sqrt(softened_dist2)
    inv_dist3 = gravitational_constant * dm / (softened_dist2 * softened_dist + 1e-30)

    if hill_cut_enabled and exclude_hill:
        ratio = r3d / (hill_radius + 1e-30)
        hill_cut = torch.where(
            ratio < 0.5,
            torch.zeros_like(ratio),
            torch.where(
                ratio > 1.0,
                torch.ones_like(ratio),
                torch.sin((ratio - 0.5) * np.pi) ** 2,
            ),
        )
        inv_dist3 = inv_dist3 * hill_cut

    torque_cell = (xp * dy - yp * dx) * inv_dist3
    
    # Sum total torque
    total_torque = torch.sum(torque_cell)
    
    return total_torque.item()


def _compute_torque_numpy(density, grid, xp, yp, zp, smoothing, hill_radius, gravitational_constant, hill_cut_enabled, exclude_hill, nx, ny, nz):
    """
    NumPy implementation of torque computation.
    """
    total_torque = 0.0
    nghx = getattr(grid, "nghx", 0)
    nghy = getattr(grid, "nghy", 0)
    nghz = getattr(grid, "nghz", 0)
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                gi = i + nghx
                gj = j + nghy
                gk = k + nghz
                # Cell position
                xc, yc, zc = grid.get_cell_position(gi, gj, gk)
                
                # Distance to planet
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)

                if r > 0:
                    dV = grid.get_volume(gi, gj, gk)
                    dm = density[gi, gj, gk] * dV
                    dist2 = dx**2 + dy**2 + dz**2
                    hill_cut = 1.0
                    if hill_cut_enabled and exclude_hill:
                        ratio = r / (hill_radius + 1e-30)
                        if ratio < 0.5:
                            hill_cut = 0.0
                        elif ratio > 1.0:
                            hill_cut = 1.0
                        else:
                            hill_cut = np.sin((ratio - 0.5) * np.pi) ** 2
                    dist2 += smoothing * smoothing
                    distance = np.sqrt(dist2)
                    inv_dist3 = gravitational_constant * dm / (dist2 * distance)
                    total_torque += (xp * dy - yp * dx) * inv_dist3 * hill_cut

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
