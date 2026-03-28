"""
Gravitational potential module for FARGO3D Python.

Translated from: potential.c, compute_star.c

This module computes the gravitational potential from planets
and the central star.

All operations use PyTorch for GPU acceleration.
"""

import numpy as np
from typing import TYPE_CHECKING

# Import GPU utilities
from ..gpu_utils import (
    HAS_TORCH,
    ensure_tensor,
    ensure_numpy,
    gpu_sqrt,
)

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid
    from .system import Planet


def compute_potential(
    potential,
    planet: 'Planet',
    grid: 'Grid',
    smoothing: float = 0.0,
    hill_softening: bool = True,
):
    """
    Compute gravitational potential from a planet.
    
    Translated from potential.c.
    
    The potential is:
    Phi = -G*M / sqrt(r^2 + eps^2)
    
    where eps is a softening length to avoid singularities.
    
    Args:
        potential: Potential field array (modified in place)
        planet: Planet object
        grid: Grid object
        smoothing: Softening length (if 0, use Hill radius)
        hill_softening: Whether to use Hill radius for softening
    """
    # Convert to tensor
    potential = ensure_tensor(potential)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Get planet position
    xp = planet.x
    yp = planet.y
    zp = planet.z
    mass = planet.mass
    
    # Compute softening length
    if smoothing == 0.0 and hill_softening:
        # Hill radius: r_H = a * (M_p / 3*M_star)^(1/3)
        r_planet = np.sqrt(xp**2 + yp**2 + zp**2)
        hill_radius = r_planet * (mass / 3.0) ** (1.0/3.0)
        eps = 0.6 * hill_radius  # Standard choice
    else:
        eps = smoothing
    
    if HAS_TORCH and isinstance(potential, torch.Tensor):
        _compute_potential_torch(potential, grid, xp, yp, zp, mass, eps, nx, ny, nz)
    else:
        _compute_potential_numpy(potential, grid, xp, yp, zp, mass, eps, nx, ny, nz)


def _compute_potential_torch(potential, grid, xp, yp, zp, mass, eps, nx, ny, nz):
    """
    PyTorch/GPU implementation of potential computation.
    """
    device = potential.device
    dtype = potential.dtype
    
    # Create coordinate arrays based on coordinate system
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        # X = phi, Y = r, Z = z
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.cos(phi)
        ymed = r * torch.sin(phi)
        zmed = z
    
    elif grid.coordsys.name == "SPHERICAL":
        # X = phi, Y = r, Z = theta
        phi = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        theta = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        xmed = r * torch.sin(theta) * torch.cos(phi)
        ymed = r * torch.sin(theta) * torch.sin(phi)
        zmed = r * torch.cos(theta)
    
    # Compute distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    
    r2 = dx*dx + dy*dy + dz*dz
    r_soft = torch.sqrt(r2 + eps*eps)
    
    # Compute potential
    potential.copy_(-mass / r_soft)


def _compute_potential_numpy(potential, grid, xp, yp, zp, mass, eps, nx, ny, nz):
    """
    NumPy implementation of potential computation.
    """
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Get cell position
                xc, yc, zc = grid.get_cell_position(i, j, k)
                
                # Distance to planet
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)
                
                # Softened potential
                potential[i, j, k] = -mass / np.sqrt(r**2 + eps**2)


def smooth_potential(
    potential,
    grid: 'Grid',
    planet: 'Planet',
    smooth_type: str = 'hill',
):
    """
    Apply smoothing to the potential near the planet.
    
    This prevents numerical issues from the singularity at the planet location.
    
    Args:
        potential: Potential field array
        grid: Grid object
        planet: Planet object
        smooth_type: Type of smoothing ('hill', 'fixed', 'none')
    """
    if smooth_type == 'none':
        return
    
    potential = ensure_tensor(potential)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    # Get planet position
    xp = planet.x
    yp = planet.y
    zp = planet.z
    
    # Compute smoothing radius
    if smooth_type == 'hill':
        r_planet = np.sqrt(xp**2 + yp**2 + zp**2)
        smooth_radius = 0.6 * r_planet * (planet.mass / 3.0) ** (1.0/3.0)
    else:
        smooth_radius = 0.1  # Fixed smoothing
    
    if HAS_TORCH and isinstance(potential, torch.Tensor):
        _smooth_potential_torch(potential, grid, xp, yp, zp, planet.mass, smooth_radius, nx, ny, nz)
    else:
        _smooth_potential_numpy(potential, grid, xp, yp, zp, planet.mass, smooth_radius, nx, ny, nz)


def _smooth_potential_torch(potential, grid, xp, yp, zp, mass, smooth_radius, nx, ny, nz):
    """
    PyTorch/GPU implementation of potential smoothing.
    """
    device = potential.device
    dtype = potential.dtype
    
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
    
    # Compute distance to planet
    dx = xmed - xp
    dy = ymed - yp
    dz = zmed - zp
    r = torch.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Apply smoothing where r < smooth_radius
    smoothed_value = -mass / smooth_radius
    potential.copy_(torch.where(r < smooth_radius, smoothed_value, potential))


def _smooth_potential_numpy(potential, grid, xp, yp, zp, mass, smooth_radius, nx, ny, nz):
    """
    NumPy implementation of potential smoothing.
    """
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                xc, yc, zc = grid.get_cell_position(i, j, k)
                
                dx = xc - xp
                dy = yc - yp
                dz = zc - zp
                r = np.sqrt(dx**2 + dy**2 + dz**2)
                
                if r < smooth_radius:
                    potential[i, j, k] = -mass / smooth_radius


def compute_star_potential(
    potential,
    grid: 'Grid',
    star_mass: float = 1.0,
):
    """
    Compute gravitational potential from the central star.
    
    Args:
        potential: Potential field array (modified in place)
        grid: Grid object
        star_mass: Mass of the central star
    """
    potential = ensure_tensor(potential)
    
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    
    if HAS_TORCH and isinstance(potential, torch.Tensor):
        _compute_star_potential_torch(potential, grid, star_mass, nx, ny, nz)
    else:
        _compute_star_potential_numpy(potential, grid, star_mass, nx, ny, nz)


def _compute_star_potential_torch(potential, grid, star_mass, nx, ny, nz):
    """
    PyTorch/GPU implementation of star potential computation.
    """
    device = potential.device
    dtype = potential.dtype
    
    # Create coordinate arrays based on coordinate system
    if grid.coordsys.name == "CARTESIAN":
        xmed = torch.tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        r = torch.sqrt(xmed*xmed + ymed*ymed + zmed*zmed)
    
    elif grid.coordsys.name == "CYLINDRICAL":
        # Y is radial coordinate
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        z = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        
        r_total = torch.sqrt(r*r + z*z)
        r = r_total
    
    elif grid.coordsys.name == "SPHERICAL":
        # Y is radial coordinate
        r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
    
    # Compute potential (avoid division by zero)
    potential.copy_(torch.where(r > 0, -star_mass / r, torch.zeros_like(potential)))


def _compute_star_potential_numpy(potential, grid, star_mass, nx, ny, nz):
    """
    NumPy implementation of star potential computation.
    """
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Distance from star (at origin)
                xc, yc, zc = grid.get_cell_position(i, j, k)
                r = np.sqrt(xc**2 + yc**2 + zc**2)
                
                if r > 0:
                    potential[i, j, k] = -star_mass / r
                else:
                    potential[i, j, k] = 0.0


def compute_total_potential(
    potential,
    planets,
    grid: 'Grid',
    star_mass: float = 1.0,
    smoothing: float = 0.0,
    hill_softening: bool = True,
):
    """
    Compute total gravitational potential from star and all planets.
    
    Args:
        potential: Potential field array (modified in place)
        planets: List of Planet objects
        grid: Grid object
        star_mass: Mass of the central star
        smoothing: Softening length for planets
        hill_softening: Whether to use Hill radius for softening
    """
    # Initialize with star potential
    compute_star_potential(potential, grid, star_mass)
    
    # Add planet potentials
    potential = ensure_tensor(potential)
    
    for planet in planets:
        planet_pot = torch.zeros_like(potential) if HAS_TORCH and isinstance(potential, torch.Tensor) else np.zeros_like(potential)
        compute_potential(planet_pot, planet, grid, smoothing, hill_softening)
        potential += planet_pot


def compute_hill_radius(planet: 'Planet', star_mass: float = 1.0) -> float:
    """
    Compute Hill radius for a planet.
    
    r_H = a * (M_p / 3*M_star)^(1/3)
    
    Args:
        planet: Planet object
        star_mass: Mass of the central star
    
    Returns:
        Hill radius
    """
    r_planet = np.sqrt(planet.x**2 + planet.y**2 + planet.z**2)
    hill_radius = r_planet * (planet.mass / (3.0 * star_mass)) ** (1.0/3.0)
    return hill_radius