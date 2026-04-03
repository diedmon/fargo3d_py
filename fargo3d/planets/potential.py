"""
Gravitational potential module for FARGO3D Python.

Translated from: potential.c, compute_star.c
"""

import numpy as np
from typing import TYPE_CHECKING, Iterable

from ..gpu_utils import HAS_TORCH

if HAS_TORCH:
    import torch

if TYPE_CHECKING:
    from ..core.grid import Grid
    from .system import Planet, PlanetarySystem


def _is_torch_array(array) -> bool:
    return HAS_TORCH and isinstance(array, torch.Tensor)


def _planet_iter(planets) -> Iterable['Planet']:
    if hasattr(planets, "planets"):
        return planets.planets
    return planets


def _planet_mass_taper(physical_time: float, mass_taper: float) -> float:
    if mass_taper == 0.0:
        return 1.0
    if physical_time >= mass_taper:
        return 1.0
    return 0.5 * (1.0 - np.cos(np.pi * physical_time / mass_taper))


def _planet_softening(
    planet: 'Planet',
    aspect_ratio: float,
    flaring_index: float,
    thickness_smoothing: float,
    roche_smoothing: float,
    star_mass: float,
    reference_radius: float,
) -> float:
    planetdistance = np.sqrt(planet.x * planet.x + planet.y * planet.y + planet.z * planet.z)
    if roche_smoothing != 0.0:
        roche = planetdistance * (planet.mass / (3.0 * star_mass)) ** (1.0 / 3.0)
        return roche * roche_smoothing
    return (
        aspect_ratio
        * (planetdistance / reference_radius) ** flaring_index
        * planetdistance
        * thickness_smoothing
    )


def _coordinate_mesh_numpy(grid: 'Grid'):
    if grid.coordsys.name == "CARTESIAN":
        xc = grid.xmed[:, None, None]
        yc = grid.ymed[None, :, None]
        zc = grid.zmed[None, None, :]
        return xc, yc, zc

    if grid.coordsys.name == "CYLINDRICAL":
        phi = grid.xmed[:, None, None]
        r = grid.ymed[None, :, None]
        z = grid.zmed[None, None, :]
        return r * np.cos(phi), r * np.sin(phi), z

    phi = grid.xmed[:, None, None]
    r = grid.ymed[None, :, None]
    theta = grid.zmed[None, None, :]
    sint = np.sin(theta)
    return r * sint * np.cos(phi), r * sint * np.sin(phi), r * np.cos(theta)


def _coordinate_mesh_torch(grid: 'Grid', device, dtype):
    if grid.coordsys.name == "CARTESIAN":
        xc = torch.as_tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        yc = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zc = torch.as_tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        return xc, yc, zc

    if grid.coordsys.name == "CYLINDRICAL":
        phi = torch.as_tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
        r = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        z = torch.as_tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        return r * torch.cos(phi), r * torch.sin(phi), z

    phi = torch.as_tensor(grid.xmed, device=device, dtype=dtype).view(-1, 1, 1)
    r = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
    theta = torch.as_tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
    sint = torch.sin(theta)
    return r * sint * torch.cos(phi), r * sint * torch.sin(phi), r * torch.cos(theta)


def compute_potential(
    potential,
    planet: 'Planet',
    grid: 'Grid',
    smoothing: float = 0.0,
    gravitational_constant: float = 1.0,
    planet_mass: float = None,
):
    """
    Compute the softened potential from one planet on the full mesh.
    """
    mass = planet.mass if planet_mass is None else planet_mass

    if _is_torch_array(potential):
        device = potential.device
        dtype = potential.dtype
        xc, yc, zc = _coordinate_mesh_torch(grid, device, dtype)
        dist2 = (xc - planet.x) ** 2 + (yc - planet.y) ** 2 + (zc - planet.z) ** 2
        potential.copy_(-gravitational_constant * mass / torch.sqrt(dist2 + smoothing * smoothing))
        return

    xc, yc, zc = _coordinate_mesh_numpy(grid)
    dist2 = (xc - planet.x) ** 2 + (yc - planet.y) ** 2 + (zc - planet.z) ** 2
    potential[...] = -gravitational_constant * mass / np.sqrt(dist2 + smoothing * smoothing)


def smooth_potential(
    potential,
    grid: 'Grid',
    planet: 'Planet',
    smooth_type: str = 'hill',
):
    """
    Legacy helper kept for compatibility.
    """
    if smooth_type == "none":
        return

    if smooth_type == "hill":
        radius = np.sqrt(planet.x * planet.x + planet.y * planet.y + planet.z * planet.z)
        smooth_radius = 0.6 * radius * (planet.mass / 3.0) ** (1.0 / 3.0)
    else:
        smooth_radius = 0.1

    if _is_torch_array(potential):
        device = potential.device
        dtype = potential.dtype
        xc, yc, zc = _coordinate_mesh_torch(grid, device, dtype)
        dist = torch.sqrt((xc - planet.x) ** 2 + (yc - planet.y) ** 2 + (zc - planet.z) ** 2)
        potential.copy_(torch.where(dist < smooth_radius, torch.full_like(potential, -planet.mass / smooth_radius), potential))
        return

    xc, yc, zc = _coordinate_mesh_numpy(grid)
    dist = np.sqrt((xc - planet.x) ** 2 + (yc - planet.y) ** 2 + (zc - planet.z) ** 2)
    potential[dist < smooth_radius] = -planet.mass / smooth_radius


def compute_star_potential(
    potential,
    grid: 'Grid',
    star_mass: float = 1.0,
    gravitational_constant: float = 1.0,
):
    """
    Compute the default stellar potential exactly like potential.c.
    """
    if _is_torch_array(potential):
        device = potential.device
        dtype = potential.dtype
        if grid.coordsys.name == "SPHERICAL":
            r = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
            star = -gravitational_constant * star_mass / r
        elif grid.coordsys.name == "CYLINDRICAL":
            r = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
            z = torch.as_tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
            star = -gravitational_constant * star_mass / torch.sqrt(r * r + z * z)
        else:
            xc, yc, zc = _coordinate_mesh_torch(grid, device, dtype)
            star = -gravitational_constant * star_mass / torch.sqrt(xc * xc + yc * yc + zc * zc)
        potential.copy_(star.expand_as(potential))
        return

    if grid.coordsys.name == "SPHERICAL":
        star = -gravitational_constant * star_mass / grid.ymed[None, :, None]
    elif grid.coordsys.name == "CYLINDRICAL":
        r = grid.ymed[None, :, None]
        z = grid.zmed[None, None, :]
        star = -gravitational_constant * star_mass / np.sqrt(r * r + z * z)
    else:
        xc, yc, zc = _coordinate_mesh_numpy(grid)
        star = -gravitational_constant * star_mass / np.sqrt(xc * xc + yc * yc + zc * zc)
    potential[...] = np.broadcast_to(star, potential.shape)


def compute_total_potential(
    potential,
    planets,
    grid: 'Grid',
    params=None,
    physical_time: float = 0.0,
    star_mass: float = 1.0,
):
    """
    Compute the total potential from the star and planets following potential.c.
    """
    if params is not None:
        star_mass = params.get("MSTAR", star_mass)
        gravitational_constant = params.get("G", 1.0)
        aspect_ratio = params.get("ASPECTRATIO", 0.05)
        flaring_index = params.get("FLARINGINDEX", 0.0)
        thickness_smoothing = params.get("THICKNESSSMOOTHING", 0.0)
        roche_smoothing = params.get("ROCHESMOOTHING", 0.0)
        reference_radius = params.get("R0", 1.0)
        mass_taper = params.get("MASSTAPER", 0.0)
        indirect_term = bool(params.get("INDIRECTTERM", False))
    else:
        gravitational_constant = 1.0
        aspect_ratio = 0.05
        flaring_index = 0.0
        thickness_smoothing = 0.0
        roche_smoothing = 0.0
        reference_radius = 1.0
        mass_taper = 0.0
        indirect_term = False

    compute_star_potential(
        potential,
        grid,
        star_mass=star_mass,
        gravitational_constant=gravitational_constant,
    )

    taper = _planet_mass_taper(physical_time, mass_taper)
    planet_list = list(_planet_iter(planets))
    if not planet_list:
        return

    if _is_torch_array(potential):
        device = potential.device
        dtype = potential.dtype
        xc, yc, zc = _coordinate_mesh_torch(grid, device, dtype)
        zeros = torch.zeros_like(potential)
    else:
        xc, yc, zc = _coordinate_mesh_numpy(grid)
        zeros = np.zeros_like(potential)

    for planet in planet_list:
        effective_mass = planet.mass * taper
        smoothing = _planet_softening(
            planet,
            aspect_ratio=aspect_ratio,
            flaring_index=flaring_index,
            thickness_smoothing=thickness_smoothing,
            roche_smoothing=roche_smoothing,
            star_mass=star_mass,
            reference_radius=reference_radius,
        )

        compute_potential(
            zeros,
            planet,
            grid,
            smoothing=smoothing,
            gravitational_constant=gravitational_constant,
            planet_mass=effective_mass,
        )
        potential += zeros

        if indirect_term:
            planetdistance = np.sqrt(planet.x * planet.x + planet.y * planet.y + planet.z * planet.z)
            if planetdistance > 0.0:
                coeff = gravitational_constant * effective_mass / (planetdistance ** 3)
                potential += coeff * (xc * planet.x + yc * planet.y + zc * planet.z)


def compute_hill_radius(planet: 'Planet', star_mass: float = 1.0) -> float:
    """Compute the Hill radius of a planet."""
    r_planet = np.sqrt(planet.x * planet.x + planet.y * planet.y + planet.z * planet.z)
    return r_planet * (planet.mass / (3.0 * star_mass)) ** (1.0 / 3.0)
