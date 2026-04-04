"""
Monitoring module for FARGO3D Python.

Translated from: monitor.c, mon_dens.c, mon_momx.c, mon_momy.c, mon_momz.c,
                 mon_torque.c, mon_reynolds.c, mon_maxwell.c

This module handles monitoring and diagnostics during simulation.
"""

import numpy as np
from typing import List, Optional, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid


class Monitor:
    """
    Class for monitoring simulation quantities.
    
    Translated from monitor.c.
    """
    
    def __init__(self, grid: 'Grid', output_file: str = "monitor.dat"):
        """
        Initialize monitor.
        
        Args:
            grid: Grid object
            output_file: Output file for monitoring data
        """
        self.grid = grid
        self.output_file = output_file
        
        # Monitoring flags
        self.monitor_mass = True
        self.monitor_momentum = True
        self.monitor_energy = True
        self.monitor_torque = False
        self.monitor_reynolds = False
        self.monitor_maxwell = False
        
        # Initialize output file
        self._init_output_file()
    
    def _init_output_file(self):
        """Initialize the monitoring output file."""
        with open(self.output_file, 'w') as f:
            f.write("# FARGO3D Python Monitoring Output\n")
            f.write("# Time Mass MaxDensity MomX MomY MomZ")
            if self.monitor_torque:
                f.write(" Torque")
            if self.monitor_reynolds:
                f.write(" ReynoldsStress")
            if self.monitor_maxwell:
                f.write(" MaxwellStress")
            f.write("\n")
    
    def monitor(
        self,
        fluids: List['Fluid'],
        physical_time: float,
    ):
        """
        Perform monitoring for all fluids.
        
        Args:
            fluids: List of Fluid objects
            physical_time: Current simulation time
        """
        # Compute quantities for each fluid
        for fluid in fluids:
            mass = monitor_density(fluid, self.grid)
            mom_x, mom_y, mom_z = monitor_momentum(fluid, self.grid)
            
            # Write to file
            with open(self.output_file, 'a') as f:
                f.write(f"{physical_time:.6e} {mass:.6e} {np.max(fluid.density.data):.6e} ")
                f.write(f"{mom_x:.6e} {mom_y:.6e} {mom_z:.6e}\n")


def monitor_density(fluid: 'Fluid', grid: 'Grid') -> float:
    """
    Monitor total mass.
    
    Translated from mon_dens.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
    
    Returns:
        Total mass
    """
    density = fluid.density.numpy()
    
    # Compute total mass: sum(rho * dV)
    total_mass = 0.0
    for i in range(grid.nx):
        for j in range(grid.ny):
            for k in range(grid.nz):
                dV = grid.get_volume(i, j, k)
                total_mass += density[i, j, k] * dV
    
    return total_mass


def monitor_momentum(
    fluid: 'Fluid',
    grid: 'Grid',
) -> tuple:
    """
    Monitor total momentum.
    
    Translated from mon_momx.c, mon_momy.c, mon_momz.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
    
    Returns:
        Tuple of (mom_x, mom_y, mom_z)
    """
    density = fluid.density.numpy()
    vx = fluid.vx.numpy()
    vy = fluid.vy.numpy()
    vz = fluid.vz.numpy()
    
    mom_x = 0.0
    mom_y = 0.0
    mom_z = 0.0
    
    for i in range(grid.nx):
        for j in range(grid.ny):
            for k in range(grid.nz):
                dV = grid.get_volume(i, j, k)
                rho = density[i, j, k]
                
                mom_x += rho * vx[i, j, k] * dV
                mom_y += rho * vy[i, j, k] * dV
                mom_z += rho * vz[i, j, k] * dV
    
    return (mom_x, mom_y, mom_z)


def monitor_torque(
    fluid: 'Fluid',
    grid: 'Grid',
    planet_x: float,
    planet_y: float,
    planet_mass: float,
    planet_z: float = 0.0,
    params=None,
) -> float:
    """
    Monitor torque on planet from disk.
    
    Translated from mon_torque.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        planet_x: Planet X position
        planet_y: Planet Y position
        planet_mass: Planet mass (unused, kept for compatibility)
        planet_z: Planet Z position
        params: Optional parameter set for smoothing/G settings
    
    Returns:
        Total torque
    """
    density = fluid.density.numpy()

    gravitational_constant = 1.0 if params is None else params.get("G", 1.0)
    aspect_ratio = 0.05 if params is None else params.get("ASPECTRATIO", 0.05)
    flaring_index = 0.0 if params is None else params.get("FLARINGINDEX", 0.0)
    thickness_smoothing = 0.0 if params is None else params.get("THICKNESSSMOOTHING", 0.0)
    reference_radius = 1.0 if params is None else params.get("R0", 1.0)
    rplanet = np.sqrt(planet_x**2 + planet_y**2 + planet_z**2)
    rsmoothing = (
        aspect_ratio
        * thickness_smoothing
        * (rplanet / (reference_radius + 1e-30)) ** flaring_index
        * rplanet
    )
    rsm2 = rsmoothing * rsmoothing

    total_torque = 0.0

    for i in range(grid.nx):
        for j in range(grid.ny):
            for k in range(grid.nz):
                x, y, z = grid.get_cell_position(i, j, k)

                dx = x - planet_x
                dy = y - planet_y
                dz = z - planet_z
                dV = grid.get_volume(i, j, k)
                cellmass = density[i, j, k] * dV
                dist2 = dx**2 + dy**2 + dz**2 + rsm2
                distance = np.sqrt(dist2)
                inv_dist3 = gravitational_constant * cellmass / (dist2 * distance + 1e-30)
                fxi = dx * inv_dist3
                fyi = dy * inv_dist3
                total_torque += planet_x * fyi - planet_y * fxi

    return total_torque


def monitor_reynolds_stress(
    fluid: 'Fluid',
    grid: 'Grid',
) -> float:
    """
    Monitor Reynolds stress.
    
    Translated from mon_reynolds.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
    
    Returns:
        Reynolds stress
    """
    density = fluid.density.numpy()
    vx = fluid.vx.numpy()
    vy = fluid.vy.numpy()
    
    # Compute azimuthal averages
    vx_med = np.mean(vx, axis=0)
    vy_med = np.mean(vy, axis=0)
    
    # Compute Reynolds stress: <rho * dvx * dvy>
    stress = 0.0
    for i in range(grid.nx):
        for j in range(grid.ny):
            for k in range(grid.nz):
                dvx = vx[i, j, k] - vx_med[j, k]
                dvy = vy[i, j, k] - vy_med[j, k]
                stress += density[i, j, k] * dvx * dvy
    
    stress /= (grid.nx * grid.ny * grid.nz)
    
    return stress


def monitor_maxwell_stress(
    fluid: 'Fluid',
    grid: 'Grid',
    bx: np.ndarray,
    by: np.ndarray,
) -> float:
    """
    Monitor Maxwell stress (for MHD).
    
    Translated from mon_maxwell.c.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        bx: Bx field
        by: By field
    
    Returns:
        Maxwell stress
    """
    # Compute azimuthal averages
    bx_med = np.mean(bx, axis=0)
    by_med = np.mean(by, axis=0)
    
    # Compute Maxwell stress: -<dBx * dBy>
    stress = 0.0
    for i in range(grid.nx):
        for j in range(grid.ny):
            for k in range(grid.nz):
                dbx = bx[i, j, k] - bx_med[j, k]
                dby = by[i, j, k] - by_med[j, k]
                stress -= dbx * dby
    
    stress /= (grid.nx * grid.ny * grid.nz)
    
    return stress


@jit(nopython=True, parallel=True)
def compute_total_mass_kernel(
    density: np.ndarray,
    volume: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
) -> float:
    """
    JIT-compiled kernel for computing total mass.
    """
    total = 0.0
    for i in prange(nx):
        for j in prange(ny):
            for k in prange(nz):
                total += density[i, j, k] * volume[i, j, k]
    return total


@jit(nopython=True, parallel=True)
def compute_momentum_kernel(
    density: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    volume: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
) -> tuple:
    """
    JIT-compiled kernel for computing momentum.
    """
    mom_x = 0.0
    mom_y = 0.0
    mom_z = 0.0
    
    for i in prange(nx):
        for j in prange(ny):
            for k in prange(nz):
                dV = volume[i, j, k]
                rho = density[i, j, k]
                
                mom_x += rho * vx[i, j, k] * dV
                mom_y += rho * vy[i, j, k] * dV
                mom_z += rho * vz[i, j, k] * dV
    
    return (mom_x, mom_y, mom_z)
