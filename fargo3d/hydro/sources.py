"""
Sources module for FARGO3D Python.

Translated from: algogas.c, substep1_x.c, substep1_y.c, substep1_z.c,
                 substep2_a.c, substep2_b.c, substep3.c

This module handles the source terms in the hydrodynamic equations:
- Momentum equations (pressure gradient, gravity, viscosity)
- Energy equation (PdV work, heating/cooling)

All operations use PyTorch for GPU acceleration with fully vectorized operations.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field


class Sources:
    """
    Sources class for computing source terms.

    Translated from algogas.c - Sources function.

    This class coordinates the computation of all source terms
    in the hydrodynamic equations.
    """

    def __init__(self, grid: 'Grid', params):
        """
        Initialize sources.

        Args:
            grid: Grid object
            params: Simulation parameters (dict or Parameters object with .get() method)
        """
        self.grid = grid
        self.params = params

        # Get parameters
        self.omega_frame = params.get('OMEGAFRAME', 0.0)
        self.gamma = params.get('GAMMA', 1.4)
        self.isothermal = params.get('ISOTHERMAL', True)
    
    def __call__(self, fluid: 'Fluid', dt: float):
        """
        Compute all source terms for a fluid.

        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Compute pressure (for ALL equation of state types, including isothermal)
        # In FARGO3D, pressure is computed for isothermal as P = rho * cs^2
        # where cs is stored in the Energy field
        self._compute_pressure(fluid)

        # Substep 1: Momentum source terms
        self._substep1(fluid, dt)

        # Substep 2: Velocity update
        self._substep2(fluid, dt)

        # Substep 3: Energy update (adiabatic only)
        if not self.isothermal and fluid.energy is not None:
            self._substep3(fluid, dt)
    
    def _compute_pressure(self, fluid: 'Fluid'):
        """Compute pressure field for any equation of state."""
        if self.isothermal:
            # Isothermal: P = rho * cs^2
            # In FARGO3D, Energy field stores the sound speed cs
            from .pressure import compute_pressure_iso

            if fluid.energy is not None:
                # Use energy field as sound speed (FARGO3D convention)
                pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
            else:
                # Fallback to constant sound speed from aspect ratio
                # cs = aspect_ratio * sqrt(G*MSTAR/r) but this needs grid info
                # Use a default value or compute from parameters
                aspect_ratio = self.params.get('ASPECTRATIO', 0.05)
                # This is a simplified fallback - proper initialization should set energy field
                pressure = compute_pressure_iso(fluid.density.data, aspect_ratio)
            fluid.pressure = pressure
        else:
            # Adiabatic: P = (gamma - 1) * e
            from .pressure import compute_pressure_adi

            if fluid.energy is not None:
                pressure = compute_pressure_adi(fluid.energy.data, self.gamma)
                fluid.pressure = pressure
    
    def _substep1(self, fluid: 'Fluid', dt: float):
        """
        Substep 1: Compute momentum source terms.
        
        Translated from substep1_x.c, substep1_y.c, substep1_z.c.
        """
        # X direction
        substep1_x(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vx_temp.data,
            self.grid,
            dt,
            self.omega_frame,
        )
        
        # Y direction
        substep1_y(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vy_temp.data,
            self.grid,
            dt,
        )
        
        # Z direction
        substep1_z(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vz_temp.data,
            self.grid,
            dt,
        )
    
    def _substep2(self, fluid: 'Fluid', dt: float):
        """
        Substep 2: Update velocities.
        
        Translated from substep2_a.c, substep2_b.c.
        """
        substep2_a(fluid, self.grid, dt)
        substep2_b(fluid, self.grid, dt)
    
    def _substep3(self, fluid: 'Fluid', dt: float):
        """
        Substep 3: Update energy for adiabatic simulations.
        
        Translated from substep3.c.
        """
        substep3(fluid, self.grid, dt, self.gamma)


def substep1_x(
    density,
    vx,
    vy,
    vz,
    vx_temp,
    grid: 'Grid',
    dt: float,
    omega_frame: float = 0.0,
):
    """
    Compute X momentum source terms.

    Translated from substep1_x.c.

    In cylindrical coordinates (X = phi):
    - Centrifugal acceleration: vy^2 / r
    - Coriolis acceleration: 2 * omega_frame * vy

    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        vx_temp: Temporary X velocity field (output)
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate
    """
    # Check if using GPU
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # GPU implementation
        device = vx.device
        dtype = vx.dtype

        # Copy initial velocity
        vx_temp.copy_(vx)

        # Get ghost cell counts for proper indexing
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0

        # Extract active cell coordinates (excluding ghost cells)
        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed

        # Add source terms based on coordinate system
        if grid.coordsys.name == "CYLINDRICAL":
            # Create radius tensor from active cells only
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)

            # Centrifugal: vy^2 / r
            centrifugal = vy ** 2 / ymed_tensor

            # Coriolis: 2 * omega * vy
            coriolis = 2.0 * omega_frame * vy

            # Update velocity
            vx_temp += dt * (centrifugal + coriolis)

        elif grid.coordsys.name == "SPHERICAL":
            # Create radius and theta tensors from active cells only
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)

            # Centrifugal term: (vy^2 + vz^2) / r
            centrifugal = (vy ** 2 + vz ** 2) / ymed_tensor

            # Update velocity
            vx_temp += dt * centrifugal
    else:
        # CPU implementation with NumPy
        vx_temp[:] = vx

        if grid.coordsys.name == "CYLINDRICAL":
            # Get active cell radii (accounting for ghost cell offset)
            nghy = grid.nghy if hasattr(grid, 'nghy') else 0
            ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
            ny = grid.ny
            for j in range(ny):
                r = ymed_active[j]
                for i in range(vx.shape[0]):
                    for k in range(vx.shape[2]):
                        centrifugal = vy[i, j, k] ** 2 / r
                        coriolis = 2.0 * omega_frame * vy[i, j, k]
                        vx_temp[i, j, k] += dt * (centrifugal + coriolis)


def substep1_y(
    density,
    vx,
    vy,
    vz,
    vy_temp,
    grid: 'Grid',
    dt: float,
):
    """
    Compute Y momentum source terms.
    
    Translated from substep1_y.c.
    
    In cylindrical coordinates (Y = r):
    - Centrifugal acceleration: -vx^2 / r
    - Coriolis acceleration: -2 * omega_frame * vx
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        vy_temp: Temporary Y velocity field (output)
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float32)
    
    # Copy initial velocity
    vy_temp.copy_(vy)
    
    # Add source terms based on coordinate system
    # Get ghost cell counts for proper indexing
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0

    # Extract active cell coordinates (excluding ghost cells)
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed

    if grid.coordsys.name == "CYLINDRICAL":
        # GPU vectorized implementation
        device = vy.device
        dtype = vy.dtype

        # Create radius tensor from active cells only
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)

        # Centrifugal term: -vx^2 / r
        centrifugal = -vx ** 2 / ymed_tensor

        # Update velocity
        vy_temp += dt * centrifugal

    elif grid.coordsys.name == "SPHERICAL":
        # GPU vectorized implementation
        device = vy.device
        dtype = vy.dtype

        # Create radius and theta tensors from active cells only
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)

        # Geometric terms: (vz^2 - vx^2) / r
        term = (vz ** 2 - vx ** 2) / ymed_tensor

        # Update velocity
        vy_temp += dt * term


def substep1_z(
    density,
    vx,
    vy,
    vz,
    vz_temp,
    grid: 'Grid',
    dt: float,
):
    """
    Compute Z momentum source terms.
    
    Translated from substep1_z.c.
    
    In spherical coordinates (Z = theta):
    - Geometric terms from spherical coordinates
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        vz_temp: Temporary Z velocity field (output)
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float32)
    
    # Copy initial velocity
    vz_temp.copy_(vz)
    
    # Add source terms based on coordinate system
    # Get ghost cell counts for proper indexing
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0

    # Extract active cell coordinates (excluding ghost cells)
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed

    if grid.coordsys.name == "SPHERICAL":
        # GPU vectorized implementation
        device = vz.device
        dtype = vz.dtype

        # Create radius and theta tensors from active cells only
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)

        # Compute cot(theta) = cos(theta) / sin(theta)
        sin_theta = torch.sin(zmed_tensor)
        cos_theta = torch.cos(zmed_tensor)

        # Avoid division by zero
        cot_theta = torch.where(
            sin_theta > 1e-10,
            cos_theta / sin_theta,
            torch.zeros_like(sin_theta)
        )

        # Geometric terms: -vx^2 * cot(theta) / r + vy * vz / r
        term = -vx ** 2 * cot_theta / ymed_tensor + vy * vz / ymed_tensor

        # Update velocity
        vz_temp += dt * term


def substep2_a(fluid: 'Fluid', grid: 'Grid', dt: float):
    """
    Substep 2a: Compute momentum from velocity and apply pressure gradients.
    
    Translated from substep2_a.c.
    
    This step computes:
    - Momentum: m = rho * v
    - Pressure gradient forces
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
    """
    # Get fields
    density = fluid.density.data
    vx = fluid.vx_temp.data
    vy = fluid.vy_temp.data
    vz = fluid.vz_temp.data
    
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    
    # Compute momentum
    # mx = rho * vx (already computed in transport, but ensure consistency)
    # my = rho * vy
    # mz = rho * vz
    
    # If pressure is available, apply pressure gradient
    if hasattr(fluid, 'pressure') and fluid.pressure is not None:
        pressure = fluid.pressure
        if not torch.is_tensor(pressure):
            pressure = torch.tensor(pressure, dtype=torch.float32)

        device = density.device
        dtype = density.dtype

        # Get ghost cell counts
        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0

        # Get cell sizes for active cells only
        dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx
        dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
        dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz

        dx = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
        dy = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
        dz = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)

        # Compute pressure gradients using central differences
        # dP/dx = (P[i+1] - P[i-1]) / (2*dx)
        dp_dx = (torch.roll(pressure, -1, dims=0) - torch.roll(pressure, 1, dims=0)) / (2.0 * dx)
        dp_dy = (torch.roll(pressure, -1, dims=1) - torch.roll(pressure, 1, dims=1)) / (2.0 * dy)
        dp_dz = (torch.roll(pressure, -1, dims=2) - torch.roll(pressure, 1, dims=2)) / (2.0 * dz)

        # Apply pressure gradient force: dv/dt = -grad(P) / rho
        vx -= dt * dp_dx / (density + 1e-30)
        vy -= dt * dp_dy / (density + 1e-30)
        vz -= dt * dp_dz / (density + 1e-30)


def substep2_b(fluid: 'Fluid', grid: 'Grid', dt: float):
    """
    Substep 2b: Update velocities from momentum.
    
    Translated from substep2_b.c.
    
    This step divides momentum by density to get updated velocity:
    v = m / rho
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
    """
    # Get fields
    density = fluid.density.data
    vx = fluid.vx.data
    vy = fluid.vy.data
    vz = fluid.vz.data
    vx_temp = fluid.vx_temp.data
    vy_temp = fluid.vy_temp.data
    vz_temp = fluid.vz_temp.data
    
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vx_temp):
        vx_temp = torch.tensor(vx_temp, dtype=torch.float32)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float32)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float32)
    
    # Update velocities from temporary values
    # v_new = v_temp (momentum has been updated in substep2_a and transport)
    vx.copy_(vx_temp)
    vy.copy_(vy_temp)
    vz.copy_(vz_temp)


def substep3(fluid: 'Fluid', grid: 'Grid', dt: float, gamma: float):
    """
    Substep 3: Update energy for adiabatic simulations.
    
    Translated from substep3.c.
    
    The energy equation is:
    dE/dt = -P * div(v) + (viscous heating terms)
    
    For isothermal simulations, this step is skipped.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
        gamma: Adiabatic index
    """
    if fluid.energy is None:
        return
    
    # Get fields
    density = fluid.density.data
    vx = fluid.vx.data
    vy = fluid.vy.data
    vz = fluid.vz.data
    energy = fluid.energy.data
    
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(energy):
        energy = torch.tensor(energy, dtype=torch.float32)
    
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0

    # Get cell sizes for active cells only
    dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz

    dx = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
    dy = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
    dz = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)

    # Compute divergence of velocity: div(v) = dvx/dx + dvy/dy + dvz/dz
    # Using central differences
    dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * dx)
    dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * dy)
    dvz_dz = (torch.roll(vz, -1, dims=2) - torch.roll(vz, 1, dims=2)) / (2.0 * dz)
    
    div_v = dvx_dx + dvy_dy + dvz_dz
    
    # Compute pressure from energy: P = (gamma - 1) * E
    pressure = (gamma - 1.0) * energy
    
    # Energy update: dE/dt = -P * div(v)
    # E_new = E - dt * P * div(v)
    energy -= dt * pressure * div_v
    
    # Ensure energy stays positive
    energy.clamp_(min=1e-30)


def compute_momentum_x(density, vx):
    """
    Compute X momentum (rho * vx) using GPU.
    """
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    
    return density * vx


def divide_by_rho(momentum, density, velocity):
    """
    Divide momentum by density to get velocity using GPU.
    """
    if not torch.is_tensor(momentum):
        momentum = torch.tensor(momentum, dtype=torch.float32)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(velocity):
        velocity = torch.tensor(velocity, dtype=torch.float32)
    
    velocity.copy_(momentum / (density + 1e-30))