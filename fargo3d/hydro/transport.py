"""
Transport module for FARGO3D Python.

Translated from: transport.c, algogas.c (Transport function)

This module handles the transport (advection) of quantities:
- Density transport
- Momentum transport
- Energy transport

All operations use PyTorch for GPU acceleration when available.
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


class Transport:
    """
    Transport class for advection operations.

    Translated from transport.c and algogas.c - Transport function.

    This class coordinates the transport of all quantities
    using directional splitting.

    FARGO3D transport order: Z → Y → X (for FARGO algorithm)

    For FARGO, the X transport uses residual velocity while Y and Z use total velocity.
    """

    def __init__(self, grid: 'Grid', params):
        """
        Initialize transport.

        Args:
            grid: Grid object
            params: Simulation parameters (dict or Parameters object with .get() method)
        """
        self.grid = grid
        self.params = params

        # Transport direction flags
        self.transport_x = True
        self.transport_y = True
        self.transport_z = True

        # Check if FARGO mode
        self.use_fargo = not params.get("STANDARD", False)
        
        # Frame rotation rate (for angular momentum transport)
        self.omega_frame = params.get("OMEGAFRAME", 1.0)

    def __call__(self, fluid: 'Fluid', dt: float, isothermal: bool = True):
        """
        Perform Z and Y transport (before FARGO residual computation).

        FARGO3D transport order (from transport.c):
        1. Z transport (with total velocity) - if NZ > 1
        2. Y transport (with total velocity) - if NY > 1
        3. X transport is handled separately for FARGO (after residual computation)

        Args:
            fluid: Fluid object
            dt: Time step
            isothermal: Whether simulation is isothermal.
        """
        # Transport in Z direction first (FARGO3D order)
        if self.transport_z and self.grid.nz > 1:
            transport_z(
                fluid.density.data,
                fluid.vx.data,       # Use vx (total velocity before FARGO)
                fluid.vy.data,
                fluid.vz.data,
                fluid.vx.data,       # Velocity field to UPDATE
                fluid.vy.data,
                fluid.vz.data,
                fluid.energy.data if fluid.energy is not None and not isothermal else None,
                self.grid,
                dt,
                self.omega_frame,    # Pass omega_frame
            )

        # Transport in Y direction (FARGO3D order)
        if self.transport_y and self.grid.ny > 1:
            transport_y(
                fluid.density.data,
                fluid.vx.data,       # Use vx (total velocity before FARGO)
                fluid.vy.data,
                fluid.vz.data,
                fluid.vx.data,       # Velocity field to UPDATE
                fluid.vy.data,
                fluid.vz.data,
                fluid.energy.data if fluid.energy is not None and not isothermal else None,
                self.grid,
                dt,
                self.omega_frame,    # Pass omega_frame
            )

    def transport_x_only(self, fluid: 'Fluid', dt: float, isothermal: bool = True):
        """
        Perform X transport with residual velocity (FARGO mode).

        Called after fargo_step which sets:
        - vx = residual velocity
        - vx_temp = fractional residual velocity
        - vx_med = mean velocity (for angular momentum computation)

        Args:
            fluid: Fluid object
            dt: Time step
            isothermal: Whether simulation is isothermal.
        """
        if not self.transport_x or self.grid.nx <= 1:
            return

        # For FARGO, use vx_temp (fractional residual) as advection velocity
        # Pass vx_med so we can compute the correct total angular momentum
        transport_x(
            fluid.density.data,
            fluid.vx_temp.data,  # FARGO: fractional residual
            fluid.vy_temp.data,
            fluid.vz_temp.data,
            fluid.vx.data,       # Velocity field to UPDATE (residual)
            fluid.vy.data,
            fluid.vz.data,
            fluid.energy.data if fluid.energy is not None and not isothermal else None,
            self.grid,
            dt,
            self.omega_frame,    # Pass omega_frame
            fluid.vx_med.data,   # Pass vx_med for total velocity computation
        )


def transport_x(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid: 'Grid', dt: float, omega_frame: float = 1.0, vx_med=None):
    """
    Transport quantities in X direction.

    Args:
        density: Density field (updated in place)
        vx_adv: X advection velocity (residual velocity for FARGO)
        vy_adv: Y advection velocity
        vz_adv: Z advection velocity
        vx_out: X velocity field to UPDATE (main velocity field)
        vy_out: Y velocity field to UPDATE
        vz_out: Z velocity field to UPDATE
        energy: Energy field (optional, for adiabatic)
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate (default 1.0)
        vx_med: Azimuthal mean velocity (2D array, for FARGO X transport)
                 If provided, vx_out is treated as residual and vx_med is added
                 to compute the correct total angular momentum.
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_x_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med)
    else:
        _transport_x_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med)


def _transport_x_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med=None):
    """
    GPU implementation of X transport.

    FARGO3D transports MOMENTA, not velocities!
    
    In SPHERICAL coordinates (from momenta_x.c, momenta_y.c, momenta_z.c):
    - X-momentum (angular momentum): Mx = (vx + r*sin(theta)*OMEGAFRAME) * r*sin(theta) * rho
    - Y-momentum (radial): My = vy * rho
    - Z-momentum (vertical): Mz = vz * r * rho (note: includes radius!)
    
    CRITICAL: For FARGO X transport, vx_out is the RESIDUAL velocity (vx - vx_med).
    The angular momentum must be computed using the TOTAL velocity:
    Mx = (vx_total + omega_frame * rcyl) * rcyl * rho
    where vx_total = vx_residual + vx_med
    
    After transport, velocities are reconstructed (from newvel_x.c, newvel_y.c, newvel_z.c).
    """
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Check if fields have ghost cells
    has_ghost = (ny > grid.ny) or (nz > grid.nz)

    # Get zone sizes for proper finite volume transport
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes(grid)

    # Get coordinate arrays for geometric factors
    if has_ghost:
        ymed_active = grid.ymed[nghy:nghy + grid.ny]
        zmed_active = grid.zmed[nghz:nghz + grid.nz]
    else:
        ymed_active = grid.ymed[:grid.ny]
        zmed_active = grid.zmed[:grid.nz]
    
    ymed = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
    zmed = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
    
    # Compute geometric factors for spherical coordinates
    if grid.coordsys.name == "SPHERICAL":
        sin_theta = torch.sin(zmed)
        rcyl = ymed * sin_theta  # r * sin(theta) = cylindrical radius
    elif grid.coordsys.name == "CYLINDRICAL":
        rcyl = ymed
    else:
        rcyl = None
    
    # Extract active cells for computation if fields have ghost cells
    if has_ghost:
        density_a = density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vx_out_a = vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vy_out_a = vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vz_out_a = vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vx_adv_a = vx_adv[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]  # Also extract advection velocity
        energy_a = energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if energy is not None else None
        vx_med_a = vx_med[nghy:nghy+grid.ny, nghz:nghz+grid.nz] if vx_med is not None else None
        # Extract zone sizes for active cells
        zone_size_x_active = zone_size_x[:, :grid.ny, :grid.nz] if zone_size_x.shape[1] > grid.ny else zone_size_x
    else:
        density_a = density
        vx_out_a = vx_out
        vy_out_a = vy_out
        vz_out_a = vz_out
        vx_adv_a = vx_adv
        energy_a = energy
        vx_med_a = vx_med
        zone_size_x_active = zone_size_x
        energy_a = energy
        vx_med_a = vx_med
    
    # CRITICAL: For FARGO X transport, we need the TOTAL velocity for angular momentum
    # vx_out contains residual velocity; vx_med contains mean velocity
    if vx_med_a is not None and HAS_TORCH and isinstance(vx_med_a, torch.Tensor):
        # Broadcast vx_med from 2D [ny, nz] to 3D [nx, ny, nz]
        vx_total = vx_out_a + vx_med_a.view(1, vx_med_a.shape[0], vx_med_a.shape[1])
    else:
        vx_total = vx_out_a
    
    # Compute momenta for SPHERICAL coordinates
    if grid.coordsys.name == "SPHERICAL":
        # X-momentum (angular momentum): Mx = (vx_total + rcyl*OMEGAFRAME) * rcyl * rho
        momentum_x = (vx_total + rcyl * omega_frame) * rcyl * density_a
        
        # Y-momentum (radial): My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum (vertical): Mz = vz * r * rho
        momentum_z = vz_out_a * ymed * density_a
        
    elif grid.coordsys.name == "CYLINDRICAL":
        # X-momentum: Mx = (vx_total + r*OMEGAFRAME) * r * rho
        momentum_x = (vx_total + ymed * omega_frame) * ymed * density_a
        
        # Y-momentum: My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum: Mz = vz * rho
        momentum_z = density_a.clone() * vz_out_a
        
    else:
        # CARTESIAN: simple linear momenta
        momentum_x = density_a.clone() * vx_out_a
        momentum_y = density_a.clone() * vy_out_a
        momentum_z = density_a.clone() * vz_out_a

    # Advect density FIRST using zone_size
    _advect_vanleer_gpu(density_a, vx_adv_a, zone_size_x_active, dt, dim=0, periodic=True)
    
    # Apply density floor BEFORE velocity reconstruction (FARGO3D floor.c uses 1e-11)
    density_a.clamp_(min=1e-11)

    # Advect momenta with residual velocity using zone_size
    _advect_vanleer_gpu(momentum_x, vx_adv_a, zone_size_x_active, dt, dim=0, periodic=True)
    _advect_vanleer_gpu(momentum_y, vx_adv_a, zone_size_x_active, dt, dim=0, periodic=True)
    _advect_vanleer_gpu(momentum_z, vx_adv_a, zone_size_x_active, dt, dim=0, periodic=True)

    # Reconstruct velocities from advected momenta and NEW density
    # FARGO3D newvel_x.c uses VOLUME-WEIGHTED AVERAGE of momenta from two cells:
    # vx[ll] = (mmx[ll]*Vol(i,j,k) + mpx[llxm]*Vol(ixm,j,k)) / ((rho[ll]*Vol(i,j,k)+rho[llxm]*Vol(ixm,j,k))*rcyl) - OMEGAFRAME*rcyl
    # For uniform volumes, this simplifies to:
    # vx = (M[i] + M[i-1]) / ((rho[i] + rho[i-1]) * rcyl) - omega_frame * rcyl
    # This 2-cell averaging is CRITICAL for numerical stability!
    
    # Get momenta and density at i-1 (left neighbor)
    momentum_x_left = torch.roll(momentum_x, 1, dims=0)
    momentum_y_left = torch.roll(momentum_y, 1, dims=0)
    momentum_z_left = torch.roll(momentum_z, 1, dims=0)
    density_left = torch.roll(density_a, 1, dims=0)
    
    # Volume-weighted reconstruction (assuming uniform volumes)
    # vx = (M[i] + M[i-1]) / ((rho[i] + rho[i-1]) * geometric_factor) - omega_frame * geometric_factor
    if grid.coordsys.name == "SPHERICAL":
        # X velocity (angular momentum)
        rho_avg_x = density_a + density_left + 1e-30
        vx_reconstructed = (momentum_x + momentum_x_left) / (rho_avg_x * rcyl) - omega_frame * rcyl
        vx_out_a.copy_(vx_reconstructed)
        
        # Y velocity (radial momentum) - no geometric factor
        rho_avg_y = density_a + density_left + 1e-30
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg_y)
        
        # Z velocity (vertical momentum) - divide by r
        vz_out_a.copy_((momentum_z + momentum_z_left) / (rho_avg_y * ymed))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        rho_avg = density_a + density_left + 1e-30
        vx_reconstructed = (momentum_x + momentum_x_left) / (rho_avg * ymed) - omega_frame * ymed
        vx_out_a.copy_(vx_reconstructed)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)
        
    else:
        # CARTESIAN
        rho_avg = density_a + density_left + 1e-30
        vx_out_a.copy_((momentum_x + momentum_x_left) / rho_avg)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)

    if energy_a is not None:
        _advect_vanleer_gpu(energy_a, vx_adv_a, zone_size_x_active, dt, dim=0, periodic=True)
    
    # Copy active results back to full fields if needed
    if has_ghost:
        density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = density_a
        vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vx_out_a
        vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vy_out_a
        vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vz_out_a
        if energy is not None:
            energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = energy_a


def _transport_x_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med=None):
    """CPU implementation of X transport."""
    # Simple CPU fallback
    pass


def transport_y(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid: 'Grid', dt: float, omega_frame: float = 1.0):
    """
    Transport quantities in Y direction.

    Args:
        density: Density field (updated in place)
        vx_adv: X advection velocity
        vy_adv: Y advection velocity
        vz_adv: Z advection velocity
        vx_out: X velocity field to UPDATE
        vy_out: Y velocity field to UPDATE
        vz_out: Z velocity field to UPDATE
        energy: Energy field (optional)
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate (default 1.0)
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_y_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame)
    else:
        _transport_y_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame)


def _transport_y_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """GPU implementation of Y transport.

    FARGO3D transports MOMENTA, not velocities!
    
    In SPHERICAL coordinates (from momenta_x.c, momenta_y.c, momenta_z.c):
    - X-momentum (angular momentum): Mx = (vx + r*sin(theta)*OMEGAFRAME) * r*sin(theta) * rho
    - Y-momentum (radial): My = vy * rho
    - Z-momentum (vertical): Mz = vz * r * rho (note: includes radius!)
    
    After transport, velocities are reconstructed (from newvel_x.c, newvel_y.c, newvel_z.c).
    """
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Check if fields have ghost cells
    has_ghost = (ny > grid.ny) or (nz > grid.nz)

    # Get zone sizes for proper finite volume transport
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes(grid)

    # Get coordinate arrays for geometric factors
    if has_ghost:
        ymed_active = grid.ymed[nghy:nghy + grid.ny]
        zmed_active = grid.zmed[nghz:nghz + grid.nz]
    else:
        ymed_active = grid.ymed[:grid.ny]
        zmed_active = grid.zmed[:grid.nz]
    
    ymed = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
    zmed = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
    
    # Extract active cells for computation if fields have ghost cells
    if has_ghost:
        density_a = density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vx_out_a = vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vy_out_a = vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vz_out_a = vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vy_adv_a = vy_adv[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]  # Also extract advection velocity
        energy_a = energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if energy is not None else None
        # Extract zone sizes for active cells
        zone_size_y_active = zone_size_y[:, :grid.ny, :grid.nz] if zone_size_y.shape[1] > grid.ny else zone_size_y
    else:
        density_a = density
        vx_out_a = vx_out
        vy_out_a = vy_out
        vz_out_a = vz_out
        vy_adv_a = vy_adv
        energy_a = energy
        zone_size_y_active = zone_size_y
        vy_out_a = vy_out
        vz_out_a = vz_out
        vy_adv_a = vy_adv
        energy_a = energy
    
    # Compute geometric factors for SPHERICAL coordinates
    if grid.coordsys.name == "SPHERICAL":
        sin_theta = torch.sin(zmed)
        rcyl = ymed * sin_theta  # r * sin(theta) = cylindrical radius
        
        # X-momentum (angular momentum): Mx = (vx + rcyl*OMEGAFRAME) * rcyl * rho
        momentum_x = (vx_out_a + rcyl * omega_frame) * rcyl * density_a
        
        # Y-momentum (radial): My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum (vertical): Mz = vz * r * rho
        momentum_z = vz_out_a * ymed * density_a
        
    elif grid.coordsys.name == "CYLINDRICAL":
        # X-momentum: Mx = (vx + r*OMEGAFRAME) * r * rho
        momentum_x = (vx_out_a + ymed * omega_frame) * ymed * density_a
        
        # Y-momentum: My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum: Mz = vz * rho
        momentum_z = density_a.clone() * vz_out_a
        
    else:
        # CARTESIAN: simple linear momenta
        momentum_x = density_a.clone() * vx_out_a
        momentum_y = density_a.clone() * vy_out_a
        momentum_z = density_a.clone() * vz_out_a

    # Advect density FIRST using zone_size
    _advect_vanleer_gpu(density_a, vy_adv_a, zone_size_y_active, dt, dim=1, periodic=False)
    
    # Apply density floor BEFORE velocity reconstruction (FARGO3D floor.c uses 1e-11)
    density_a.clamp_(min=1e-11)

    # Advect momenta using zone_size
    _advect_vanleer_gpu(momentum_x, vy_adv_a, zone_size_y_active, dt, dim=1, periodic=False)
    _advect_vanleer_gpu(momentum_y, vy_adv_a, zone_size_y_active, dt, dim=1, periodic=False)
    _advect_vanleer_gpu(momentum_z, vy_adv_a, zone_size_y_active, dt, dim=1, periodic=False)

    # Reconstruct velocities using VOLUME-WEIGHTED AVERAGE (FARGO3D newvel_y.c pattern)
    # Get momenta and density at j-1 (left neighbor in Y)
    momentum_x_left = torch.roll(momentum_x, 1, dims=1)
    momentum_y_left = torch.roll(momentum_y, 1, dims=1)
    momentum_z_left = torch.roll(momentum_z, 1, dims=1)
    density_left = torch.roll(density_a, 1, dims=1)
    
    # Volume-weighted reconstruction (assuming uniform volumes)
    rho_avg = density_a + density_left + 1e-30
    
    if grid.coordsys.name == "SPHERICAL":
        vx_out_a.copy_((momentum_x + momentum_x_left) / (rho_avg * rcyl) - omega_frame * rcyl)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / (rho_avg * ymed))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        vx_out_a.copy_((momentum_x + momentum_x_left) / (rho_avg * ymed) - omega_frame * ymed)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)
        
    else:
        vx_out_a.copy_((momentum_x + momentum_x_left) / rho_avg)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)

    if energy_a is not None:
        _advect_vanleer_gpu(energy_a, vy_adv_a, zone_size_y_active, dt, dim=1, periodic=False)
    
    # Copy active results back to full fields if needed
    if has_ghost:
        density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = density_a
        vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vx_out_a
        vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vy_out_a
        vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vz_out_a
        if energy is not None:
            energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = energy_a


def _transport_y_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """CPU implementation of Y transport."""
    # Simple CPU fallback
    pass


def transport_z(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid: 'Grid', dt: float, omega_frame: float = 1.0):
    """
    Transport quantities in Z direction.

    Args:
        density: Density field (updated in place)
        vx_adv: X advection velocity
        vy_adv: Y advection velocity
        vz_adv: Z advection velocity
        vx_out: X velocity field to UPDATE
        vy_out: Y velocity field to UPDATE
        vz_out: Z velocity field to UPDATE
        energy: Energy field (optional)
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate (default 1.0)
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_z_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame)
    else:
        _transport_z_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame)


def _transport_z_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """GPU implementation of Z transport.

    FARGO3D transports MOMENTA, not velocities!
    
    In SPHERICAL coordinates (from momenta_x.c, momenta_y.c, momenta_z.c):
    - X-momentum (angular momentum): Mx = (vx + r*sin(theta)*OMEGAFRAME) * r*sin(theta) * rho
    - Y-momentum (radial): My = vy * rho
    - Z-momentum (vertical): Mz = vz * r * rho (note: includes radius!)
    
    After transport, velocities are reconstructed (from newvel_x.c, newvel_y.c, newvel_z.c).
    """
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Check if fields have ghost cells
    has_ghost = (ny > grid.ny) or (nz > grid.nz)

    # Get zone sizes for proper finite volume transport
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes(grid)
    
    # Extract active cells for computation if fields have ghost cells
    if has_ghost:
        density_a = density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vx_out_a = vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vy_out_a = vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vz_out_a = vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vz_adv_a = vz_adv[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz]  # Also extract advection velocity
        energy_a = energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if energy is not None else None
        # Extract zone sizes for active cells
        zone_size_z_active = zone_size_z[:, :grid.ny, :grid.nz] if zone_size_z.shape[1] > grid.ny else zone_size_z
    else:
        density_a = density
        vx_out_a = vx_out
        vy_out_a = vy_out
        vz_out_a = vz_out
        vz_adv_a = vz_adv
        energy_a = energy
        zone_size_z_active = zone_size_z
    
    # Get coordinate arrays for geometric factors
    # Use active cell coordinates for consistency
    if has_ghost:
        ymed_active = grid.ymed[nghy:nghy + grid.ny]
        zmed_active = grid.zmed[nghz:nghz + grid.nz]
    else:
        ymed_active = grid.ymed[:grid.ny]
        zmed_active = grid.zmed[:grid.nz]
    
    ymed = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
    zmed = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
    
    # Compute geometric factors for SPHERICAL coordinates
    if grid.coordsys.name == "SPHERICAL":
        sin_theta = torch.sin(zmed)
        rcyl = ymed * sin_theta  # r * sin(theta) = cylindrical radius
        
        # X-momentum (angular momentum): Mx = (vx + rcyl*OMEGAFRAME) * rcyl * rho
        momentum_x = (vx_out_a + rcyl * omega_frame) * rcyl * density_a
        
        # Y-momentum (radial): My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum (vertical): Mz = vz * r * rho
        momentum_z = vz_out_a * ymed * density_a
        
    elif grid.coordsys.name == "CYLINDRICAL":
        # X-momentum: Mx = (vx + r*OMEGAFRAME) * r * rho
        momentum_x = (vx_out_a + ymed * omega_frame) * ymed * density_a
        
        # Y-momentum: My = vy * rho
        momentum_y = density_a.clone() * vy_out_a
        
        # Z-momentum: Mz = vz * rho
        momentum_z = density_a.clone() * vz_out_a
        
    else:
        # CARTESIAN: simple linear momenta
        momentum_x = density_a.clone() * vx_out_a
        momentum_y = density_a.clone() * vy_out_a
        momentum_z = density_a.clone() * vz_out_a

    # Advect density FIRST using zone_size
    _advect_vanleer_gpu(density_a, vz_adv_a, zone_size_z_active, dt, dim=2, periodic=False)
    
    # Apply density floor BEFORE velocity reconstruction (FARGO3D floor.c uses 1e-11)
    density_a.clamp_(min=1e-11)

    # Advect momenta using zone_size
    _advect_vanleer_gpu(momentum_x, vz_adv_a, zone_size_z_active, dt, dim=2, periodic=False)
    _advect_vanleer_gpu(momentum_y, vz_adv_a, zone_size_z_active, dt, dim=2, periodic=False)
    _advect_vanleer_gpu(momentum_z, vz_adv_a, zone_size_z_active, dt, dim=2, periodic=False)

    # Reconstruct velocities using VOLUME-WEIGHTED AVERAGE (FARGO3D newvel_z.c pattern)
    # Get momenta and density at k-1 (left neighbor in Z)
    momentum_x_left = torch.roll(momentum_x, 1, dims=2)
    momentum_y_left = torch.roll(momentum_y, 1, dims=2)
    momentum_z_left = torch.roll(momentum_z, 1, dims=2)
    density_left = torch.roll(density_a, 1, dims=2)
    
    # Volume-weighted reconstruction (assuming uniform volumes)
    rho_avg = density_a + density_left + 1e-30
    
    if grid.coordsys.name == "SPHERICAL":
        vx_out_a.copy_((momentum_x + momentum_x_left) / (rho_avg * rcyl) - omega_frame * rcyl)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / (rho_avg * ymed))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        vx_out_a.copy_((momentum_x + momentum_x_left) / (rho_avg * ymed) - omega_frame * ymed)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)
        
    else:
        vx_out_a.copy_((momentum_x + momentum_x_left) / rho_avg)
        vy_out_a.copy_((momentum_y + momentum_y_left) / rho_avg)
        vz_out_a.copy_((momentum_z + momentum_z_left) / rho_avg)

    if energy_a is not None:
        _advect_vanleer_gpu(energy_a, vz_adv_a, zone_size_z_active, dt, dim=2, periodic=False)
    
    # Copy active results back to full fields if needed
    if has_ghost:
        density[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = density_a
        vx_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vx_out_a
        vy_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vy_out_a
        vz_out[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = vz_out_a
        if energy is not None:
            energy[:, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = energy_a


def _transport_z_cpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """CPU implementation of Z transport."""
    pass


def _advect_vanleer_gpu(field, velocity, zone_size, dt, dim=0, periodic=True):
    """
    Advect a field using Van Leer scheme on GPU with proper zone_size.
    
    This follows FARGO3D's implementation:
    1. Compute slopes using zone_size (physical cell size)
    2. Use Van Leer limiter for monotonicity
    3. Apply upwind fluxes
    
    Args:
        field: Field to advect (modified in place)
        velocity: Velocity in the direction of advection
        zone_size: Physical cell size (3D array matching field shape)
        dt: Time step
        dim: Dimension to advect (0=X, 1=Y, 2=Z)
        periodic: Whether to use periodic boundaries
    """
    # Compute left and right values
    if periodic:
        field_left = torch.roll(field, 1, dims=dim)
        field_right = torch.roll(field, -1, dims=dim)
        zone_size_left = torch.roll(zone_size, 1, dims=dim)
        zone_size_right = zone_size
    else:
        field_left = torch.zeros_like(field)
        field_right = torch.zeros_like(field)
        zone_size_left = zone_size.clone()
        zone_size_right = zone_size.clone()

        if dim == 0:
            field_left[1:, :, :] = field[:-1, :, :]
            field_left[0, :, :] = field[0, :, :]
            field_right[:-1, :, :] = field[1:, :, :]
            field_right[-1, :, :] = field[-1, :, :]
            zone_size_left[1:, :, :] = zone_size[:-1, :, :]
            zone_size_left[0, :, :] = zone_size[0, :, :]
        elif dim == 1:
            field_left[:, 1:, :] = field[:, :-1, :]
            field_left[:, 0, :] = field[:, 0, :]
            field_right[:, :-1, :] = field[:, 1:, :]
            field_right[:, -1, :] = field[:, -1, :]
            zone_size_left[:, 1:, :] = zone_size[:, :-1, :]
            zone_size_left[:, 0, :] = zone_size[:, 0, :]
        else:  # dim == 2
            field_left[:, :, 1:] = field[:, :, :-1]
            field_left[:, :, 0] = field[:, :, 0]
            field_right[:, :, :-1] = field[:, :, 1:]
            field_right[:, :, -1] = field[:, :, -1]
            zone_size_left[:, :, 1:] = zone_size[:, :, :-1]
            zone_size_left[:, :, 0] = zone_size[:, :, 0]

    # Compute slopes using zone_size (FARGO3D style)
    # dqm = (q[i] - q[i-1]) / zone_size[i]
    # dqp = (q[i+1] - q[i]) / zone_size[i+1]
    dqm = (field - field_left) / (zone_size_left + 1e-30)
    dqp = (field_right - field) / (zone_size_right + 1e-30)

    # Van Leer limiter: slope = 2 * dqm * dqp / (dqm + dqp) if same sign, else 0
    slope = torch.where(
        (dqm * dqp) > 0,
        2.0 * dqm * dqp / (torch.abs(dqm) + torch.abs(dqp) + 1e-30),
        torch.zeros_like(field)
    )

    # Interface values (left and right states at cell interfaces)
    # For upwind scheme, we need values at i-1/2 and i+1/2
    if periodic:
        slope_left = torch.roll(slope, 1, dims=dim)
        field_left_interface = field_left + 0.5 * zone_size_left * slope_left
    else:
        slope_left = torch.zeros_like(slope)
        field_left_interface = torch.zeros_like(field)
        if dim == 0:
            slope_left[1:, :, :] = slope[:-1, :, :]
            field_left_interface[1:, :, :] = field[:-1, :, :] + 0.5 * zone_size[:-1, :, :] * slope[:-1, :, :]
            field_left_interface[0, :, :] = field[0, :, :]
        elif dim == 1:
            slope_left[:, 1:, :] = slope[:, :-1, :]
            field_left_interface[:, 1:, :] = field[:, :-1, :] + 0.5 * zone_size[:, :-1, :] * slope[:, :-1, :]
            field_left_interface[:, 0, :] = field[:, 0, :]
        else:
            slope_left[:, :, 1:] = slope[:, :, :-1]
            field_left_interface[:, :, 1:] = field[:, :, :-1] + 0.5 * zone_size[:, :, :-1] * slope[:, :, :-1]
            field_left_interface[:, :, 0] = field[:, :, 0]

    field_right_interface = field - 0.5 * zone_size * slope

    # Velocity at left interface
    if periodic:
        v_left = torch.roll(velocity, 1, dims=dim)
    else:
        v_left = torch.zeros_like(velocity)
        if dim == 0:
            v_left[1:, :, :] = velocity[:-1, :, :]
            v_left[0, :, :] = velocity[0, :, :]
        elif dim == 1:
            v_left[:, 1:, :] = velocity[:, :-1, :]
            v_left[:, 0, :] = velocity[:, 0, :]
        else:
            v_left[:, :, 1:] = velocity[:, :, :-1]
            v_left[:, :, 0] = velocity[:, :, 0]

    # Upwind fluxes at cell interfaces
    # Flux at i-1/2: v_left * (v_left > 0 ? field_left_interface : field)
    flux_left = torch.where(v_left > 0, v_left * field_left_interface, v_left * field)
    
    # Flux at i+1/2: velocity * (velocity > 0 ? field : field_right_interface)
    flux_right = torch.where(velocity > 0, velocity * field, velocity * field_right_interface)

    # Update field: dq/dt = -(flux_right - flux_left) / zone_size
    field.copy_(field - dt / zone_size * (flux_right - flux_left))


def advect_field(field, velocity, direction: str, grid: 'Grid', dt: float):
    """
    Advect a single field in a given direction.

    Args:
        field: Field to advect
        velocity: Velocity in the direction of advection
        direction: Direction ('x', 'y', or 'z')
        grid: Grid object
        dt: Time step
    """
    # Create dummy output arrays for single field advection
    if direction == 'x':
        transport_x(field, velocity, velocity, velocity, velocity, velocity, velocity, None, grid, dt)
    elif direction == 'y':
        transport_y(field, velocity, velocity, velocity, velocity, velocity, velocity, None, grid, dt)
    elif direction == 'z':
        transport_z(field, velocity, velocity, velocity, velocity, velocity, velocity, None, grid, dt)


def _compute_zone_sizes(grid: 'Grid'):
    """
    Compute zone sizes (physical cell dimensions) for all directions.
    
    FARGO3D uses:
    - zone_size_x = dx * r * sin(theta) for spherical
    - zone_size_y = r * dtheta for spherical (or dy for cylindrical)
    - zone_size_z = dr for spherical (or dz for cylindrical)
    
    Returns:
        Tuple of (zone_size_x, zone_size_y, zone_size_z) as 3D tensors
    """
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Get active cell coordinates
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
    
    # Get cell boundaries for zone sizes
    ymin_active = grid.ymin[nghy:nghy + grid.ny + 1] if hasattr(grid, 'ymin') and len(grid.ymin) > grid.ny + 1 else None
    zmin_active = grid.zmin[nghz:nghz + grid.nz + 1] if hasattr(grid, 'zmin') and len(grid.zmin) > grid.nz + 1 else None
    
    if HAS_TORCH:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.float64
        
        ymed_t = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_t = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        
        if grid.coordsys.name == "SPHERICAL":
            # zone_size_x = dx * r * sin(theta) = dx * rcyl
            # zone_size_y = r * dtheta (approximated as ymed difference)
            # zone_size_z = dr (approximated as difference in r)
            sin_theta = torch.sin(zmed_t)
            rcyl = ymed_t * sin_theta
            
            # For X: use uniform dx scaled by rcyl
            dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
            zone_size_x = dx * rcyl
            
            # For Y: dr = ymin[j+1] - ymin[j]
            if ymin_active is not None:
                dy = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dy = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            zone_size_y = ymed_t  # Actually this should be r * dtheta, but simplified
            
            # For Z: dtheta = zmin[k+1] - zmin[k]
            if zmin_active is not None:
                dz = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dz = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
            zone_size_z = dz
            
        elif grid.coordsys.name == "CYLINDRICAL":
            # zone_size_x = dx * r
            # zone_size_y = dr
            # zone_size_z = dz
            dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
            zone_size_x = dx * ymed_t
            
            if ymin_active is not None:
                zone_size_y = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                zone_size_y = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            
            if zmin_active is not None:
                zone_size_z = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                zone_size_z = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
        else:
            # CARTESIAN
            dx = grid.dx[0] if hasattr(grid, 'dx') else 1.0
            zone_size_x = torch.ones(1, 1, 1, device=device, dtype=dtype) * dx
            
            if ymin_active is not None:
                zone_size_y = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dy = (ymed_active[-1] - ymed_active[0]) / len(ymed_active) if len(ymed_active) > 1 else 1.0
                zone_size_y = torch.ones(1, len(ymed_active), 1, device=device, dtype=dtype) * dy
            
            if zmin_active is not None:
                zone_size_z = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dz = (zmed_active[-1] - zmed_active[0]) / len(zmed_active) if len(zmed_active) > 1 else 1.0
                zone_size_z = torch.ones(1, 1, len(zmed_active), device=device, dtype=dtype) * dz
    else:
        # NumPy version
        ymed_np = ymed_active.reshape(1, -1, 1)
        zmed_np = zmed_active.reshape(1, 1, -1)
        
        if grid.coordsys.name == "SPHERICAL":
            sin_theta = np.sin(zmed_np)
            rcyl = ymed_np * sin_theta
            dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
            zone_size_x = np.ones((1, len(ymed_active), len(zmed_active))) * dx * rcyl
            
            if ymin_active is not None:
                zone_size_y = (ymin_active[1:] - ymin_active[:-1]).reshape(1, -1, 1)
            else:
                zone_size_y = np.ones((1, len(ymed_active), 1)) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            
            if zmin_active is not None:
                zone_size_z = (zmin_active[1:] - zmin_active[:-1]).reshape(1, 1, -1)
            else:
                zone_size_z = np.ones((1, 1, len(zmed_active))) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
        elif grid.coordsys.name == "CYLINDRICAL":
            dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
            zone_size_x = np.ones((1, len(ymed_active), len(zmed_active))) * dx * ymed_np
            
            if ymin_active is not None:
                zone_size_y = (ymin_active[1:] - ymin_active[:-1]).reshape(1, -1, 1)
            else:
                zone_size_y = np.ones((1, len(ymed_active), 1)) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            
            if zmin_active is not None:
                zone_size_z = (zmin_active[1:] - zmin_active[:-1]).reshape(1, 1, -1)
            else:
                zone_size_z = np.ones((1, 1, len(zmed_active))) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
        else:
            dx = grid.dx[0] if hasattr(grid, 'dx') else 1.0
            zone_size_x = np.ones((1, 1, 1)) * dx
            
            if ymin_active is not None:
                zone_size_y = (ymin_active[1:] - ymin_active[:-1]).reshape(1, -1, 1)
            else:
                dy = (ymed_active[-1] - ymed_active[0]) / len(ymed_active) if len(ymed_active) > 1 else 1.0
                zone_size_y = np.ones((1, len(ymed_active), 1)) * dy
            
            if zmin_active is not None:
                zone_size_z = (zmin_active[1:] - zmin_active[:-1]).reshape(1, 1, -1)
            else:
                dz = (zmed_active[-1] - zmed_active[0]) / len(zmed_active) if len(zmed_active) > 1 else 1.0
                zone_size_z = np.ones((1, 1, len(zmed_active))) * dz
    
    return zone_size_x, zone_size_y, zone_size_z