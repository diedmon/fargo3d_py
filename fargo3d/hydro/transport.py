"""
Transport module for FARGO3D Python.

Translated from: transport.c, algogas.c (Transport function)

This module handles the transport (advection) of quantities:
- Density transport
- Momentum transport
- Energy transport

All operations use PyTorch for GPU acceleration.
"""

import torch
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field


class Transport:
    """
    Transport class for advection operations.
    
    Translated from transport.c and algogas.c - Transport function.
    
    This class coordinates the transport of all quantities
    using directional splitting (X, Y, Z directions).
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize transport.
        
        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params
        
        # Transport direction flags
        self.transport_x = True
        self.transport_y = True
        self.transport_z = True
    
    def __call__(self, fluid: 'Fluid', dt: float):
        """
        Perform transport for all quantities.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Transport in X direction
        if self.transport_x:
            transport_x(
                fluid.density.data,
                fluid.vx_temp.data,
                fluid.vy_temp.data,
                fluid.vz_temp.data,
                fluid.energy.data if fluid.energy is not None else None,
                self.grid,
                dt,
            )
        
        # Transport in Y direction
        if self.transport_y:
            transport_y(
                fluid.density.data,
                fluid.vx_temp.data,
                fluid.vy_temp.data,
                fluid.vz_temp.data,
                fluid.energy.data if fluid.energy is not None else None,
                self.grid,
                dt,
            )
        
        # Transport in Z direction
        if self.transport_z:
            transport_z(
                fluid.density.data,
                fluid.vx_temp.data,
                fluid.vy_temp.data,
                fluid.vz_temp.data,
                fluid.energy.data if fluid.energy is not None else None,
                self.grid,
                dt,
            )


def transport_x(
    density,
    vx,
    vy,
    vz,
    energy,
    grid: 'Grid',
    dt: float,
):
    """
    Transport quantities in X direction.
    
    Translated from transport.c - TransportX function.
    
    Uses Van Leer advection scheme with GPU acceleration.
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        energy: Energy field (optional)
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    
    nx, ny, nz = density.shape
    
    # Get cell sizes
    dx = grid.dx
    
    # Create dx 3D array
    device = density.device
    dtype = density.dtype
    dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
    if hasattr(grid, 'ymed'):
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
        dx_3d = dx_3d * ymed.view(1, -1, 1)
        if grid.coordsys.name == "SPHERICAL":
            zmed = torch.tensor(grid.zmed, device=device, dtype=dtype)
            dx_3d = dx_3d * torch.sin(zmed.view(1, 1, -1))
    
    # Transport density using Van Leer
    _advect_x_vanleer(density, vx, dx_3d, dt)
    
    # Transport momentum
    momentum_x = density * vx
    _advect_x_vanleer(momentum_x, vx, dx_3d, dt)
    # Update velocity
    _safe_divide(momentum_x, density, vx)
    
    momentum_y = density * vy
    _advect_x_vanleer(momentum_y, vx, dx_3d, dt)
    _safe_divide(momentum_y, density, vy)
    
    momentum_z = density * vz
    _advect_x_vanleer(momentum_z, vx, dx_3d, dt)
    _safe_divide(momentum_z, density, vz)
    
    # Transport energy
    if energy is not None:
        if not torch.is_tensor(energy):
            energy = torch.tensor(energy, dtype=torch.float32)
        _advect_x_vanleer(energy, vx, dx_3d, dt)


def _advect_x_vanleer(field, velocity, dx_3d, dt: float):
    """
    Advect a field in X direction using Van Leer scheme on GPU.
    
    Args:
        field: Field to advect (modified in place)
        velocity: X velocity
        dx_3d: X cell sizes (3D array)
        dt: Time step
    """
    # GPU implementation using PyTorch
    nx, ny, nz = field.shape
    
    # Compute left and right values (periodic in X)
    field_left = torch.roll(field, 1, dims=0)
    field_right = torch.roll(field, -1, dims=0)
    
    # Compute slopes using Van Leer limiter
    d_left = field - field_left
    d_right = field_right - field
    
    # Van Leer limiter
    denominator = d_left + d_right
    theta = torch.where(
        (d_left * d_right) > 0,
        2.0 * d_left * d_right / (torch.abs(denominator) + 1e-30),
        torch.zeros_like(field)
    )
    
    # Compute interface values
    v_left = torch.roll(velocity, 1, dims=0)
    
    # Upwind fluxes
    field_left_interface = field_left + 0.5 * torch.roll(theta, 1, dims=0)
    field_right_interface = field - 0.5 * theta
    
    # Upwind fluxes
    flux_left = torch.where(
        v_left > 0,
        v_left * field_left_interface,
        v_left * field
    )
    
    flux_right = torch.where(
        velocity > 0,
        velocity * field,
        velocity * field_right_interface
    )
    
    # Update field
    field.copy_(field - dt / dx_3d * (flux_right - flux_left))


def _safe_divide(numerator, denominator, output):
    """Safely divide arrays, avoiding division by zero."""
    if not torch.is_tensor(numerator):
        numerator = torch.tensor(numerator, dtype=torch.float32)
    if not torch.is_tensor(denominator):
        denominator = torch.tensor(denominator, dtype=torch.float32)
    if not torch.is_tensor(output):
        output = torch.tensor(output, dtype=torch.float32)
    
    output.copy_(numerator / (denominator + 1e-30))


def transport_y(
    density,
    vx,
    vy,
    vz,
    energy,
    grid: 'Grid',
    dt: float,
):
    """
    Transport quantities in Y direction.
    
    Translated from transport.c - TransportY function.
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        energy: Energy field (optional)
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    
    nx, ny, nz = density.shape
    
    # Get cell sizes
    dy = grid.dy
    
    # Create dy 3D array
    device = density.device
    dtype = density.dtype
    dy_3d = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
    
    # Transport density
    _advect_y_vanleer(density, vy, dy_3d, dt)
    
    # Transport momentum
    momentum_x = density * vx
    _advect_y_vanleer(momentum_x, vy, dy_3d, dt)
    _safe_divide(momentum_x, density, vx)
    
    momentum_y = density * vy
    _advect_y_vanleer(momentum_y, vy, dy_3d, dt)
    _safe_divide(momentum_y, density, vy)
    
    momentum_z = density * vz
    _advect_y_vanleer(momentum_z, vy, dy_3d, dt)
    _safe_divide(momentum_z, density, vz)
    
    # Transport energy
    if energy is not None:
        if not torch.is_tensor(energy):
            energy = torch.tensor(energy, dtype=torch.float32)
        _advect_y_vanleer(energy, vy, dy_3d, dt)


def _advect_y_vanleer(field, velocity, dy_3d, dt: float):
    """
    Advect a field in Y direction using Van Leer scheme on GPU.
    
    Args:
        field: Field to advect (modified in place)
        velocity: Y velocity
        dy_3d: Y cell sizes (3D array)
        dt: Time step
    """
    nx, ny, nz = field.shape
    
    # Compute slopes using Van Leer limiter
    # For Y direction, we don't use periodic boundaries
    field_left = torch.zeros_like(field)
    field_right = torch.zeros_like(field)
    
    # Left values (j-1)
    field_left[:, 1:, :] = field[:, :-1, :]
    field_left[:, 0, :] = field[:, 0, :]  # Zero gradient at boundary
    
    # Right values (j+1)
    field_right[:, :-1, :] = field[:, 1:, :]
    field_right[:, -1, :] = field[:, -1, :]  # Zero gradient at boundary
    
    # Compute slopes
    d_left = field - field_left
    d_right = field_right - field
    
    # Van Leer limiter
    theta = torch.where(
        (d_left * d_right) > 0,
        2.0 * d_left * d_right / (torch.abs(d_left) + torch.abs(d_right) + 1e-30),
        torch.zeros_like(field)
    )
    
    # Velocity at interfaces
    v_left = torch.zeros_like(velocity)
    v_left[:, 1:, :] = velocity[:, :-1, :]
    v_left[:, 0, :] = velocity[:, 0, :]
    
    # Interface values
    field_left_interface = torch.zeros_like(field)
    field_right_interface = torch.zeros_like(field)
    
    field_left_interface[:, 1:, :] = field[:, :-1, :] + 0.5 * torch.cat([theta[:, :1, :], theta[:, :-1, :]], dim=1)
    field_left_interface[:, 0, :] = field[:, 0, :]
    
    field_right_interface[:, :-1, :] = field[:, :-1, :] - 0.5 * theta[:, :-1, :]
    field_right_interface[:, -1, :] = field[:, -1, :]
    
    # Upwind fluxes
    flux_left = torch.where(
        v_left > 0,
        v_left * field_left_interface,
        v_left * field
    )
    
    flux_right = torch.where(
        velocity > 0,
        velocity * field,
        velocity * field_right_interface
    )
    
    # Update field
    field.copy_(field - dt / dy_3d * (flux_right - flux_left))


def transport_z(
    density,
    vx,
    vy,
    vz,
    energy,
    grid: 'Grid',
    dt: float,
):
    """
    Transport quantities in Z direction.
    
    Translated from transport.c - TransportZ function.
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        energy: Energy field (optional)
        grid: Grid object
        dt: Time step
    """
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    
    nx, ny, nz = density.shape
    
    # Get cell sizes
    dz = grid.dz
    
    # Create dz 3D array
    device = density.device
    dtype = density.dtype
    dz_3d = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
    
    # Transport density
    _advect_z_vanleer(density, vz, dz_3d, dt)
    
    # Transport momentum
    momentum_x = density * vx
    _advect_z_vanleer(momentum_x, vz, dz_3d, dt)
    _safe_divide(momentum_x, density, vx)
    
    momentum_y = density * vy
    _advect_z_vanleer(momentum_y, vz, dz_3d, dt)
    _safe_divide(momentum_y, density, vy)
    
    momentum_z = density * vz
    _advect_z_vanleer(momentum_z, vz, dz_3d, dt)
    _safe_divide(momentum_z, density, vz)
    
    # Transport energy
    if energy is not None:
        if not torch.is_tensor(energy):
            energy = torch.tensor(energy, dtype=torch.float32)
        _advect_z_vanleer(energy, vz, dz_3d, dt)


def _advect_z_vanleer(field, velocity, dz_3d, dt: float):
    """
    Advect a field in Z direction using Van Leer scheme on GPU.
    
    Args:
        field: Field to advect (modified in place)
        velocity: Z velocity
        dz_3d: Z cell sizes (3D array)
        dt: Time step
    """
    nx, ny, nz = field.shape
    
    # Compute slopes using Van Leer limiter
    # For Z direction, we don't use periodic boundaries
    field_left = torch.zeros_like(field)
    field_right = torch.zeros_like(field)
    
    # Left values (k-1)
    field_left[:, :, 1:] = field[:, :, :-1]
    field_left[:, :, 0] = field[:, :, 0]  # Zero gradient at boundary
    
    # Right values (k+1)
    field_right[:, :, :-1] = field[:, :, 1:]
    field_right[:, :, -1] = field[:, :, -1]  # Zero gradient at boundary
    
    # Compute slopes
    d_left = field - field_left
    d_right = field_right - field
    
    # Van Leer limiter
    theta = torch.where(
        (d_left * d_right) > 0,
        2.0 * d_left * d_right / (torch.abs(d_left) + torch.abs(d_right) + 1e-30),
        torch.zeros_like(field)
    )
    
    # Velocity at interfaces
    v_left = torch.zeros_like(velocity)
    v_left[:, :, 1:] = velocity[:, :, :-1]
    v_left[:, :, 0] = velocity[:, :, 0]
    
    # Interface values
    field_left_interface = torch.zeros_like(field)
    field_right_interface = torch.zeros_like(field)
    
    field_left_interface[:, :, 1:] = field[:, :, :-1] + 0.5 * torch.cat([theta[:, :, :1], theta[:, :, :-1]], dim=2)
    field_left_interface[:, :, 0] = field[:, :, 0]
    
    field_right_interface[:, :, :-1] = field[:, :, :-1] - 0.5 * theta[:, :, :-1]
    field_right_interface[:, :, -1] = field[:, :, -1]
    
    # Upwind fluxes
    flux_left = torch.where(
        v_left > 0,
        v_left * field_left_interface,
        v_left * field
    )
    
    flux_right = torch.where(
        velocity > 0,
        velocity * field,
        velocity * field_right_interface
    )
    
    # Update field
    field.copy_(field - dt / dz_3d * (flux_right - flux_left))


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
    if not torch.is_tensor(field):
        field = torch.tensor(field, dtype=torch.float32)
    if not torch.is_tensor(velocity):
        velocity = torch.tensor(velocity, dtype=torch.float32)
    
    device = field.device
    dtype = field.dtype
    
    if direction == 'x':
        dx = grid.dx
        dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)
        _advect_x_vanleer(field, velocity, dx_3d, dt)
    
    elif direction == 'y':
        dy = grid.dy
        dy_3d = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)
        _advect_y_vanleer(field, velocity, dy_3d, dt)
    
    elif direction == 'z':
        dz = grid.dz
        dz_3d = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)
        _advect_z_vanleer(field, velocity, dz_3d, dt)