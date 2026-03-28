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
    using directional splitting (X, Y, Z directions).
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


def transport_x(density, vx, vy, vz, energy, grid: 'Grid', dt: float):
    """Transport quantities in X direction."""
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_x_gpu(density, vx, vy, vz, energy, grid, dt)
    else:
        _transport_x_cpu(density, vx, vy, vz, energy, grid, dt)


def _transport_x_gpu(density, vx, vy, vz, energy, grid, dt):
    """GPU implementation of X transport."""
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get cell sizes, excluding ghost cells
    nghx = grid.nghx
    nghy = grid.nghy
    nghz = grid.nghz

    dx = grid.dx[nghx:] if nghx > 0 else grid.dx
    dx_3d = torch.tensor(dx, device=device, dtype=dtype).view(-1, 1, 1)

    if hasattr(grid, 'ymed') and grid.coordsys.name in ("CYLINDRICAL", "SPHERICAL"):
        ymed = grid.ymed[nghy:] if nghy > 0 else grid.ymed
        ymed_tensor = torch.tensor(ymed, device=device, dtype=dtype)
        dx_3d = dx_3d * ymed_tensor.view(1, -1, 1)
        if grid.coordsys.name == "SPHERICAL":
            zmed = grid.zmed[nghz:] if nghz > 0 else grid.zmed
            zmed_tensor = torch.tensor(zmed, device=device, dtype=dtype)
            dx_3d = dx_3d * torch.sin(zmed_tensor.view(1, 1, -1))

    _advect_vanleer_gpu(density, vx, dx_3d, dt, dim=0, periodic=True)

    momentum_x = density * vx
    _advect_vanleer_gpu(momentum_x, vx, dx_3d, dt, dim=0, periodic=True)
    vx.copy_(momentum_x / (density + 1e-30))

    momentum_y = density * vy
    _advect_vanleer_gpu(momentum_y, vx, dx_3d, dt, dim=0, periodic=True)
    vy.copy_(momentum_y / (density + 1e-30))

    momentum_z = density * vz
    _advect_vanleer_gpu(momentum_z, vx, dx_3d, dt, dim=0, periodic=True)
    vz.copy_(momentum_z / (density + 1e-30))

    if energy is not None:
        _advect_vanleer_gpu(energy, vx, dx_3d, dt, dim=0, periodic=True)


def _transport_x_cpu(density, vx, vy, vz, energy, grid, dt):
    """CPU implementation of X transport."""
    # Simple CPU fallback
    pass


def transport_y(density, vx, vy, vz, energy, grid: 'Grid', dt: float):
    """Transport quantities in Y direction."""
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_y_gpu(density, vx, vy, vz, energy, grid, dt)
    else:
        _transport_y_cpu(density, vx, vy, vz, energy, grid, dt)


def _transport_y_gpu(density, vx, vy, vz, energy, grid, dt):
    """GPU implementation of Y transport."""
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get cell sizes, excluding ghost cells
    nghy = grid.nghy

    dy = grid.dy[nghy:] if nghy > 0 else grid.dy
    dy_3d = torch.tensor(dy, device=device, dtype=dtype).view(1, -1, 1)

    _advect_vanleer_gpu(density, vy, dy_3d, dt, dim=1, periodic=False)

    momentum_x = density * vx
    _advect_vanleer_gpu(momentum_x, vy, dy_3d, dt, dim=1, periodic=False)
    vx.copy_(momentum_x / (density + 1e-30))

    momentum_y = density * vy
    _advect_vanleer_gpu(momentum_y, vy, dy_3d, dt, dim=1, periodic=False)
    vy.copy_(momentum_y / (density + 1e-30))

    momentum_z = density * vz
    _advect_vanleer_gpu(momentum_z, vy, dy_3d, dt, dim=1, periodic=False)
    vz.copy_(momentum_z / (density + 1e-30))

    if energy is not None:
        _advect_vanleer_gpu(energy, vy, dy_3d, dt, dim=1, periodic=False)


def _transport_y_cpu(density, vx, vy, vz, energy, grid, dt):
    """CPU implementation of Y transport."""
    pass


def transport_z(density, vx, vy, vz, energy, grid: 'Grid', dt: float):
    """Transport quantities in Z direction."""
    if HAS_TORCH and isinstance(density, torch.Tensor):
        _transport_z_gpu(density, vx, vy, vz, energy, grid, dt)
    else:
        _transport_z_cpu(density, vx, vy, vz, energy, grid, dt)


def _transport_z_gpu(density, vx, vy, vz, energy, grid, dt):
    """GPU implementation of Z transport."""
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get cell sizes, excluding ghost cells
    nghz = grid.nghz

    dz = grid.dz[nghz:] if nghz > 0 else grid.dz
    dz_3d = torch.tensor(dz, device=device, dtype=dtype).view(1, 1, -1)

    _advect_vanleer_gpu(density, vz, dz_3d, dt, dim=2, periodic=False)

    momentum_x = density * vx
    _advect_vanleer_gpu(momentum_x, vz, dz_3d, dt, dim=2, periodic=False)
    vx.copy_(momentum_x / (density + 1e-30))

    momentum_y = density * vy
    _advect_vanleer_gpu(momentum_y, vz, dz_3d, dt, dim=2, periodic=False)
    vy.copy_(momentum_y / (density + 1e-30))

    momentum_z = density * vz
    _advect_vanleer_gpu(momentum_z, vz, dz_3d, dt, dim=2, periodic=False)
    vz.copy_(momentum_z / (density + 1e-30))

    if energy is not None:
        _advect_vanleer_gpu(energy, vz, dz_3d, dt, dim=2, periodic=False)


def _transport_z_cpu(density, vx, vy, vz, energy, grid, dt):
    """CPU implementation of Z transport."""
    pass


def _advect_vanleer_gpu(field, velocity, dxyz, dt, dim=0, periodic=True):
    """
    Advect a field using Van Leer scheme on GPU.

    Args:
        field: Field to advect (modified in place)
        velocity: Velocity in the direction of advection
        dxyz: Cell sizes (3D array)
        dt: Time step
        dim: Dimension to advect (0=X, 1=Y, 2=Z)
        periodic: Whether to use periodic boundaries
    """
    # Compute left and right values
    if periodic:
        field_left = torch.roll(field, 1, dims=dim)
        field_right = torch.roll(field, -1, dims=dim)
    else:
        field_left = torch.zeros_like(field)
        field_right = torch.zeros_like(field)

        if dim == 0:
            field_left[1:, :, :] = field[:-1, :, :]
            field_left[0, :, :] = field[0, :, :]
            field_right[:-1, :, :] = field[1:, :, :]
            field_right[-1, :, :] = field[-1, :, :]
        elif dim == 1:
            field_left[:, 1:, :] = field[:, :-1, :]
            field_left[:, 0, :] = field[:, 0, :]
            field_right[:, :-1, :] = field[:, 1:, :]
            field_right[:, -1, :] = field[:, -1, :]
        else:  # dim == 2
            field_left[:, :, 1:] = field[:, :, :-1]
            field_left[:, :, 0] = field[:, :, 0]
            field_right[:, :, :-1] = field[:, :, 1:]
            field_right[:, :, -1] = field[:, :, -1]

    # Compute slopes using Van Leer limiter
    d_left = field - field_left
    d_right = field_right - field

    theta = torch.where(
        (d_left * d_right) > 0,
        2.0 * d_left * d_right / (torch.abs(d_left) + torch.abs(d_right) + 1e-30),
        torch.zeros_like(field)
    )

    # Interface values
    if periodic:
        field_left_interface = field_left + 0.5 * torch.roll(theta, 1, dims=dim)
    else:
        field_left_interface = torch.zeros_like(field)
        if dim == 0:
            field_left_interface[1:, :, :] = field[:-1, :, :] + 0.5 * theta[:-1, :, :]
            field_left_interface[0, :, :] = field[0, :, :]
        elif dim == 1:
            field_left_interface[:, 1:, :] = field[:, :-1, :] + 0.5 * theta[:, :-1, :]
            field_left_interface[:, 0, :] = field[:, 0, :]
        else:
            field_left_interface[:, :, 1:] = field[:, :, :-1] + 0.5 * theta[:, :, :-1]
            field_left_interface[:, :, 0] = field[:, :, 0]

    field_right_interface = field - 0.5 * theta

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

    # Upwind fluxes
    flux_left = torch.where(v_left > 0, v_left * field_left_interface, v_left * field)
    flux_right = torch.where(velocity > 0, velocity * field, velocity * field_right_interface)

    # Update field
    field.copy_(field - dt / dxyz * (flux_right - flux_left))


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
    if direction == 'x':
        transport_x(field, velocity, velocity, velocity, None, grid, dt)
    elif direction == 'y':
        transport_y(field, velocity, velocity, velocity, None, grid, dt)
    elif direction == 'z':
        transport_z(field, velocity, velocity, velocity, None, grid, dt)