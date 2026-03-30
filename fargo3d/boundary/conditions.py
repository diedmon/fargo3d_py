"""
Boundary conditions implementation for FARGO3D Python.

Translated from: boundary.c, closed_bc.c, ShearingPeriodicBC.c

This module implements various boundary conditions for the simulation.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from enum import Enum
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.field import Field

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BoundaryType(Enum):
    """Types of boundary conditions."""
    PERIODIC = "periodic"
    OPEN = "open"
    REFLECTING = "reflecting"
    SHEARING = "shearing"
    FIXED = "fixed"
    DAMPING = "damping"


def apply_boundary_conditions(fluid, grid: 'Grid', params, physical_time: float = 0.0):
    """
    Apply boundary conditions to a fluid.

    Args:
        fluid: Fluid object
        grid: Grid object
        params: Simulation parameters (dict or Parameters object with .get() method)
        physical_time: Current simulation time
    """
    bc = BoundaryConditions(grid, params)

    # Apply to density and energy (no sign change for reflecting)
    bc.apply(fluid.density)
    if fluid.energy is not None:
        bc.apply(fluid.energy)

    # Apply to velocities
    # For reflecting boundaries, the normal velocity component must be negated
    zmin_reflecting = params.get('ZMINBOUNDARY', 'periodic') == 'reflecting'
    zmax_reflecting = params.get('ZMAXBOUNDARY', 'periodic') == 'reflecting'
    ymin_reflecting = params.get('INNERBOUNDARY', 'open') == 'reflecting'
    ymax_reflecting = params.get('OUTERBOUNDARY', 'open') == 'reflecting'
    
    # Apply VX and VY (tangential to Z boundary, no sign change)
    bc.apply(fluid.vx)
    bc.apply(fluid.vy)
    
    # Apply VZ (normal to Z boundary)
    bc.apply(fluid.vz)
    
    # Handle reflecting Z boundaries
    # FARGO3D closed_bc.c: vz[l] = 0.0 at k == NGHZ (first active cell)
    if zmin_reflecting or zmax_reflecting:
        nghz = params.get('NGHZ', 3)
        nz = fluid.vz.data.shape[2]
        ny = fluid.vz.data.shape[1]
        nx = fluid.vz.data.shape[0]
        
        if HAS_TORCH and isinstance(fluid.vz.data, torch.Tensor):
            # Negate VZ in ghost cells for reflecting boundaries
            if zmin_reflecting:
                fluid.vz.data[:, :, :nghz] = -fluid.vz.data[:, :, :nghz]
            if zmax_reflecting:
                fluid.vz.data[:, :, nz-nghz:] = -fluid.vz.data[:, :, nz-nghz:]
        else:
            if zmin_reflecting:
                fluid.vz.data[:, :, :nghz] = -fluid.vz.data[:, :, :nghz]
            if zmax_reflecting:
                fluid.vz.data[:, :, nz-nghz:] = -fluid.vz.data[:, :, nz-nghz:]
    
    # Handle reflecting Y boundaries (radial)
    # FARGO3D closed_bc.c: vy[l] = 0.0 at j == NGHY (first active cell)
    if ymin_reflecting or ymax_reflecting:
        nghy = params.get('NGHY', 3)
        ny = fluid.vy.data.shape[1]
        
        if HAS_TORCH and isinstance(fluid.vy.data, torch.Tensor):
            if ymin_reflecting:
                fluid.vy.data[:, :nghy, :] = -fluid.vy.data[:, :nghy, :]
            if ymax_reflecting:
                fluid.vy.data[:, ny-nghy:, :] = -fluid.vy.data[:, ny-nghy:, :]
        else:
            if ymin_reflecting:
                fluid.vy.data[:, :nghy, :] = -fluid.vy.data[:, :nghy, :]
            if ymax_reflecting:
                fluid.vy.data[:, ny-nghy:, :] = -fluid.vy.data[:, ny-nghy:, :]


class BoundaryConditions:
    """
    Class for managing boundary conditions.
    
    Translated from boundary.c.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize boundary conditions.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Get Y boundary types from parameters (radial in spherical/cylindrical)
        self.inner_boundary = params.get('INNERBOUNDARY', 'open')
        self.outer_boundary = params.get('OUTERBOUNDARY', 'open')

        # Get Z boundary types from parameters (vertical/colatitude)
        self.zmin_boundary = params.get('ZMINBOUNDARY', 'periodic')
        self.zmax_boundary = params.get('ZMAXBOUNDARY', 'periodic')

        # Number of ghost cells
        self.nghy = params.get('NGHY', 3)
        self.nghz = params.get('NGHZ', 3)

        # Boundary indices
        self.bounl = 0  # Left boundary
        self.bounr = grid.ny - 1  # Right boundary
        self.bounu = 0  # Upper boundary
        self.bound = grid.nz - 1  # Lower boundary
    
    def apply(self, field: 'Field', direction: str = 'all'):
        """
        Apply boundary conditions to a field.
        
        Args:
            field: Field object
            direction: Direction to apply ('x', 'y', 'z', 'all')
        """
        if direction in ('x', 'all'):
            self._apply_x_boundary(field)
        
        if direction in ('y', 'all'):
            self._apply_y_boundary(field)
        
        if direction in ('z', 'all'):
            self._apply_z_boundary(field)
    
    def _apply_x_boundary(self, field: 'Field'):
        """Apply X boundary conditions (typically periodic)."""
        apply_periodic_x(field.data, self.grid)
    
    def _apply_y_boundary(self, field: 'Field'):
        """Apply Y boundary conditions."""
        if self.inner_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=True)
        elif self.inner_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=True)
        
        if self.outer_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=False)
        elif self.outer_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=False)
    
    def _apply_z_boundary(self, field: 'Field'):
        """Apply Z boundary conditions (vertical/colatitude)."""
        # ZMIN boundary
        if self.zmin_boundary == 'reflecting':
            apply_reflecting_z(field.data, self.grid, lower=True, nghost=self.nghz)
        elif self.zmin_boundary == 'open':
            apply_open_z(field.data, self.grid, lower=True, nghost=self.nghz)
        # ZMAX boundary
        if self.zmax_boundary == 'reflecting':
            apply_reflecting_z(field.data, self.grid, lower=False, nghost=self.nghz)
        elif self.zmax_boundary == 'open':
            apply_open_z(field.data, self.grid, lower=False, nghost=self.nghz)


def apply_periodic_x(field: np.ndarray, grid: 'Grid'):
    """
    Apply periodic boundary conditions in X direction.

    Translated from boundary.c.

    Args:
        field: 3D field array
        grid: Grid object
    """
    # Periodic in X is automatic for most operations
    # This function can be used for explicit enforcement
    pass


def apply_open_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply open (outflow) boundary conditions in Y direction.

    Translated from boundary.c.

    Open boundaries allow material to flow out of the domain.

    Args:
        field: 3D field array
        grid: Grid object
        inner: True for inner boundary, False for outer
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape
    
    # Get ghost cell count from grid if available
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    
    # Check if field has ghost cells (shape larger than active grid)
    has_ghost_cells = ny > grid_ny

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # GPU implementation
        if has_ghost_cells:
            # Field has ghost cells - indices are offset
            if inner:
                # Inner boundary: copy from first active cell
                source = field[:, nghy, :].unsqueeze(1)  # First active cell
                field[:, :nghy, :] = source.expand(nx, nghy, nz)
            else:
                # Outer boundary: copy from last active cell
                source = field[:, nghy + grid_ny - 1, :].unsqueeze(1)
                field[:, nghy + grid_ny:, :] = source.expand(nx, nghy, nz)
        else:
            # No ghost cells in field - use nghost parameter
            if inner:
                source = field[:, nghost, :].unsqueeze(1)
                field[:, :nghost, :] = source.expand(nx, nghost, nz)
            else:
                source = field[:, ny - nghost - 1, :].unsqueeze(1)
                field[:, ny - nghost:, :] = source.expand(nx, nghost, nz)
    else:
        # CPU implementation
        if has_ghost_cells:
            if inner:
                for j in range(nghy):
                    for i in range(nx):
                        for k in range(nz):
                            field[i, j, k] = field[i, nghy, k]
            else:
                for j in range(nghy + grid_ny, ny):
                    for i in range(nx):
                        for k in range(nz):
                            field[i, j, k] = field[i, nghy + grid_ny - 1, k]
        else:
            if inner:
                for j in range(nghost):
                    for i in range(nx):
                        for k in range(nz):
                            field[i, j, k] = field[i, nghost, k]
            else:
                for j in range(ny - nghost, ny):
                    for i in range(nx):
                        for k in range(nz):
                            field[i, j, k] = field[i, ny - nghost - 1, k]


def apply_reflecting_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply reflecting boundary conditions in Y direction.

    Translated from closed_bc.c.

    Reflecting boundaries bounce material back into the domain.

    Args:
        field: 3D field array
        grid: Grid object
        inner: True for inner boundary, False for outer
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # GPU implementation
        if inner:
            for j in range(nghost):
                j_src = 2 * nghost - 1 - j
                field[:, j, :] = field[:, j_src, :]
        else:
            for j in range(ny - nghost, ny):
                j_src = 2 * (ny - nghost - 1) - j
                field[:, j, :] = field[:, j_src, :]
    else:
        # CPU implementation
        if inner:
            for j in range(nghost):
                j_src = 2 * nghost - 1 - j
                for i in range(nx):
                    for k in range(nz):
                        field[i, j, k] = field[i, j_src, k]
        else:
            for j in range(ny - nghost, ny):
                j_src = 2 * (ny - nghost - 1) - j
                for i in range(nx):
                    for k in range(nz):
                        field[i, j, k] = field[i, j_src, k]


def apply_open_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply open (outflow) boundary conditions in Z direction.

    Open boundaries allow material to flow out of the domain.

    Args:
        field: 3D field array
        grid: Grid object
        lower: True for lower boundary (ZMIN), False for upper (ZMAX)
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape
    
    # Get ghost cell count from grid if available
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    
    # Check if field has ghost cells (shape larger than active grid)
    has_ghost_cells = nz > grid_nz

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # GPU implementation
        if has_ghost_cells:
            # Field has ghost cells - indices are offset
            if lower:
                # Lower boundary: copy from first active cell
                source = field[:, :, nghz].unsqueeze(2)  # First active cell
                field[:, :, :nghz] = source.expand(nx, ny, nghz)
            else:
                # Upper boundary: copy from last active cell
                source = field[:, :, nghz + grid_nz - 1].unsqueeze(2)
                field[:, :, nghz + grid_nz:] = source.expand(nx, ny, nghz)
        else:
            # No ghost cells in field - use nghost parameter
            if lower:
                source = field[:, :, nghost].unsqueeze(2)
                field[:, :, :nghost] = source.expand(nx, ny, nghost)
            else:
                source = field[:, :, nz - nghost - 1].unsqueeze(2)
                field[:, :, nz - nghost:] = source.expand(nx, ny, nghost)
    else:
        # CPU implementation
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, nghz]
            else:
                for k in range(nghz + grid_nz, nz):
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, nghz + grid_nz - 1]
        else:
            if lower:
                for k in range(nghost):
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, nghost]
            else:
                for k in range(nz - nghost, nz):
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, nz - nghost - 1]


def apply_reflecting_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply reflecting boundary conditions in Z direction.

    Reflecting boundaries bounce material back into the domain.
    Used for half-disk simulations at the equator.

    Args:
        field: 3D field array
        grid: Grid object
        lower: True for lower boundary (ZMIN), False for upper (ZMAX)
        nghost: Number of ghost cells
    """
    nx, ny, nz = field.shape
    
    # Get ghost cell count from grid if available
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    
    # Check if field has ghost cells (shape larger than active grid)
    has_ghost_cells = nz > grid_nz

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # GPU implementation
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    k_src = 2 * nghz - 1 - k
                    field[:, :, k] = field[:, :, k_src]
            else:
                for k in range(nghz + grid_nz, nz):
                    k_src = 2 * (nghz + grid_nz - 1) - k
                    field[:, :, k] = field[:, :, k_src]
        else:
            if lower:
                for k in range(nghost):
                    k_src = 2 * nghost - 1 - k
                    field[:, :, k] = field[:, :, k_src]
            else:
                for k in range(nz - nghost, nz):
                    k_src = 2 * (nz - nghost - 1) - k
                    field[:, :, k] = field[:, :, k_src]
    else:
        # CPU implementation
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    k_src = 2 * nghz - 1 - k
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, k_src]
            else:
                for k in range(nghz + grid_nz, nz):
                    k_src = 2 * (nghz + grid_nz - 1) - k
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, k_src]
        else:
            if lower:
                for k in range(nghost):
                    k_src = 2 * nghost - 1 - k
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, k_src]
            else:
                for k in range(nz - nghost, nz):
                    k_src = 2 * (nz - nghost - 1) - k
                    for i in range(nx):
                        for j in range(ny):
                            field[i, j, k] = field[i, j, k_src]


def apply_shearing_periodic(
    field: np.ndarray,
    grid: 'Grid',
    shear: float,
    time: float,
    y_boundary: bool = False,
):
    """
    Apply shearing periodic boundary conditions.

    Translated from ShearingPeriodicBC.c.

    Shearing periodic boundaries are used for shearing box simulations.
    The X boundaries are periodic but with a shear offset.

    Args:
        field: 3D field array
        grid: Grid object
        shear: Shear rate
        time: Current simulation time
        y_boundary: Also apply Y boundary conditions
    """
    nx, ny, nz = field.shape

    # Compute shear offset
    delta_y = shear * time

    # Shift in Y index
    dy = grid.dy[0] if hasattr(grid, 'dy') else 1.0
    shift = int(delta_y / dy)

    # Apply shearing periodic in X
    if HAS_TORCH and isinstance(field, torch.Tensor):
        if shift != 0:
            field.copy_(torch.roll(field, shifts=shift, dims=0))
    else:
        if shift != 0:
            for k in range(nz):
                for j in range(ny):
                    field[:, j, k] = np.roll(field[:, j, k], shift)


def apply_open_boundary_gpu(field, nghost, nx, ny, nz, inner):
    """
    PyTorch vectorized open boundary conditions for GPU.

    Uses torch.vstack for efficient boundary stacking.
    """
    if inner:
        # Inner boundary: copy from first active cell (nghost)
        boundary_slice = slice(0, nghost)
        source = field[:, nghost, :].unsqueeze(1)  # Shape: (nx, 1, nz)
        field[:, boundary_slice, :] = source.expand(nx, nghost, nz)
    else:
        # Outer boundary: copy from last active cell (ny - nghost - 1)
        boundary_slice = slice(ny - nghost, ny)
        source = field[:, ny - nghost - 1, :].unsqueeze(1)  # Shape: (nx, 1, nz)
        field[:, boundary_slice, :] = source.expand(nx, nghost, nz)


def apply_reflecting_boundary_gpu(field, nghost, nx, ny, nz, inner):
    """
    PyTorch vectorized reflecting boundary conditions for GPU.

    Uses torch.vstack for efficient mirror indexing.
    """
    device = field.device
    dtype = field.dtype

    if inner:
        # Inner boundary: mirror around nghost
        for j in range(nghost):
            j_src = 2 * nghost - 1 - j
            field[:, j, :] = field[:, j_src, :]
    else:
        # Outer boundary: mirror around ny - nghost - 1
        for j in range(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j
            field[:, j, :] = field[:, j_src, :]


@jit(nopython=True, parallel=True)
def apply_open_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for open boundary conditions (CPU fallback).
    """
    if inner:
        for j in prange(nghost):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, nghost, k]
    else:
        for j in prange(ny - nghost, ny):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, ny - nghost - 1, k]


@jit(nopython=True, parallel=True)
def apply_reflecting_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for reflecting boundary conditions (CPU fallback).
    """
    if inner:
        for j in prange(nghost):
            j_src = 2 * nghost - 1 - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]
    else:
        for j in prange(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]


def apply_damping_zone(
    field: np.ndarray,
    target: np.ndarray,
    grid: 'Grid',
    damping_rate: float,
    dt: float,
    inner: bool = True,
    width: float = 0.1,
):
    """
    Apply damping zone (Stockholm boundary).

    Translated from stockholm.c.

    Damping zones gradually drive the solution toward a target state.

    Args:
        field: 3D field array to damp
        target: Target field values
        grid: Grid object
        damping_rate: Damping timescale
        dt: Time step
        inner: True for inner boundary, False for outer
        width: Width of damping zone as fraction of domain
    """
    nx, ny, nz = field.shape

    # Compute damping zone extent
    if inner:
        y_min = grid.ymin[0]
        y_max = y_min + width * (grid.ymax[-1] - grid.ymin[0])
    else:
        y_max = grid.ymax[-1]
        y_min = y_max - width * (grid.ymax[-1] - grid.ymin[0])

    # Apply damping
    for j in range(ny):
        y = grid.ymed[j]

        if inner and y < y_max:
            # Compute damping coefficient
            frac = (y_max - y) / (y_max - y_min)
            kappa = damping_rate * frac * frac

            # Apply damping
            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] += dt * kappa * (target[i, j, k] - field[i, j, k])

        elif not inner and y > y_min:
            frac = (y - y_min) / (y_max - y_min)
            kappa = damping_rate * frac * frac

            for i in range(nx):
                for k in range(nz):
                    field[i, j, k] += dt * kappa * (target[i, j, k] - field[i, j, k])


def apply_closed_boundary(
    vy: np.ndarray,
    vz: np.ndarray,
    grid: 'Grid',
    params: dict,
):
    """
    Apply closed (no-through-flow) boundary conditions.

    Translated from closed_bc.c - CloseBoundaries.

    Closed boundaries enforce zero normal velocity at the boundary,
    preventing flow through the boundary.

    Args:
        vy: Y velocity field (modified in place)
        vz: Z velocity field (modified in place)
        grid: Grid object
        params: Simulation parameters
    """
    nx, ny, nz = vy.shape
    nghy = grid.nghy if hasattr(grid, 'nghy') else 3
    nghz = grid.nghz if hasattr(grid, 'nghz') else 3

    # Check which boundaries are closed
    ymin_closed = params.get('YMINCLOSED', False)
    ymax_closed = params.get('YMAXCLOSED', False)
    zmin_closed = params.get('ZMINCLOSED', False)
    zmax_closed = params.get('ZMAXCLOSED', False)

    # Apply closed boundary at YMIN
    if ymin_closed:
        j = nghy  # First active Y cell
        for i in range(nx):
            for k in range(nz):
                vy[i, j, k] = 0.0

    # Apply closed boundary at YMAX
    if ymax_closed:
        j = ny - nghy - 1  # Last active Y cell
        for i in range(nx):
            for k in range(nz):
                vy[i, j, k] = 0.0

    # Apply closed boundary at ZMIN
    if zmin_closed:
        k = nghz  # First active Z cell
        for i in range(nx):
            for j in range(ny):
                vz[i, j, k] = 0.0

    # Apply closed boundary at ZMAX
    if zmax_closed:
        k = nz - nghz - 1  # Last active Z cell
        for i in range(nx):
            for j in range(ny):
                vz[i, j, k] = 0.0


def apply_dust_hole_boundary(
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    hole_radius: float = 0.0,
):
    """
    Apply dust hole boundary conditions.

    This creates a depleted region in the inner disk for dust,
    mimicking the effect of a planet clearing a gap.

    Args:
        density: Dust density field (modified in place)
        grid: Grid object
        params: Simulation parameters
        hole_radius: Radius of the dust hole
    """
    if hole_radius <= 0:
        return

    nx, ny, nz = density.shape
    ymed = grid.ymed

    for i in range(nx):
        for j in range(ny):
            r = ymed[j]
            if r < hole_radius:
                # Deplete dust inside the hole
                depletion_factor = (r / hole_radius) ** 2  # Smooth transition
                for k in range(nz):
                    density[i, j, k] *= depletion_factor


class ClosedBoundaryHandler:
    """
    Handler for closed boundary conditions.

    Translated from closed_bc.c.
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize closed boundary handler.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Get boundary flags
        self.ymin_closed = params.get('YMINCLOSED', False)
        self.ymax_closed = params.get('YMAXCLOSED', False)
        self.zmin_closed = params.get('ZMINCLOSED', False)
        self.zmax_closed = params.get('ZMAXCLOSED', False)

    def apply(self, fluid):
        """
        Apply closed boundaries to a fluid.

        Args:
            fluid: Fluid object
        """
        apply_closed_boundary(
            fluid.vy.data,
            fluid.vz.data,
            self.grid,
            self.params
        )


def closed_boundary_gpu(vy, vz, nx, ny, nz, nghy, nghz, ymin_closed, ymax_closed, zmin_closed, zmax_closed):
    """
    PyTorch vectorized closed boundary conditions for GPU.

    Uses torch.vstack for efficient boundary stacking.
    Enforces zero normal velocity at closed boundaries.
    """
    # YMIN closed
    if ymin_closed:
        vy[:, nghy, :] = 0.0

    # YMAX closed
    if ymax_closed:
        vy[:, ny - nghy - 1, :] = 0.0

    # ZMIN closed
    if zmin_closed:
        vz[:, :, nghz] = 0.0

    # ZMAX closed
    if zmax_closed:
        vz[:, :, nz - nghz - 1] = 0.0


@jit(nopython=True, parallel=True)
def closed_boundary_kernel(vy, vz, nx, ny, nz, nghy, nghz, ymin_closed, ymax_closed, zmin_closed, zmax_closed):
    """
    JIT-compiled kernel for closed boundary conditions (CPU fallback).
    """
    # YMIN closed
    if ymin_closed:
        j = nghy
        for i in prange(nx):
            for k in prange(nz):
                vy[i, j, k] = 0.0

    # YMAX closed
    if ymax_closed:
        j = ny - nghy - 1
        for i in prange(nx):
            for k in prange(nz):
                vy[i, j, k] = 0.0

    # ZMIN closed
    if zmin_closed:
        k = nghz
        for i in prange(nx):
            for j in prange(ny):
                vz[i, j, k] = 0.0

    # ZMAX closed
    if zmax_closed:
        k = nz - nghz - 1
        for i in prange(nx):
            for j in prange(ny):
                vz[i, j, k] = 0.0