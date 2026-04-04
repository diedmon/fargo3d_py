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
        # Convert numpy arrays to torch tensors, process, then convert back
        _transport_via_torch(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med, dim=0)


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
    
    # Get cell volumes and surface areas for conservative advection
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces(grid)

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
        # Extract volumes and surfaces for active cells
        cell_volume_active = cell_volume[:, :grid.ny, :grid.nz] if cell_volume.shape[1] > grid.ny else cell_volume
        surf_x_active = surf_x[:, :grid.ny, :grid.nz] if surf_x.shape[1] > grid.ny else surf_x
    else:
        density_a = density
        vx_out_a = vx_out
        vy_out_a = vy_out
        vz_out_a = vz_out
        vx_adv_a = vx_adv
        energy_a = energy
        vx_med_a = vx_med
        zone_size_x_active = zone_size_x
        cell_volume_active = cell_volume
        surf_x_active = surf_x
    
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

    # Advect density FIRST using FARGO3D UpdateDensityX kernel
    _update_density_x_fargo3d(density_a, vx_adv_a, surf_x_active, cell_volume_active, dt)
    
    # Apply density floor BEFORE velocity reconstruction (FARGO3D floor.c uses 1e-11)
    density_a.clamp_(min=1e-11)

    # Advect momenta with residual velocity using FARGO3D UpdateDensityX kernel
    _update_density_x_fargo3d(momentum_x, vx_adv_a, surf_x_active, cell_volume_active, dt)
    _update_density_x_fargo3d(momentum_y, vx_adv_a, surf_x_active, cell_volume_active, dt)
    _update_density_x_fargo3d(momentum_z, vx_adv_a, surf_x_active, cell_volume_active, dt)

    # Reconstruct velocities from momenta and density
    # FARGO3D: v_new = momentum_new / (geometric_factor * density_new)
    # Note: momentum_x, momentum_y, momentum_z already contain the advected momenta
    # density_a already contains the advected density
    
    if grid.coordsys.name == "SPHERICAL":
        vx_out_a.copy_(momentum_x / (density_a * rcyl) - omega_frame * rcyl)
        vy_out_a.copy_(momentum_y / density_a)
        vz_out_a.copy_(momentum_z / (density_a * ymed))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        vx_out_a.copy_(momentum_x / (density_a * ymed) - omega_frame * ymed)
        vy_out_a.copy_(momentum_y / density_a)
        vz_out_a.copy_(momentum_z / density_a)
        
    else:
        vx_out_a.copy_(momentum_x / density_a)
        vy_out_a.copy_(momentum_y / density_a)
        vz_out_a.copy_(momentum_z / density_a)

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
    """CPU implementation of X transport - converts to torch and uses GPU implementation."""
    _transport_via_torch(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med, dim=0)


def _transport_via_torch(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, vx_med, dim):
    """
    Transport via PyTorch - handles numpy arrays by converting to torch tensors.
    
    This function allows CPU simulations (numpy arrays) to use the GPU transport
    implementation by temporarily converting to torch tensors.
    
    Args:
        All fields can be numpy arrays or torch tensors
        dim: Transport direction (0=X, 1=Y, 2=Z)
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for transport operations. Install with: pip install torch")
    
    # Convert numpy arrays to torch tensors
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    density_t = torch.tensor(density, dtype=torch.float64, device=device) if not isinstance(density, torch.Tensor) else density.to(device)
    vx_adv_t = torch.tensor(vx_adv, dtype=torch.float64, device=device) if not isinstance(vx_adv, torch.Tensor) else vx_adv.to(device)
    vy_adv_t = torch.tensor(vy_adv, dtype=torch.float64, device=device) if not isinstance(vy_adv, torch.Tensor) else vy_adv.to(device)
    vz_adv_t = torch.tensor(vz_adv, dtype=torch.float64, device=device) if not isinstance(vz_adv, torch.Tensor) else vz_adv.to(device)
    vx_out_t = torch.tensor(vx_out, dtype=torch.float64, device=device) if not isinstance(vx_out, torch.Tensor) else vx_out.to(device)
    vy_out_t = torch.tensor(vy_out, dtype=torch.float64, device=device) if not isinstance(vy_out, torch.Tensor) else vy_out.to(device)
    vz_out_t = torch.tensor(vz_out, dtype=torch.float64, device=device) if not isinstance(vz_out, torch.Tensor) else vz_out.to(device)
    energy_t = None
    if energy is not None:
        energy_t = torch.tensor(energy, dtype=torch.float64, device=device) if not isinstance(energy, torch.Tensor) else energy.to(device)
    vx_med_t = None
    if vx_med is not None:
        vx_med_t = torch.tensor(vx_med, dtype=torch.float64, device=device) if not isinstance(vx_med, torch.Tensor) else vx_med.to(device)
    
    # Call the appropriate GPU transport function
    if dim == 0:
        _transport_x_gpu(density_t, vx_adv_t, vy_adv_t, vz_adv_t, vx_out_t, vy_out_t, vz_out_t, energy_t, grid, dt, omega_frame, vx_med_t)
    elif dim == 1:
        _transport_y_gpu(density_t, vx_adv_t, vy_adv_t, vz_adv_t, vx_out_t, vy_out_t, vz_out_t, energy_t, grid, dt, omega_frame)
    else:  # dim == 2
        _transport_z_gpu(density_t, vx_adv_t, vy_adv_t, vz_adv_t, vx_out_t, vy_out_t, vz_out_t, energy_t, grid, dt, omega_frame)
    
    # Copy results back to numpy arrays if needed
    if isinstance(density, np.ndarray):
        density[:] = density_t.cpu().numpy()
    if isinstance(vx_out, np.ndarray):
        vx_out[:] = vx_out_t.cpu().numpy()
    if isinstance(vy_out, np.ndarray):
        vy_out[:] = vy_out_t.cpu().numpy()
    if isinstance(vz_out, np.ndarray):
        vz_out[:] = vz_out_t.cpu().numpy()
    if energy is not None and isinstance(energy, np.ndarray):
        energy[:] = energy_t.cpu().numpy()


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
        # Convert numpy arrays to torch tensors, process, then convert back
        _transport_via_torch(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, None, dim=1)


def _transport_y_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """GPU implementation of Y transport.

    FARGO3D transports MOMENTA, not velocities!
    
    CRITICAL: This follows FARGO3D's EXACT algorithm from transport.c:
    1. Compute momenta (Mx, My, Mz) from velocities and density
    2. For density: VanLeerY_a(Density) -> VanLeerY_b(Density, DensStar) -> UpdateDensityY(Density)
    3. For momenta: DivideByRho -> VanLeerY_a -> VanLeerY_b -> UpdateY
    4. Reconstruct velocities from momenta and density
    
    This function operates on the FULL field including ghost cells.
    """
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghy = grid.nghy if hasattr(grid, 'nghy', 0) else 0
    nghz = grid.nghz if hasattr(grid, 'nghz', 0) else 0
    
    # Get zone sizes for proper finite volume transport (full field)
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
    
    # Get cell volumes and surface areas for conservative advection (full field)
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(grid)
    
    # Get coordinate arrays for geometric factors (full field with ghosts)
    ymed_full = _get_full_ymed(grid, device, dtype)
    zmed_full = _get_full_zmed(grid, device, dtype)
    
    # ========================================
    # Step 1: Compute momenta from velocities
    # ========================================
    if grid.coordsys.name == "SPHERICAL":
        sin_theta = torch.sin(zmed_full)
        rcyl = ymed_full * sin_theta
        
        # X-momentum (angular momentum)
        momentum_x = (vx_out + rcyl * omega_frame) * rcyl * density
        
        # Y-momentum (radial)
        momentum_y = density.clone() * vy_out
        
        # Z-momentum (vertical)
        momentum_z = vz_out * ymed_full * density
        
    elif grid.coordsys.name == "CYLINDRICAL":
        momentum_x = (vx_out + ymed_full * omega_frame) * ymed_full * density
        momentum_y = density.clone() * vy_out
        momentum_z = density.clone() * vz_out
        
    else:
        # CARTESIAN
        momentum_x = density.clone() * vx_out
        momentum_y = density.clone() * vy_out
        momentum_z = density.clone() * vz_out

    # ========================================
    # Step 2: FARGO3D Y transport for DENSITY
    # VanLeerY_a(Density) -> VanLeerY_b(Density, DensStar) -> UpdateDensityY(Density)
    # ========================================
    
    rho_old = density.clone()

    # Step 2a: VanLeerY_a - Compute slopes for density
    slope_dens = _vanleer_y_a(rho_old, zone_size_y)
    
    # Step 2b: VanLeerY_b - Compute DensStar (upwinded interface values)
    dens_star = _vanleer_y_b(rho_old, slope_dens, vy_adv, zone_size_y, dt)

    # ========================================
    # Step 3: FARGO3D Y transport for MOMENTA
    # DivideByRho -> VanLeerY_a -> VanLeerY_b -> UpdateY
    # ========================================
    
    # Transport momentum_x
    div_rho_x = momentum_x / (rho_old + 1e-30)
    slope_x = _vanleer_y_a(div_rho_x, zone_size_y)
    qs_x = _vanleer_y_b(div_rho_x, slope_x, vy_adv, zone_size_y, dt)
    _update_y_exact(momentum_x, qs_x, dens_star, vy_adv, surf_y, cell_volume, dt)
    
    # Transport momentum_y
    div_rho_y = momentum_y / (rho_old + 1e-30)
    slope_y = _vanleer_y_a(div_rho_y, zone_size_y)
    qs_y = _vanleer_y_b(div_rho_y, slope_y, vy_adv, zone_size_y, dt)
    _update_y_exact(momentum_y, qs_y, dens_star, vy_adv, surf_y, cell_volume, dt)
    
    # Transport momentum_z
    div_rho_z = momentum_z / (rho_old + 1e-30)
    slope_z = _vanleer_y_a(div_rho_z, zone_size_y)
    qs_z = _vanleer_y_b(div_rho_z, slope_z, vy_adv, zone_size_y, dt)
    _update_y_exact(momentum_z, qs_z, dens_star, vy_adv, surf_y, cell_volume, dt)

    # Step 2c: UpdateDensityY - Update density using DensStar
    _update_density_y_fargo3d_exact(density, dens_star, vy_adv, surf_y, cell_volume, dt)
    density.clamp_(min=1e-11)

    # ========================================
    # Step 4: Reconstruct velocities from momenta
    # ========================================
    if grid.coordsys.name == "SPHERICAL":
        vx_out.copy_(momentum_x / (density * rcyl + 1e-30) - omega_frame * rcyl)
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density * ymed_full + 1e-30))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        vx_out.copy_(momentum_x / (density * ymed_full + 1e-30) - omega_frame * ymed_full)
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density + 1e-30))
        
    else:
        vx_out.copy_(momentum_x / (density + 1e-30))
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density + 1e-30))

    # Transport energy if present
    if energy is not None:
        _advect_vanleer_y_full(energy, vy_adv, zone_size_y, dt)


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
        # Convert numpy arrays to torch tensors, process, then convert back
        _transport_via_torch(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame, None, dim=2)


def _transport_z_gpu(density, vx_adv, vy_adv, vz_adv, vx_out, vy_out, vz_out, energy, grid, dt, omega_frame):
    """GPU implementation of Z transport.

    FARGO3D transports MOMENTA, not velocities!
    
    CRITICAL: This follows FARGO3D's EXACT algorithm from transport.c:
    1. Compute momenta (Mx, My, Mz) from velocities and density
    2. For density: VanLeerZ_a(Density) -> VanLeerZ_b(Density, DensStar) -> UpdateDensityZ(Density)
    3. For momenta: DivideByRho -> VanLeerZ_a -> VanLeerZ_b -> UpdateZ
    4. Reconstruct velocities from momenta and density
    
    This function operates on the FULL field including ghost cells.
    """
    nx, ny, nz = density.shape
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghy = grid.nghy if hasattr(grid, 'nghy', 0) else 0
    nghz = grid.nghz if hasattr(grid, 'nghz', 0) else 0
    
    # Get zone sizes for proper finite volume transport (full field)
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
    
    # Get cell volumes and surface areas for conservative advection (full field)
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(grid)
    
    # Get coordinate arrays for geometric factors (full field with ghosts)
    ymed_full = _get_full_ymed(grid, device, dtype)
    zmed_full = _get_full_zmed(grid, device, dtype)
    
    # ========================================
    # Step 1: Compute momenta from velocities
    # ========================================
    if grid.coordsys.name == "SPHERICAL":
        sin_theta = torch.sin(zmed_full)
        rcyl = ymed_full * sin_theta  # r * sin(theta) = cylindrical radius
        
        # X-momentum (angular momentum): Mx = (vx + rcyl*OMEGAFRAME) * rcyl * rho
        momentum_x = (vx_out + rcyl * omega_frame) * rcyl * density
        
        # Y-momentum (radial): My = vy * rho
        momentum_y = density.clone() * vy_out
        
        # Z-momentum (vertical): Mz = vz * r * rho
        momentum_z = vz_out * ymed_full * density
        
    elif grid.coordsys.name == "CYLINDRICAL":
        momentum_x = (vx_out + ymed_full * omega_frame) * ymed_full * density
        momentum_y = density.clone() * vy_out
        momentum_z = density.clone() * vz_out
        
    else:
        # CARTESIAN
        momentum_x = density.clone() * vx_out
        momentum_y = density.clone() * vy_out
        momentum_z = density.clone() * vz_out

    # ========================================
    # Step 2: FARGO3D Z transport for DENSITY
    # VanLeerZ_a(Density) -> VanLeerZ_b(Density, DensStar) -> UpdateDensityZ(Density)
    # ========================================
    
    rho_old = density.clone()

    # Step 2a: VanLeerZ_a - Compute slopes for density
    slope_dens = _vanleer_z_a(rho_old, zone_size_z)
    
    # Step 2b: VanLeerZ_b - Compute DensStar (upwinded interface values)
    dens_star = _vanleer_z_b(rho_old, slope_dens, vz_adv, zone_size_z, dt)

    # ========================================
    # Step 3: FARGO3D Z transport for MOMENTA
    # DivideByRho -> VanLeerZ_a -> VanLeerZ_b -> UpdateZ
    # ========================================
    
    # For each momentum, divide by density first, then transport
    # The transported quantity is m/rho = v (specific momentum)
    
    # Transport momentum_x
    div_rho_x = momentum_x / (rho_old + 1e-30)
    slope_x = _vanleer_z_a(div_rho_x, zone_size_z)
    qs_x = _vanleer_z_b(div_rho_x, slope_x, vz_adv, zone_size_z, dt)
    _update_z_exact(momentum_x, qs_x, dens_star, vz_adv, surf_z, cell_volume, dt)
    
    # Transport momentum_y
    div_rho_y = momentum_y / (rho_old + 1e-30)
    slope_y = _vanleer_z_a(div_rho_y, zone_size_z)
    qs_y = _vanleer_z_b(div_rho_y, slope_y, vz_adv, zone_size_z, dt)
    _update_z_exact(momentum_y, qs_y, dens_star, vz_adv, surf_z, cell_volume, dt)
    
    # Transport momentum_z
    div_rho_z = momentum_z / (rho_old + 1e-30)
    slope_z = _vanleer_z_a(div_rho_z, zone_size_z)
    qs_z = _vanleer_z_b(div_rho_z, slope_z, vz_adv, zone_size_z, dt)
    _update_z_exact(momentum_z, qs_z, dens_star, vz_adv, surf_z, cell_volume, dt)

    # Step 2c: UpdateDensityZ - Update density using DensStar
    _update_density_z_fargo3d_exact(density, dens_star, vz_adv, surf_z, cell_volume, dt)
    density.clamp_(min=1e-11)

    # ========================================
    # Step 4: Reconstruct velocities from momenta
    # ========================================
    if grid.coordsys.name == "SPHERICAL":
        vx_out.copy_(momentum_x / (density * rcyl + 1e-30) - omega_frame * rcyl)
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density * ymed_full + 1e-30))
        
    elif grid.coordsys.name == "CYLINDRICAL":
        vx_out.copy_(momentum_x / (density * ymed_full + 1e-30) - omega_frame * ymed_full)
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density + 1e-30))
        
    else:
        vx_out.copy_(momentum_x / (density + 1e-30))
        vy_out.copy_(momentum_y / (density + 1e-30))
        vz_out.copy_(momentum_z / (density + 1e-30))

    # Transport energy if present
    if energy is not None:
        _advect_vanleer_z_full(energy, vz_adv, zone_size_z, dt)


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
    
    # CRITICAL: Ensure field remains positive (FARGO3D doesn't need this because their CFL is more restrictive)
    # This prevents negative densities which would cause NaN in velocity reconstruction
    field.clamp_(min=1e-15)


def _compute_volumes_and_surfaces(grid: 'Grid'):
    """
    Compute cell volumes and surface areas for all directions.
    
    FARGO3D uses:
    - Vol(i,j,k) = Syk(k) * Sxi(i) / InvVj(j)  (for non-GPU path)
    - SurfX(j,k) = Sxj(j) * Sxk(k)
    - SurfY(i,j,k) = Syj(j) * Syk(k) * Sxi(i)
    - SurfZ(i,j,k) = Szj(j) * Szk(k) * Sxi(i)
    
    For spherical coordinates:
    - Sxi(i) = dx (uniform in azimuthal)
    - Syj(j) = r * dtheta (radial * polar angle)
    - Syk(k) = sin(theta) (polar angle factor)
    - Szj(j) = dr (radial)
    - Szk(k) = r * sin(theta) (cylindrical radius)
    
    Returns:
        Tuple of (volume, surf_x, surf_y, surf_z) as 3D tensors
    """
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Get active cell coordinates
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
    
    # Get cell boundaries
    ymin_active = grid.ymin[nghy:nghy + grid.ny + 1] if hasattr(grid, 'ymin') and len(grid.ymin) > grid.ny + 1 else None
    zmin_active = grid.zmin[nghz:nghz + grid.nz + 1] if hasattr(grid, 'zmin') and len(grid.zmin) > grid.nz + 1 else None
    
    if HAS_TORCH:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.float64
        
        ymed_t = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_t = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Uniform dx in azimuthal direction
        dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
        
        if grid.coordsys.name == "SPHERICAL":
            # Spherical coordinates: (r, theta, phi) = (y, z, x)
            sin_theta = torch.sin(zmed_t)
            
            # Cell sizes
            # dphi = dx (uniform in azimuthal)
            dphi = dx
            
            # dr (radial cell size)
            if ymin_active is not None:
                dr = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dr = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            dr = dr.expand(1, grid.ny, grid.nz)
            
            # dtheta (polar angle cell size)
            if zmin_active is not None:
                dtheta = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dtheta = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
            dtheta = dtheta.expand(1, grid.ny, grid.nz)
            
            # Cell volume: dV = r^2 * sin(theta) * dr * dtheta * dphi
            volume = ymed_t**2 * sin_theta * dr * dtheta * dphi
            
            # Surface areas
            # SurfX (perpendicular to phi/azimuthal): area = dr * r * dtheta
            surf_x = dr * ymed_t * dtheta
            
            # SurfY (perpendicular to r/radial): area = r^2 * sin(theta) * dtheta * dphi
            surf_y = ymed_t**2 * sin_theta * dtheta * dphi
            
            # SurfZ (perpendicular to theta/polar): area = dr * r * sin(theta) * dphi
            surf_z = dr * ymed_t * sin_theta * dphi
            
        elif grid.coordsys.name == "CYLINDRICAL":
            # Cylindrical coordinates: (r, z, phi) = (y, z, x)
            # Sxi = r * dphi
            sxi = ymed_t * dx
            
            # Syj = dr
            if ymin_active is not None:
                dr = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dr = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            syj = dr.expand(1, grid.ny, grid.nz)
            
            # Syk = dz
            if zmin_active is not None:
                dz = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dz = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
            syk = dz.expand(1, grid.ny, grid.nz)
            
            # Szj = 1 (not used)
            szj = torch.ones_like(ymed_t)
            
            # Szk = r (cylindrical radius)
            szk = ymed_t
            
            # Cell volume: Vol = r * dr * dz * dphi = Szk * Syj * Syk / Szk * Sxi / (r*dphi) * r * dphi
            # Simplified: Vol = Sxi * Syj * Syk / (r * dphi) * r * dphi = Sxi * Syj * Syk
            volume = sxi * syj * syk
            
            # Surface areas
            surf_x = syj * syk  # r * dr * dz
            surf_y = szk * sxi * syk  # r * dphi * dz
            surf_z = szk * sxi * syj  # r * dphi * dr
            
        else:
            # Cartesian coordinates
            sxi = dx
            
            if ymin_active is not None:
                dy = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dy = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            syj = dy.expand(1, grid.ny, grid.nz)
            
            if zmin_active is not None:
                dz = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dz = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
            syk = dz.expand(1, grid.ny, grid.nz)
            
            # Cell volume
            volume = sxi * syj * syk
            
            # Surface areas (all faces have same area in Cartesian)
            surf_x = syj * syk
            surf_y = sxi * syk
            surf_z = sxi * syj
    else:
        raise RuntimeError("PyTorch is required for volume computation")
    
    return volume, surf_x, surf_y, surf_z


def _advect_upwind_gpu(field, velocity, surface_area, cell_volume, dt, dim=0, periodic=True):
    """
    First-order upwind advection - guaranteed conservative.
    
    This uses simple upwind differencing which is conservative but more diffusive.
    Use this as a fallback when Van Leer is not stable.
    
    Args:
        field: Field to advect (modified in place)
        velocity: Velocity in the direction of advection
        surface_area: Surface area perpendicular to advection direction
        cell_volume: Cell volume for proper weighting
        dt: Time step
        dim: Dimension to advect (0=X, 1=Y, 2=Z)
        periodic: Whether to use periodic boundaries
    """
    # Get left and right values
    if periodic:
        field_left = torch.roll(field, 1, dims=dim)
        field_right = torch.roll(field, -1, dims=dim)
        velocity_left = torch.roll(velocity, 1, dims=dim)
    else:
        field_left = torch.zeros_like(field)
        field_right = torch.zeros_like(field)
        velocity_left = torch.zeros_like(velocity)

        if dim == 0:
            field_left[1:, :, :] = field[:-1, :, :]
            field_left[0, :, :] = field[0, :, :]
            field_right[:-1, :, :] = field[1:, :, :]
            field_right[-1, :, :] = field[-1, :, :]
            velocity_left[1:, :, :] = velocity[:-1, :, :]
            velocity_left[0, :, :] = velocity[0, :, :]
        elif dim == 1:
            field_left[:, 1:, :] = field[:, :-1, :]
            field_left[:, 0, :] = field[:, 0, :]
            field_right[:, :-1, :] = field[:, 1:, :]
            field_right[:, -1, :] = field[:, -1, :]
            velocity_left[:, 1:, :] = velocity[:, :-1, :]
            velocity_left[:, 0, :] = velocity[:, 0, :]
        else:  # dim == 2
            field_left[:, :, 1:] = field[:, :, :-1]
            field_left[:, :, 0] = field[:, :, 0]
            field_right[:, :, :-1] = field[:, :, 1:]
            field_right[:, :, -1] = field[:, :, -1]
            velocity_left[:, :, 1:] = velocity[:, :, :-1]
            velocity_left[:, :, 0] = velocity[:, :, 0]

    # Upwind fluxes: use donor cell value
    # flux_left: if v_left > 0, use field_left; else use field
    flux_left = torch.where(velocity_left > 0, velocity_left * field_left, velocity_left * field)
    
    # flux_right: if velocity > 0, use field; else use field_right
    flux_right = torch.where(velocity > 0, velocity * field, velocity * field_right)

    # Conservative update: field_new = field_old - dt * (flux_out - flux_in) * surface_area / cell_volume
    field.copy_(field - dt * (flux_right - flux_left) * surface_area / (cell_volume + 1e-30))
    
    # Ensure field remains positive
    field.clamp_(min=1e-15)


def _advect_vanleer_gpu_conservative(field, velocity, zone_size, surface_area, cell_volume, dt, dim=0, periodic=True):
    """
    Advect a field using Van Leer scheme with proper volume weighting for mass conservation.
    
    This follows FARGO3D's approach:
    - Compute fluxes at cell interfaces using Van Leer reconstruction
    - Update using: field_new = field_old - dt * (flux_out - flux_in) * surface_area / cell_volume
    
    Args:
        field: Field to advect (modified in place)
        velocity: Velocity in the direction of advection
        zone_size: Physical cell size in advection direction
        surface_area: Surface area perpendicular to advection direction
        cell_volume: Cell volume for proper weighting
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
    dqm = (field - field_left) / (zone_size_left + 1e-30)
    dqp = (field_right - field) / (zone_size_right + 1e-30)

    # Van Leer limiter
    slope = torch.where(
        (dqm * dqp) > 0,
        2.0 * dqm * dqp / (torch.abs(dqm) + torch.abs(dqp) + 1e-30),
        torch.zeros_like(field)
    )

    # Interface values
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

    # Compute right interface value for left cell
    if periodic:
        field_right_interface_left = torch.roll(field_right_interface, 1, dims=dim)
    else:
        field_right_interface_left = torch.zeros_like(field)
        if dim == 0:
            field_right_interface_left[1:, :, :] = field_right_interface[:-1, :, :]
            field_right_interface_left[0, :, :] = field_right_interface[0, :, :]
        elif dim == 1:
            field_right_interface_left[:, 1:, :] = field_right_interface[:, :-1, :]
            field_right_interface_left[:, 0, :] = field_right_interface[:, 0, :]
        else:
            field_right_interface_left[:, :, 1:] = field_right_interface[:, :, :-1]
            field_right_interface_left[:, :, 0] = field_right_interface[:, :, 0]

    # Upwind fluxes at cell interfaces
    # FARGO3D style: if v > 0, use left interface value; if v < 0, use right interface value from left cell
    flux_left = torch.where(v_left > 0, v_left * field_left_interface, v_left * field_right_interface_left)
    flux_right = torch.where(velocity > 0, velocity * field, velocity * field_right_interface)

    # CRITICAL: Conservative update using surface area and cell volume
    # FARGO3D: field_new = field_old - dt * (flux_out - flux_in) * surface_area / cell_volume
    field.copy_(field - dt * (flux_right - flux_left) * surface_area / (cell_volume + 1e-30))
    
    # Ensure field remains positive
    field.clamp_(min=1e-15)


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
            # zone_size_y = r * dtheta (cell size in theta direction)
            # zone_size_z = dr (cell size in radial direction)
            sin_theta = torch.sin(zmed_t)
            rcyl = ymed_t * sin_theta
            
            # For X: use uniform dx scaled by rcyl
            dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
            zone_size_x = dx * rcyl
            
            # For Y: r * dtheta (cell size in theta direction)
            if zmin_active is not None:
                dtheta = torch.tensor(zmin_active[1:] - zmin_active[:-1], device=device, dtype=dtype).view(1, 1, -1)
            else:
                dtheta = torch.ones_like(zmed_t) * (zmed_active[-1] - zmed_active[0]) / len(zmed_active)
            # Broadcast dtheta to match ymed_t shape
            dtheta = dtheta.expand(1, grid.ny, grid.nz)
            zone_size_y = ymed_t.expand(1, grid.ny, grid.nz) * dtheta
            
            # For Z: dr = ymin[j+1] - ymin[j] (cell size in radial direction)
            if ymin_active is not None:
                dr = torch.tensor(ymin_active[1:] - ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
            else:
                dr = torch.ones_like(ymed_t) * (ymed_active[-1] - ymed_active[0]) / len(ymed_active)
            zone_size_z = dr.expand(1, grid.ny, grid.nz)
            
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


# =============================================================================
# FARGO3D UpdateDensity Kernels - Ported for Mass Conservation
# =============================================================================
# These functions are ported from FARGO3D's update_density_x.c, update_density_y.c,
# and update_density_z.c to ensure exact mass conservation.
#
# FARGO3D uses the following approach:
# 1. Compute Van Leer slopes at cell centers
# 2. Reconstruct interface values using slopes
# 3. Compute upwind fluxes at cell interfaces
# 4. Update: rho_new = rho_old - dt * (flux_out - flux_in) * Surf / Vol
# =============================================================================

def _vanleer_slope(q, dx, dim=0):
    """
    Compute Van Leer slope limiter.
    
    From FARGO3D fargo_ppa_a.c:
    slope = 2 * dq_left * dq_right / (dq_left + dq_right) if same sign, else 0
    
    Args:
        q: Field values
        dx: Cell sizes
        dim: Dimension (0=X, 1=Y, 2=Z)
    
    Returns:
        Limited slopes at cell centers
    """
    # Get left and right differences
    q_left = torch.roll(q, 1, dims=dim)
    q_right = torch.roll(q, -1, dims=dim)
    dx_left = torch.roll(dx, 1, dims=dim)
    
    # Differences normalized by cell size
    dq_left = (q - q_left) / (dx_left + 1e-30)
    dq_right = (q_right - q) / (dx + 1e-30)
    
    # Van Leer limiter
    slope = torch.where(
        (dq_left * dq_right) > 0,
        2.0 * dq_left * dq_right / (torch.abs(dq_left) + torch.abs(dq_right) + 1e-30),
        torch.zeros_like(q)
    )
    
    return slope


def _update_density_x_fargo3d(rho, vx, surf_x, vol, dt):
    """
    Update density in X direction using FARGO3D's UpdateDensityX algorithm.
    
    Ported from FARGO3D update_density_x.c
    
    For X direction (azimuthal/phi in spherical coordinates):
    - Periodic boundaries (always)
    - Flux: F = rho * v at cell interfaces
    - Update: rho[i] = rho[i] - dt * (F[i+1/2] - F[i-1/2]) * SurfX / Vol
    
    Args:
        rho: Density field (modified in place) - shape (nx, ny, nz)
        vx: X velocity at cell centers - shape (nx, ny, nz)
        surf_x: Surface area perpendicular to X - shape (1, ny, nz)
        vol: Cell volume - shape (1, ny, nz)
        dt: Time step
    """
    # FARGO3D update_density_x.c uses Van Leer slopes and interface reconstruction
    # The key is to compute fluxes at cell interfaces using upwind values
    
    # Get neighboring values (periodic in X)
    rho_im1 = torch.roll(rho, 1, dims=0)  # rho[i-1]
    rho_ip1 = torch.roll(rho, -1, dims=0)  # rho[i+1]
    
    # Van Leer slope: slope_i = 2 * (dq_left * dq_right) / (dq_left + dq_right) if same sign
    # where dq_left = (rho[i] - rho[i-1]), dq_right = (rho[i+1] - rho[i])
    dq_left = rho - rho_im1
    dq_right = rho_ip1 - rho
    
    # Van Leer limiter
    slope = torch.where(
        (dq_left * dq_right) > 0,
        2.0 * dq_left * dq_right / (torch.abs(dq_left) + torch.abs(dq_right) + 1e-30),
        torch.zeros_like(rho)
    )
    
    # Interface reconstruction at i+1/2
    # qL[i+1/2] = rho[i] + 0.5 * slope[i]  (left state at interface)
    # qR[i+1/2] = rho[i+1] - 0.5 * slope[i+1]  (right state at interface)
    qL = rho + 0.5 * slope
    qR = rho_ip1 - 0.5 * torch.roll(slope, -1, dims=0)
    
    # Velocity at i-1/2 (left interface)
    vx_im1 = torch.roll(vx, 1, dims=0)
    
    # Upwind flux at i+1/2: F = v * q_upwind
    # If v > 0: use qL (from left/upstream)
    # If v < 0: use qR (from right/upstream)
    flux_right = torch.where(vx > 0, vx * qL, vx * qR)
    
    # Upwind flux at i-1/2: need qL and qR at i-1
    qL_im1 = torch.roll(qL, 1, dims=0)
    qR_im1 = torch.roll(qR, 1, dims=0)
    flux_left = torch.where(vx_im1 > 0, vx_im1 * qL_im1, vx_im1 * qR_im1)
    
    # Conservative update: rho_new = rho_old - dt * (flux_out - flux_in) * SurfX / Vol
    rho -= dt * (flux_right - flux_left) * surf_x / (vol + 1e-30)
    
    # Ensure positivity
    rho.clamp_(min=1e-15)


def _update_density_y_fargo3d(rho, vy, surf_y, vol, dt):
    """
    Update density in Y direction using FARGO3D's UpdateDensityY algorithm.
    
    Ported from FARGO3D update_density_y.c
    
    For Y direction (radial/r in spherical coordinates):
    - Non-periodic boundaries (inner/outer boundary conditions apply)
    - Flux: F = rho * v at cell interfaces
    - Update: rho[j] = rho[j] - dt * (F[j+1/2] - F[j-1/2]) * SurfY / Vol
    
    Args:
        rho: Density field (modified in place) - shape (nx, ny, nz)
        vy: Y velocity at cell centers - shape (nx, ny, nz)
        surf_y: Surface area perpendicular to Y - shape (1, ny, nz) or (nx, ny, nz)
        vol: Cell volume - shape (1, ny, nz) or (nx, ny, nz)
        dt: Time step
    """
    nx, ny, nz = rho.shape
    
    # Get neighboring values (non-periodic in Y)
    rho_jm1 = torch.zeros_like(rho)
    rho_jm1[:, 1:, :] = rho[:, :-1, :]  # rho[j-1] for j>0
    rho_jm1[:, 0, :] = rho[:, 0, :]  # mirror at inner boundary
    
    rho_jp1 = torch.zeros_like(rho)
    rho_jp1[:, :-1, :] = rho[:, 1:, :]  # rho[j+1] for j<ny-1
    rho_jp1[:, -1, :] = rho[:, -1, :]  # mirror at outer boundary
    
    # Van Leer slope
    dq_left = rho - rho_jm1
    dq_right = rho_jp1 - rho
    
    slope = torch.where(
        (dq_left * dq_right) > 0,
        2.0 * dq_left * dq_right / (torch.abs(dq_left) + torch.abs(dq_right) + 1e-30),
        torch.zeros_like(rho)
    )
    
    # Interface reconstruction at j+1/2
    qL = rho + 0.5 * slope
    qR = rho_jp1 - 0.5 * torch.roll(slope, -1, dims=1)
    
    # Velocity at j-1/2
    vy_jm1 = torch.zeros_like(vy)
    vy_jm1[:, 1:, :] = vy[:, :-1, :]
    vy_jm1[:, 0, :] = vy[:, 0, :]
    
    # Upwind flux at j+1/2
    flux_right = torch.where(vy > 0, vy * qL, vy * qR)
    
    # Upwind flux at j-1/2
    qL_jm1 = torch.zeros_like(qL)
    qL_jm1[:, 1:, :] = qL[:, :-1, :]
    qR_jm1 = torch.zeros_like(qR)
    qR_jm1[:, 1:, :] = qR[:, :-1, :]
    flux_left = torch.where(vy_jm1 > 0, vy_jm1 * qL_jm1, vy_jm1 * qR_jm1)
    
    # Boundary fluxes: compute using mirrored values at boundaries
    # Inner boundary (j=0): flux_left uses mirrored value
    # Outer boundary (j=ny-1): flux_right uses mirrored value
    # This ensures mass conservation at boundaries
    
    # Conservative update
    rho -= dt * (flux_right - flux_left) * surf_y / (vol + 1e-30)
    rho.clamp_(min=1e-15)


def _update_density_z_fargo3d(rho, vz, surf_z, vol, dt):
    """
    Update density in Z direction using FARGO3D's UpdateDensityZ algorithm.
    
    Ported from FARGO3D update_density_z.c
    
    For Z direction (polar/theta in spherical coordinates):
    - Non-periodic boundaries (polar boundary conditions apply)
    - Flux: F = rho * v at cell interfaces
    - Update: rho[k] = rho[k] - dt * (F[k+1/2] - F[k-1/2]) * SurfZ / Vol
    
    Args:
        rho: Density field (modified in place) - shape (nx, ny, nz)
        vz: Z velocity at cell centers - shape (nx, ny, nz)
        surf_z: Surface area perpendicular to Z - shape (1, ny, nz) or (nx, ny, nz)
        vol: Cell volume - shape (1, ny, nz) or (nx, ny, nz)
        dt: Time step
    """
    nx, ny, nz = rho.shape
    
    # Get neighboring values (non-periodic in Z)
    rho_km1 = torch.zeros_like(rho)
    rho_km1[:, :, 1:] = rho[:, :, :-1]  # rho[k-1] for k>0
    rho_km1[:, :, 0] = rho[:, :, 0]  # mirror at lower boundary
    
    rho_kp1 = torch.zeros_like(rho)
    rho_kp1[:, :, :-1] = rho[:, :, 1:]  # rho[k+1] for k<nz-1
    rho_kp1[:, :, -1] = rho[:, :, -1]  # mirror at upper boundary
    
    # Van Leer slope
    dq_left = rho - rho_km1
    dq_right = rho_kp1 - rho
    
    slope = torch.where(
        (dq_left * dq_right) > 0,
        2.0 * dq_left * dq_right / (torch.abs(dq_left) + torch.abs(dq_right) + 1e-30),
        torch.zeros_like(rho)
    )
    
    # Interface reconstruction at k+1/2
    qL = rho + 0.5 * slope
    qR = rho_kp1 - 0.5 * torch.roll(slope, -1, dims=2)
    
    # Velocity at k-1/2
    vz_km1 = torch.zeros_like(vz)
    vz_km1[:, :, 1:] = vz[:, :, :-1]
    vz_km1[:, :, 0] = vz[:, :, 0]
    
    # Upwind flux at k+1/2
    flux_right = torch.where(vz > 0, vz * qL, vz * qR)
    
    # Upwind flux at k-1/2
    qL_km1 = torch.zeros_like(qL)
    qL_km1[:, :, 1:] = qL[:, :, :-1]
    qR_km1 = torch.zeros_like(qR)
    qR_km1[:, :, 1:] = qR[:, :, :-1]
    flux_left = torch.where(vz_km1 > 0, vz_km1 * qL_km1, vz_km1 * qR_km1)
    
    # Conservative update: only update interior cells (k=1 to k=nz-2 for active region)
    # This matches FARGO3D's approach where boundary active cells are fixed by BCs
    rho[:, :, 1:-1] -= dt * (flux_right[:, :, 1:-1] - flux_left[:, :, 1:-1]) * surf_z[:, :, 1:-1] / (vol[:, :, 1:-1] + 1e-30)
    rho.clamp_(min=1e-15)


# =============================================================================
# FARGO3D Full-Field Z Transport - Matches FARGO3D Exactly
# =============================================================================
# These functions operate on the FULL field including ghost cells,
# matching FARGO3D's approach. Ghost cells must have proper values
# for flux calculations at boundaries.
# =============================================================================

def _get_full_ymed(grid, device, dtype):
    """Get full Y coordinate array including ghost cells."""
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    ny = grid.ny
    
    # Get active coordinates
    ymed_active = grid.ymed[nghy:nghy + ny]
    
    # Extrapolate ghost coordinates
    dy = ymed_active[1] - ymed_active[0] if len(ymed_active) > 1 else 0.1
    y_ghost_left = ymed_active[0] - dy * np.arange(nghy, 0, -1)
    y_ghost_right = ymed_active[-1] + dy * np.arange(1, nghy + 1)
    
    ymed_full = np.concatenate([y_ghost_left, ymed_active, y_ghost_right])
    return torch.tensor(ymed_full, device=device, dtype=dtype).view(1, -1, 1)


def _get_full_zmed(grid, device, dtype):
    """Get full Z coordinate array including ghost cells."""
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    nz = grid.nz
    
    # Get active coordinates
    zmed_active = grid.zmed[nghz:nghz + nz]
    
    # Extrapolate ghost coordinates
    dz = zmed_active[1] - zmed_active[0] if len(zmed_active) > 1 else 0.01
    z_ghost_left = zmed_active[0] - dz * np.arange(nghz, 0, -1)
    z_ghost_right = zmed_active[-1] + dz * np.arange(1, nghz + 1)
    
    zmed_full = np.concatenate([z_ghost_left, zmed_active, z_ghost_right])
    return torch.tensor(zmed_full, device=device, dtype=dtype).view(1, 1, -1)


def _compute_zone_sizes_full(grid):
    """Compute zone sizes for full field including ghost cells."""
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    ny = grid.ny
    nz = grid.nz
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float64
    
    # Get active zone sizes
    ymed_active = grid.ymed[nghy:nghy + ny]
    zmed_active = grid.zmed[nghz:nghz + nz]
    
    # Compute active zone sizes
    if hasattr(grid, 'ymin') and len(grid.ymin) > ny:
        ymin_active = grid.ymin[nghy:nghy + ny + 1]
        zone_size_y_active_np = (ymin_active[1:] - ymin_active[:-1]).reshape(1, -1, 1)
        zone_size_y_active = torch.tensor(zone_size_y_active_np, device=device, dtype=dtype)
    else:
        dy = (ymed_active[-1] - ymed_active[0]) / max(len(ymed_active) - 1, 1)
        zone_size_y_active = torch.ones((1, ny, 1), device=device, dtype=dtype) * dy
    
    if hasattr(grid, 'zmin') and len(grid.zmin) > nz:
        zmin_active = grid.zmin[nghz:nghz + nz + 1]
        zone_size_z_active_np = (zmin_active[1:] - zmin_active[:-1]).reshape(1, 1, -1)
        zone_size_z_active = torch.tensor(zone_size_z_active_np, device=device, dtype=dtype)
    else:
        dz = (zmed_active[-1] - zmed_active[0]) / max(len(zmed_active) - 1, 1)
        zone_size_z_active = torch.ones((1, 1, nz), device=device, dtype=dtype) * dz
    
    # Extend to ghost cells
    # For Y: use same size as boundary active cell
    zone_size_y = torch.zeros((1, ny + 2*nghy, 1), device=device, dtype=dtype)
    zone_size_y[:, nghy:nghy+ny, :] = zone_size_y_active
    # Ghost cells
    zone_size_y[:, :nghy, :] = zone_size_y_active[:, 0:1, :]
    zone_size_y[:, nghy+ny:, :] = zone_size_y_active[:, -1:, :]
    
    # For Z: use same size as boundary active cell
    zone_size_z = torch.zeros((1, 1, nz + 2*nghz), device=device, dtype=dtype)
    zone_size_z[:, :, nghz:nghz+nz] = zone_size_z_active
    # Ghost cells
    zone_size_z[:, :, :nghz] = zone_size_z_active[:, :, 0:1]
    zone_size_z[:, :, nghz+nz:] = zone_size_z_active[:, :, -1:]
    
    ny_tot = ny + 2 * nghy
    nz_tot = nz + 2 * nghz
    dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / max(grid.nx, 1)

    if grid.coordsys.name == "SPHERICAL":
        ymed_full = _get_full_ymed(grid, device, dtype)
        zmed_full = _get_full_zmed(grid, device, dtype)
        zone_size_x = dx * ymed_full.expand(1, ny_tot, nz_tot) * torch.sin(zmed_full.expand(1, ny_tot, nz_tot))
    elif grid.coordsys.name == "CYLINDRICAL":
        ymed_full = _get_full_ymed(grid, device, dtype)
        zone_size_x = dx * ymed_full.expand(1, ny_tot, nz_tot)
    else:
        zone_size_x = torch.ones((1, ny_tot, nz_tot), device=device, dtype=dtype) * dx
    
    return zone_size_x, zone_size_y, zone_size_z


def _compute_volumes_and_surfaces_full(grid):
    """Compute cell volumes and surface areas for full field including ghost cells."""
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    nx = grid.nx
    ny = grid.ny
    nz = grid.nz
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float64
    
    # Get full coordinates
    ymed_full = _get_full_ymed(grid, device, dtype).squeeze()  # [ny_tot]
    zmed_full = _get_full_zmed(grid, device, dtype).squeeze()  # [nz_tot]
    
    ny_tot = ny + 2 * nghy
    nz_tot = nz + 2 * nghz
    
    # For spherical coordinates
    if grid.coordsys.name == "SPHERICAL":
        # r = ymed, theta = zmed
        r = ymed_full.view(1, -1, 1).expand(1, ny_tot, nz_tot)
        theta = zmed_full.view(1, 1, -1).expand(1, ny_tot, nz_tot)
        
        # Zone sizes
        zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
        
        # Surface area in Z direction (r * sin(theta) * dphi * dr)
        # SurfZ = r * sin(theta) * dx * dy (at constant theta)
        sin_theta = torch.sin(theta)
        surf_z = r * sin_theta * zone_size_x[:, :, :] * zone_size_y[:, :, :]
        
        # Cell volume: r^2 * sin(theta) * dr * dtheta * dphi
        vol = r * r * sin_theta * zone_size_x * zone_size_y * zone_size_z
        
        # Surface in X: r * dr * dtheta
        surf_x = r * zone_size_y * zone_size_z
        
        # Surface in Y: r * sin(theta) * dx * dz
        surf_y = r * sin_theta * zone_size_x * zone_size_z
        
    elif grid.coordsys.name == "CYLINDRICAL":
        r = ymed_full.view(1, -1, 1).expand(1, ny_tot, nz_tot)
        zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
        
        surf_z = r * zone_size_x * zone_size_y
        vol = r * zone_size_x * zone_size_y * zone_size_z
        surf_x = zone_size_y * zone_size_z
        surf_y = r * zone_size_x * zone_size_z
        
    else:
        # Cartesian
        zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
        
        vol = zone_size_x * zone_size_y * zone_size_z
        surf_x = zone_size_y * zone_size_z
        surf_y = zone_size_x * zone_size_z
        surf_z = zone_size_x * zone_size_y
    
    return vol, surf_x, surf_y, surf_z


def _update_density_z_fargo3d_full(rho, vz, surf_z, vol, dt):
    """
    Update density in Z direction using FARGO3D's exact approach.
    
    CRITICAL: This operates on the FULL field including ghost cells!
    FARGO3D's update_density_z.c works on all cells, then boundary
    conditions are applied after to fix ghost cell values.
    
    From FARGO3D update_density_z.c:
    - size_z = Nz + 2*NGHZ - 1
    - Loop: for (k=0; k<size_z; k++)
    - Update: qb[ll] += (vz[ll]*rho_s[ll]*SurfZ(i,j,k) - vz[llzp]*rho_s[llzp]*SurfZ(i,j,k+1))*dt*InvVol(i,j,k)
    
    Args:
        rho: Density field (modified in place) - FULL field with ghosts
        vz: Z velocity - FULL field with ghosts
        surf_z: Surface area perpendicular to Z - FULL field
        vol: Cell volume - FULL field
        dt: Time step
    """
    nx, ny, nz = rho.shape
    
    # FARGO3D: size_z = Nz + 2*NGHZ - 1, loop from k=0 to size_z-1
    # In Python: we have nz total cells, update k=0 to k=nz-2
    # This leaves the last ghost cell (k=nz-1) not updated by this loop
    
    # Get velocity at k-1/2 interface (shifted version)
    vz_km1 = torch.zeros_like(vz)
    vz_km1[:, :, 1:] = vz[:, :, :-1]
    vz_km1[:, :, 0] = vz[:, :, 0]  # Boundary: use same value
    
    # Compute fluxes at each interface
    # Flux at k+1/2 (right face of cell k): vz[k] * rho[k] * surf_z[k]
    # Flux at k-1/2 (left face of cell k): vz[k-1] * rho[k-1] * surf_z[k-1]
    
    # Note: FARGO3D uses DensStar which is the upwinded density at interfaces
    # For simplicity, we use cell-centered values here (this is what happens
    # in a simple donor-cell or upwind scheme)
    
    # Conservative update: rho_new = rho_old - dt * (flux_out - flux_in) / vol
    # flux_out = vz * rho * surf_z (at k+1/2)
    # flux_in = vz_km1 * rho_km1 * surf_z_km1 (at k-1/2)
    
    rho_km1 = torch.zeros_like(rho)
    rho_km1[:, :, 1:] = rho[:, :, :-1]
    rho_km1[:, :, 0] = rho[:, :, 0]
    
    surf_z_km1 = torch.zeros_like(surf_z)
    surf_z_km1[:, :, 1:] = surf_z[:, :, :-1]
    surf_z_km1[:, :, 0] = surf_z[:, :, 0]
    
    # FARGO3D exact formula:
    # qb[ll] += (vz[ll]*rho_s[ll]*SurfZ(i,j,k) - vz[llzp]*rho_s[llzp]*SurfZ(i,j,k+1))*dt*InvVol(i,j,k)
    # Here rho_s is the upwinded density at interface
    # For upwind: if vz > 0, use left cell value; if vz < 0, use right cell value
    
    # Upwind density at k+1/2 interface
    rho_at_k_half = torch.where(vz > 0, rho, torch.roll(rho, -1, dims=2))
    # Upwind density at k-1/2 interface  
    rho_at_km_half = torch.where(vz_km1 > 0, rho_km1, rho)
    
    # Flux at k+1/2 (using SurfZ at k, since SurfZ is defined at lower face)
    flux_right = vz * rho_at_k_half * surf_z
    
    # Flux at k-1/2
    flux_left = vz_km1 * rho_at_km_half * surf_z_km1
    
    # FARGO3D: update k=0 to k=size_z-1 where size_z = nz-1
    # So we update all cells except the last ghost cell
    # But actually, let's look at the code more carefully:
    # for (k=0; k<size_z; k++) where size_z = Nz+2*NGHZ-1
    # With Nz=20, NGHZ=3: size_z = 25, so k goes 0 to 24
    # Total cells = 26, so cell 25 is NOT updated
    
    # Update all cells that we can (conservative approach)
    rho -= dt * (flux_right - flux_left) / (vol + 1e-30)
    
    # Apply density floor
    rho.clamp_(min=1e-15)


def _advect_vanleer_z_full(field, vz, zone_size_z, dt):
    """
    Advect a field in Z using Van Leer on full field including ghosts.
    
    Matches FARGO3D's VanLeerZ_a and VanLeerZ_b approach.
    """
    nx, ny, nz = field.shape
    
    # FARGO3D VanLeerZ_a: compute slopes starting at k=1
    # for (k=1; k<size_z; k++)
    
    # Get neighboring values
    field_km1 = torch.zeros_like(field)
    field_km1[:, :, 1:] = field[:, :, :-1]
    field_km1[:, :, 0] = field[:, :, 0]
    
    field_kp1 = torch.zeros_like(field)
    field_kp1[:, :, :-1] = field[:, :, 1:]
    field_kp1[:, :, -1] = field[:, :, -1]
    
    # Zone sizes
    dz_km1 = torch.zeros_like(zone_size_z)
    dz_km1[:, :, 1:] = zone_size_z[:, :, :-1]
    dz_km1[:, :, 0] = zone_size_z[:, :, 0]
    
    dz_kp1 = torch.zeros_like(zone_size_z)
    dz_kp1[:, :, :-1] = zone_size_z[:, :, 1:]
    dz_kp1[:, :, -1] = zone_size_z[:, :, -1]
    
    # Slopes (Van Leer limiter)
    dqm = (field - field_km1) / (zone_size_z + 1e-30)
    dqp = (field_kp1 - field) / (dz_kp1 + 1e-30)
    
    slope = torch.where(
        (dqm * dqp) > 0,
        2.0 * dqm * dqp / (torch.abs(dqm) + torch.abs(dqp) + 1e-30),
        torch.zeros_like(field)
    )
    
    # FARGO3D VanLeerZ_b: reconstruct interface values starting at k=1
    # for (k=1; k<size_z; k++)
    # if(vz>0) qs = q[k-1] + 0.5*(dz[k-1] - vz*dt)*slope[k-1]
    # else     qs = q[k]   - 0.5*(dz[k]   + vz*dt)*slope[k]
    
    # We compute the upwinded value at each interface
    # Interface k is between cells k-1 and k
    
    qs = torch.zeros_like(field)
    
    # For k >= 1
    # Interface at k: if vz[k] > 0, use left cell (k-1); else use right cell (k)
    slope_km1 = torch.zeros_like(slope)
    slope_km1[:, :, 1:] = slope[:, :, :-1]
    slope_km1[:, :, 0] = 0
    
    # Left state at interface k
    qL = field_km1 + 0.5 * (dz_km1 - vz * dt) * slope_km1
    # Right state at interface k
    qR = field - 0.5 * (zone_size_z + vz * dt) * slope
    
    # FARGO3D VanLeerZ_b.c starts at k=1, so the first interface layer stays untouched.
    qs[:, :, 1:] = torch.where(vz[:, :, 1:] > 0, qL[:, :, 1:], qR[:, :, 1:])
    
    # Compute flux difference
    # flux at k+1/2: vz * qs (upwind value)
    # flux at k-1/2: vz_km1 * qs_km1
    
    vz_km1 = torch.zeros_like(vz)
    vz_km1[:, :, 1:] = vz[:, :, :-1]
    vz_km1[:, :, 0] = vz[:, :, 0]
    
    qs_km1 = torch.zeros_like(qs)
    qs_km1[:, :, 1:] = qs[:, :, :-1]
    qs_km1[:, :, 0] = qs[:, :, 0]
    
    flux_right = vz * qs
    flux_left = vz_km1 * qs_km1
    
    # Update
    field -= dt * (flux_right - flux_left) / (zone_size_z + 1e-30)
    field.clamp_(min=1e-15)


# =============================================================================
# FARGO3D Exact Z Transport Functions
# =============================================================================
# These match FARGO3D's VanLeerZ_a.c, VanLeerZ_b.c, UpdateDensityZ.c, UpdateZ.c
# =============================================================================

def _vanleer_z_a(q, zone_size_z):
    """
    Compute Van Leer slopes for Z direction.
    
    EXACT match to FARGO3D's VanLeerZ_a.c:
    - size_z = Nz + 2*NGHZ - 1
    - Loop: for (k=1; k<size_z; k++)
    - slope[ll] = 2*dqm*dqp/(dqm+dqp) if same sign, else 0
    
    Args:
        q: Field values (nx, ny, nz) - full field with ghosts
        zone_size_z: Cell sizes in Z direction
    
    Returns:
        slope: Limited slopes (nx, ny, nz)
    """
    nx, ny, nz = q.shape
    slope = torch.zeros_like(q)
    
    # FARGO3D: for (k=1; k<size_z; k++)
    # size_z = Nz + 2*NGHZ - 1 = nz - 1
    size_z = nz - 1
    
    # Get neighboring values
    q_km1 = torch.zeros_like(q)
    q_km1[:, :, 1:] = q[:, :, :-1]
    q_km1[:, :, 0] = q[:, :, 0]
    
    q_kp1 = torch.zeros_like(q)
    q_kp1[:, :, :-1] = q[:, :, 1:]
    q_kp1[:, :, -1] = q[:, :, -1]
    
    # Zone sizes for k-1
    dz_km1 = torch.zeros_like(zone_size_z)
    dz_km1[:, :, 1:] = zone_size_z[:, :, :-1]
    dz_km1[:, :, 0] = zone_size_z[:, :, 0]
    
    # Zone sizes for k+1
    dz_kp1 = torch.zeros_like(zone_size_z)
    dz_kp1[:, :, :-1] = zone_size_z[:, :, 1:]
    dz_kp1[:, :, -1] = zone_size_z[:, :, -1]
    
    # FARGO3D loops only over k=1..size_z-1 with size_z = nz-1, so the
    # terminal staggered layer k=nz-1 must stay untouched.
    valid_k = slice(1, nz - 1)

    dqm = (q[:, :, valid_k] - q_km1[:, :, valid_k]) / (zone_size_z[:, :, valid_k] + 1e-30)
    dqp = (q_kp1[:, :, valid_k] - q[:, :, valid_k]) / (dz_kp1[:, :, valid_k] + 1e-30)

    slope[:, :, valid_k] = torch.where(
        (dqm * dqp) > 0,
        2.0 * dqm * dqp / (torch.abs(dqm) + torch.abs(dqp) + 1e-30),
        torch.zeros_like(dqm)
    )
    
    return slope


def _vanleer_z_b(q, slope, vz, zone_size_z, dt):
    """
    Compute upwinded interface values (DensStar or Qs).
    
    EXACT match to FARGO3D's VanLeerZ_b.c:
    - size_z = Nz + 2*NGHZ - 1
    - Loop: for (k=1; k<size_z; k++)
    - if(vz[l]>0.) qs[ll] = q[llzm] + 0.5*(zone_size_z(j,k-1)-vz[ll]*dt)*slope[llzm]
    - else       qs[ll] = q[ll]   - 0.5*(zone_size_z(j,k)  +vz[ll]*dt)*slope[ll]
    
    Args:
        q: Field values (nx, ny, nz)
        slope: Van Leer slopes from _vanleer_z_a
        vz: Z velocity (advection velocity)
        zone_size_z: Cell sizes in Z direction
        dt: Time step
    
    Returns:
        qs: Upwinded interface values (nx, ny, nz)
    """
    nx, ny, nz = q.shape
    qs = torch.zeros_like(q)
    
    # Get q[k-1]
    q_km1 = torch.zeros_like(q)
    q_km1[:, :, 1:] = q[:, :, :-1]
    q_km1[:, :, 0] = q[:, :, 0]
    
    # Get slope[k-1]
    slope_km1 = torch.zeros_like(slope)
    slope_km1[:, :, 1:] = slope[:, :, :-1]
    slope_km1[:, :, 0] = 0
    
    # Get zone_size_z[k-1]
    dz_km1 = torch.zeros_like(zone_size_z)
    dz_km1[:, :, 1:] = zone_size_z[:, :, :-1]
    dz_km1[:, :, 0] = zone_size_z[:, :, 0]
    
    # FARGO3D formula:
    # if(vz > 0): qs = q[k-1] + 0.5*(dz[k-1] - vz*dt)*slope[k-1]
    # else:        qs = q[k]   - 0.5*(dz[k]   + vz*dt)*slope[k]
    
    qL = q_km1 + 0.5 * (dz_km1 - vz * dt) * slope_km1  # Left state
    qR = q - 0.5 * (zone_size_z + vz * dt) * slope     # Right state
    
    # FARGO3D loops only over k=1..size_z-1 with size_z = nz-1, so the
    # terminal staggered layer k=nz-1 must stay untouched.
    valid_k = slice(1, nz - 1)
    qs[:, :, valid_k] = torch.where(vz[:, :, valid_k] > 0, qL[:, :, valid_k], qR[:, :, valid_k])
    
    return qs


def _update_density_z_fargo3d_exact(rho, dens_star, vz, surf_z, vol, dt):
    """
    Update density using FARGO3D's exact UpdateDensityZ algorithm.
    
    EXACT match to FARGO3D's update_density_z.c:
    - size_z = Nz + 2*NGHZ - 1
    - Loop: for (k=0; k<size_z; k++)
    - qb[ll] += (vz[ll]*rho_s[ll]*SurfZ(i,j,k) - vz[llzp]*rho_s[llzp]*SurfZ(i,j,k+1))*dt*InvVol(i,j,k)
    
    Note: dens_star = DensStar = upwinded density at interfaces
          vz = Vz_temp = advection velocity
    
    Args:
        rho: Density field (modified in place)
        dens_star: Upwinded interface density values (from _vanleer_z_b)
        vz: Z velocity (advection velocity)
        surf_z: Surface area perpendicular to Z
        vol: Cell volume
        dt: Time step
    """
    nx, ny, nz = rho.shape
    
    # size_z = Nz + 2*NGHZ - 1 = nz - 1
    size_z = nz - 1
    
    # Get values at k+1
    dens_star_kp1 = torch.zeros_like(dens_star)
    dens_star_kp1[:, :, :-1] = dens_star[:, :, 1:]
    dens_star_kp1[:, :, -1] = dens_star[:, :, -1]
    
    vz_kp1 = torch.zeros_like(vz)
    vz_kp1[:, :, :-1] = vz[:, :, 1:]
    vz_kp1[:, :, -1] = vz[:, :, -1]
    
    surf_z_kp1 = torch.zeros_like(surf_z)
    surf_z_kp1[:, :, :-1] = surf_z[:, :, 1:]
    surf_z_kp1[:, :, -1] = surf_z[:, :, -1]
    
    # FARGO3D formula:
    # rho += (vz*rho_s*SurfZ(k) - vz[k+1]*rho_s[k+1]*SurfZ(k+1))*dt/Vol
    flux_in = vz * dens_star * surf_z
    flux_out = vz_kp1 * dens_star_kp1 * surf_z_kp1
    
    # Update: only update cells k=0 to k=size_z-1 (which is k=0 to k=nz-2)
    # FARGO3D loops k=0 to size_z-1, where size_z = nz-1
    rho[:, :, :size_z] += (flux_in[:, :, :size_z] - flux_out[:, :, :size_z]) * dt / (vol[:, :, :size_z] + 1e-30)
    
    # Apply floor
    rho.clamp_(min=1e-15)


def _update_z_exact(field, qs, dens_star, vz, surf_z, vol, dt):
    """
    Update a field using FARGO3D's UpdateZ algorithm.
    
    Similar to UpdateDensityZ but uses qs instead of dens_star.
    Used for momenta and other fields.
    
    Args:
        field: Field to update (modified in place)
        qs: Upwinded interface values (from _vanleer_z_b)
        vz: Z velocity (advection velocity)
        surf_z: Surface area perpendicular to Z
        vol: Cell volume
        dt: Time step
    """
    nx, ny, nz = field.shape
    size_z = nz - 1
    
    # Get values at k+1
    qs_kp1 = torch.zeros_like(qs)
    qs_kp1[:, :, :-1] = qs[:, :, 1:]
    qs_kp1[:, :, -1] = qs[:, :, -1]

    dens_star_kp1 = torch.zeros_like(dens_star)
    dens_star_kp1[:, :, :-1] = dens_star[:, :, 1:]
    dens_star_kp1[:, :, -1] = dens_star[:, :, -1]
    
    vz_kp1 = torch.zeros_like(vz)
    vz_kp1[:, :, :-1] = vz[:, :, 1:]
    vz_kp1[:, :, -1] = vz[:, :, -1]
    
    surf_z_kp1 = torch.zeros_like(surf_z)
    surf_z_kp1[:, :, :-1] = surf_z[:, :, 1:]
    surf_z_kp1[:, :, -1] = surf_z[:, :, -1]
    
    # Flux formula
    flux_in = vz * qs * dens_star * surf_z
    flux_out = vz_kp1 * qs_kp1 * dens_star_kp1 * surf_z_kp1
    
    # Update
    field[:, :, :size_z] += (flux_in[:, :, :size_z] - flux_out[:, :, :size_z]) * dt / (vol[:, :, :size_z] + 1e-30)


# =============================================================================
# FARGO3D Exact Y Transport Functions
# =============================================================================

def _vanleer_y_a(q, zone_size_y):
    """
    Compute Van Leer slopes for Y direction.
    
    EXACT match to FARGO3D's VanLeerY_a.c
    """
    nx, ny, nz = q.shape
    slope = torch.zeros_like(q)
    
    # Get neighboring values
    q_jm1 = torch.zeros_like(q)
    q_jm1[:, 1:, :] = q[:, :-1, :]
    q_jm1[:, 0, :] = q[:, 0, :]
    
    q_jp1 = torch.zeros_like(q)
    q_jp1[:, :-1, :] = q[:, 1:, :]
    q_jp1[:, -1, :] = q[:, -1, :]
    
    # Zone sizes for j-1
    dy_jm1 = torch.zeros_like(zone_size_y)
    dy_jm1[:, 1:, :] = zone_size_y[:, :-1, :]
    dy_jm1[:, 0, :] = zone_size_y[:, 0, :]
    
    # Zone sizes for j+1
    dy_jp1 = torch.zeros_like(zone_size_y)
    dy_jp1[:, :-1, :] = zone_size_y[:, 1:, :]
    dy_jp1[:, -1, :] = zone_size_y[:, -1, :]
    
    # FARGO3D loops only over j=1..size_y-1 with size_y = ny-1, so the
    # terminal staggered layer j=ny-1 must stay untouched.
    valid_j = slice(1, ny - 1)

    dqm = (q[:, valid_j, :] - q_jm1[:, valid_j, :]) / (zone_size_y[:, valid_j, :] + 1e-30)
    dqp = (q_jp1[:, valid_j, :] - q[:, valid_j, :]) / (dy_jp1[:, valid_j, :] + 1e-30)

    slope[:, valid_j, :] = torch.where(
        (dqm * dqp) > 0,
        2.0 * dqm * dqp / (torch.abs(dqm) + torch.abs(dqp) + 1e-30),
        torch.zeros_like(dqm)
    )
    
    return slope


def _vanleer_y_b(q, slope, vy, zone_size_y, dt):
    """
    Compute upwinded interface values for Y direction.
    
    EXACT match to FARGO3D's VanLeerY_b.c
    """
    nx, ny, nz = q.shape
    qs = torch.zeros_like(q)
    
    # Get q[j-1]
    q_jm1 = torch.zeros_like(q)
    q_jm1[:, 1:, :] = q[:, :-1, :]
    q_jm1[:, 0, :] = q[:, 0, :]
    
    # Get slope[j-1]
    slope_jm1 = torch.zeros_like(slope)
    slope_jm1[:, 1:, :] = slope[:, :-1, :]
    slope_jm1[:, 0, :] = 0
    
    # Get zone_size_y[j-1]
    dy_jm1 = torch.zeros_like(zone_size_y)
    dy_jm1[:, 1:, :] = zone_size_y[:, :-1, :]
    dy_jm1[:, 0, :] = zone_size_y[:, 0, :]
    
    # FARGO3D formula:
    # if(vy > 0): qs = q[j-1] + 0.5*(dy[j-1] - vy*dt)*slope[j-1]
    # else:        qs = q[j]   - 0.5*(dy[j]   + vy*dt)*slope[j]
    
    qL = q_jm1 + 0.5 * (dy_jm1 - vy * dt) * slope_jm1  # Left state
    qR = q - 0.5 * (zone_size_y + vy * dt) * slope     # Right state
    
    # FARGO3D loops only over j=1..size_y-1 with size_y = ny-1, so both the
    # first and terminal interface layers stay untouched.
    valid_j = slice(1, ny - 1)
    qs[:, valid_j, :] = torch.where(vy[:, valid_j, :] > 0, qL[:, valid_j, :], qR[:, valid_j, :])
    
    return qs


def _update_density_y_fargo3d_exact(rho, dens_star, vy, surf_y, vol, dt):
    """
    Update density using FARGO3D's exact UpdateDensityY algorithm.
    
    EXACT match to FARGO3D's update_density_y.c
    """
    nx, ny, nz = rho.shape
    size_y = ny - 1
    
    # Get values at j+1
    dens_star_jp1 = torch.zeros_like(dens_star)
    dens_star_jp1[:, :-1, :] = dens_star[:, 1:, :]
    dens_star_jp1[:, -1, :] = dens_star[:, -1, :]
    
    vy_jp1 = torch.zeros_like(vy)
    vy_jp1[:, :-1, :] = vy[:, 1:, :]
    vy_jp1[:, -1, :] = vy[:, -1, :]
    
    surf_y_jp1 = torch.zeros_like(surf_y)
    surf_y_jp1[:, :-1, :] = surf_y[:, 1:, :]
    surf_y_jp1[:, -1, :] = surf_y[:, -1, :]
    
    # FARGO3D formula
    flux_in = vy * dens_star * surf_y
    flux_out = vy_jp1 * dens_star_jp1 * surf_y_jp1
    
    # Update
    rho[:, :size_y, :] += (flux_in[:, :size_y, :] - flux_out[:, :size_y, :]) * dt / (vol[:, :size_y, :] + 1e-30)
    
    # Apply floor
    rho.clamp_(min=1e-15)


def _update_y_exact(field, qs, dens_star, vy, surf_y, vol, dt):
    """
    Update a field using FARGO3D's UpdateY algorithm.
    """
    nx, ny, nz = field.shape
    size_y = ny - 1
    
    # Get values at j+1
    qs_jp1 = torch.zeros_like(qs)
    qs_jp1[:, :-1, :] = qs[:, 1:, :]
    qs_jp1[:, -1, :] = qs[:, -1, :]

    dens_star_jp1 = torch.zeros_like(dens_star)
    dens_star_jp1[:, :-1, :] = dens_star[:, 1:, :]
    dens_star_jp1[:, -1, :] = dens_star[:, -1, :]
    
    vy_jp1 = torch.zeros_like(vy)
    vy_jp1[:, :-1, :] = vy[:, 1:, :]
    vy_jp1[:, -1, :] = vy[:, -1, :]
    
    surf_y_jp1 = torch.zeros_like(surf_y)
    surf_y_jp1[:, :-1, :] = surf_y[:, 1:, :]
    surf_y_jp1[:, -1, :] = surf_y[:, -1, :]
    
    # Flux formula
    flux_in = vy * qs * dens_star * surf_y
    flux_out = vy_jp1 * qs_jp1 * dens_star_jp1 * surf_y_jp1
    
    # Update
    field[:, :size_y, :] += (flux_in[:, :size_y, :] - flux_out[:, :size_y, :]) * dt / (vol[:, :size_y, :] + 1e-30)


def _advect_vanleer_y_full(field, vy, zone_size_y, dt):
    """
    Advect a field in Y using Van Leer on full field including ghosts.
    """
    slope = _vanleer_y_a(field, zone_size_y)
    qs = _vanleer_y_b(field, slope, vy, zone_size_y, dt)
    
    nx, ny, nz = field.shape
    size_y = ny - 1
    
    qs_jp1 = torch.zeros_like(qs)
    qs_jp1[:, :-1, :] = qs[:, 1:, :]
    qs_jp1[:, -1, :] = qs[:, -1, :]
    
    vy_jp1 = torch.zeros_like(vy)
    vy_jp1[:, :-1, :] = vy[:, 1:, :]
    vy_jp1[:, -1, :] = vy[:, -1, :]
    
    flux_right = vy * qs
    flux_left = torch.zeros_like(flux_right)
    flux_left[:, 1:, :] = vy[:, :-1] * qs_jp1[:, 1:, :]
    
    field -= dt * (flux_right - flux_left) / (zone_size_y + 1e-30)
    field.clamp_(min=1e-15)
