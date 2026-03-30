"""
FARGO algorithm implementation for FARGO3D Python.

Translated from: advect_shift.c, compute_vmed.c, change_frame.c,
                 compute_residual.c

The FARGO algorithm (Fast Advection in Rotating Gaseous Objects) is the
key innovation that makes FARGO3D efficient for simulating rotating disks.

Key idea:
- In a rotating disk, the azimuthal velocity is dominated by the Keplerian
  rotation, which is nearly uniform at each radius.
- Standard advection schemes require very small time steps due to the
  Courant condition in the azimuthal direction.
- FARGO splits the velocity into a mean (azimuthally averaged) component
  and a residual component.
- The mean component is handled by a simple shift operation.
- The residual component is advected with a standard scheme.
- This allows much larger time steps while maintaining accuracy.
"""

import numpy as np
from typing import Optional, Tuple, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field, Field2D

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def fargo_step(
    fluid: 'Fluid',
    grid: 'Grid',
    dt: float,
    omega_frame: float = 0.0,
    isothermal: bool = True,
):
    """
    Perform FARGO residual computation (NO shift yet).

    This is the first part of the FARGO algorithm.
    The shift happens AFTER transport in FARGO3D.

    Translated from algogas.c Transport() and compute_residual.c.

    FARGO3D FARGO algorithm (from compute_residual.c and transport.c):
    1. Compute azimuthal average of velocity (vx_med) from vx (post-transport velocity)
    2. Compute residual velocity: vx_residual = vx - vx_med
       (FARGO3D: vxr[ll] = vx[ll] - vxmed[ll2D])
    3. Compute nshift and fractional residual velocity
    4. Set vx = vx_residual (variable residual for advection)
       Set vx_temp = fractional residual (fixed residual for second advection)
    5. Store nshift for later shift (after advection)

    NOTE: The shift (AdvectSHIFT) happens AFTER advection in transport.c.
    This function only computes the residual velocities and nshift.

    CRITICAL: This function uses vx (post-transport velocity) for computing the FARGO
    residual. This aligns with FARGO3D's sequence where:
    1. Z and Y transport happen FIRST (updating vx)
    2. ComputeVmed is called on the UPDATED vx
    3. X transport uses residual velocity
    4. Shift happens after X transport

    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate (unused in residual computation)
        isothermal: Whether simulation is isothermal (unused here, used in shift)
    """
    # Step 1: Compute azimuthal average of post-transport velocity (vx)
    # FARGO3D calls ComputeVmed AFTER Z and Y transport
    # vx contains the total velocity after Z and Y transport effects
    vx_med = compute_vmed(fluid.vx.data, grid)

    # Store in fluid's 2D field
    if HAS_TORCH and isinstance(vx_med, torch.Tensor):
        fluid.vx_med.data = vx_med
    else:
        np.copyto(fluid.vx_med.data, vx_med)

    # Step 2: Compute nshift and fractional residual velocity
    # FARGO3D compute_residual.c does both in one pass
    nshift, vx_frac = compute_nshift_and_residual(vx_med, dt, grid)

    # Store nshift for later shift (after advection)
    if HAS_TORCH and isinstance(nshift, torch.Tensor):
        fluid.nshift = nshift
    else:
        fluid.nshift = nshift

    # Step 3: Compute residual velocity and store in vx
    # FARGO3D compute_residual.c line 72: vxr[ll] = vx[ll] - vxmed[ll2D]
    # vx becomes the variable residual velocity (will be advected)
    if HAS_TORCH and isinstance(fluid.vx.data, torch.Tensor):
        # Get ghost cell counts
        nghy = getattr(grid, 'nghy', 0)
        nghz = getattr(grid, 'nghz', 0)
        
        # Check if fields have ghost cells
        vx_has_ghost = (fluid.vx.data.shape[1] > grid.ny) or (fluid.vx.data.shape[2] > grid.nz)
        vx_med_has_ghost = (vx_med.shape[0] > grid.ny) or (vx_med.shape[1] > grid.nz)
        
        # Extract active cells from vx_med if needed
        if vx_med_has_ghost:
            vx_med_active = vx_med[nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        else:
            vx_med_active = vx_med
        
        # Compute residual velocity on active cells
        # vx_residual = vx - vx_med (broadcast vx_med_active to 3D)
        if vx_has_ghost:
            vx_active = fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vx_residual_active = vx_active - vx_med_active.view(1, vx_med_active.shape[0], vx_med_active.shape[1])
            fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_residual_active
        else:
            vx_residual = fluid.vx.data - vx_med_active.view(1, vx_med_active.shape[0], vx_med_active.shape[1])
            fluid.vx.data.copy_(vx_residual)
        
        # vx_temp = fractional residual (for X transport)
        # vx_frac has active cell size [nx, ny, nz], need to copy to full field
        if vx_has_ghost:
            # Copy to active cells only
            fluid.vx_temp.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_frac
        else:
            fluid.vx_temp.data.copy_(vx_frac)
    else:
        vx_residual = fluid.vx.data - vx_med[np.newaxis, :, :]
        np.copyto(fluid.vx.data, vx_residual)
        np.copyto(fluid.vx_temp.data, vx_frac)


def fargo_shift(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 1.0, isothermal: bool = True):
    """
    Perform FARGO shift after advection and reconstruct velocities.

    This is the second part of the FARGO algorithm.
    Called AFTER X advection.

    Translated from transport.c lines 145-158 and newvel_x.c.

    IMPORTANT: FARGO3D shifts MOMENTA, then reconstructs velocities from
    momenta/density. The mathematical difference is:
    - Correct: velocity = shift(momentum) / shift(density)
    - Incorrect: velocity = shift(momentum / density)

    CRITICAL: In spherical coordinates, the momenta have geometric factors:
    - X-momentum (angular momentum): Mx = (vx + rcyl * omega_frame) * rcyl * rho
    - Y-momentum (radial): My = vy * rho
    - Z-momentum (vertical): Mz = vz * r * rho

    Args:
        fluid: Fluid object
        grid: Grid object
        omega_frame: Frame rotation rate (default 1.0)
        isothermal: Whether simulation is isothermal (default True). If True,
                    energy field (sound speed) is NOT shifted.
    """
    if not hasattr(fluid, 'nshift') or fluid.nshift is None:
        return

    nshift = fluid.nshift
    
    # Get ghost cell counts
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nghz', 0)
    nghx = getattr(grid, 'nghx', 0)
    
    # Check if fields have ghost cells
    has_ghost = (fluid.density.data.shape[1] > grid.ny) or (fluid.density.data.shape[2] > grid.nz)
    
    if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
        device = fluid.density.data.device
        dtype = fluid.density.data.dtype
        
        # Get active cell coordinates
        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        
        ymed = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Extract active cells from fields if they have ghost cells
        if has_ghost:
            density_a = fluid.density.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vx_a = fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vy_a = fluid.vy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vz_a = fluid.vz.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            energy_a = fluid.energy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] if fluid.energy is not None else None
        else:
            density_a = fluid.density.data
            vx_a = fluid.vx.data
            vy_a = fluid.vy.data
            vz_a = fluid.vz.data
            energy_a = fluid.energy.data if fluid.energy is not None else None
        
        # Compute geometric factors for spherical coordinates
        if grid.coordsys.name == "SPHERICAL":
            sin_theta = torch.sin(zmed)
            rcyl = ymed * sin_theta  # r * sin(theta) = cylindrical radius
            
            # X-momentum (angular momentum): Mx = (vx + rcyl * omega_frame) * rcyl * rho
            # vx here is the RESIDUAL velocity after X transport
            momentum_x = (vx_a + rcyl * omega_frame) * rcyl * density_a
            
            # Y-momentum (radial): My = vy * rho
            momentum_y = density_a * vy_a
            
            # Z-momentum (vertical): Mz = vz * r * rho
            momentum_z = vz_a * ymed * density_a
            
        elif grid.coordsys.name == "CYLINDRICAL":
            # X-momentum: Mx = (vx + r * omega_frame) * r * rho
            momentum_x = (vx_a + ymed * omega_frame) * ymed * density_a
            
            # Y-momentum: My = vy * rho
            momentum_y = density_a * vy_a
            
            # Z-momentum: Mz = vz * rho
            momentum_z = density_a * vz_a
            
        else:
            # CARTESIAN: simple linear momenta
            momentum_x = density_a * vx_a
            momentum_y = density_a * vy_a
            momentum_z = density_a * vz_a
    else:
        # CPU NumPy path
        # Get active cell coordinates
        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        
        ymed = ymed_active.reshape(1, -1, 1)
        zmed = zmed_active.reshape(1, 1, -1)
        
        # Extract active cells from fields if they have ghost cells
        if has_ghost:
            density_a = fluid.density.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vx_a = fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vy_a = fluid.vy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            vz_a = fluid.vz.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            energy_a = fluid.energy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] if fluid.energy is not None else None
        else:
            density_a = fluid.density.data
            vx_a = fluid.vx.data
            vy_a = fluid.vy.data
            vz_a = fluid.vz.data
            energy_a = fluid.energy.data if fluid.energy is not None else None
        
        if grid.coordsys.name == "SPHERICAL":
            sin_theta = np.sin(zmed)
            rcyl = ymed * sin_theta
            
            momentum_x = (vx_a + rcyl * omega_frame) * rcyl * density_a
            momentum_y = density_a * vy_a
            momentum_z = vz_a * ymed * density_a
            
        elif grid.coordsys.name == "CYLINDRICAL":
            momentum_x = (vx_a + ymed * omega_frame) * ymed * density_a
            momentum_y = density_a * vy_a
            momentum_z = density_a * vz_a
            
        else:
            momentum_x = density_a * vx_a
            momentum_y = density_a * vy_a
            momentum_z = density_a * vz_a

    # Shift all fields by nshift (density and momenta)
    # FARGO3D transport.c lines 145-158: shift density, momenta, and energy (adiabatic only)
    advect_shift(density_a, nshift, grid)
    
    # Apply density floor after shift
    if HAS_TORCH and isinstance(density_a, torch.Tensor):
        density_a.clamp_(min=1e-11)
    else:
        np.maximum(density_a, 1e-11, out=density_a)
    
    advect_shift(momentum_x, nshift, grid)
    advect_shift(momentum_y, nshift, grid)
    advect_shift(momentum_z, nshift, grid)

    # CRITICAL: Only shift energy for ADIABATIC simulations!
    # For isothermal, energy field stores sound speed (cs) which is fixed in space.
    # See FARGO3D transport.c lines 155-158: AdvectSHIFT(Energy, Nshift) is inside #ifdef ADIABATIC
    if energy_a is not None and not isothermal:
        advect_shift(energy_a, nshift, grid)

    # Reconstruct velocities from shifted momenta/density
    # FARGO3D newvel_x.c, newvel_y.c, newvel_z.c use VOLUME-WEIGHTED AVERAGE:
    # vx[ll] = (mmx[ll]*Vol(i,j,k) + mpx[llxm]*Vol(ixm,j,k)) / ((rho[ll]*Vol(i,j,k)+rho[llxm]*Vol(ixm,j,k))*rcyl) - OMEGAFRAME*rcyl
    # For uniform volumes, this simplifies to:
    # vx = (M[i] + M[i-1]) / ((rho[i] + rho[i-1]) * rcyl) - omega_frame * rcyl
    
    if HAS_TORCH and isinstance(density_a, torch.Tensor):
        # Get momenta and density at i-1 (left neighbor in X)
        momentum_x_left = torch.roll(momentum_x, 1, dims=0)
        momentum_y_left = torch.roll(momentum_y, 1, dims=0)
        momentum_z_left = torch.roll(momentum_z, 1, dims=0)
        density_left = torch.roll(density_a, 1, dims=0)
        
        # Volume-weighted reconstruction (assuming uniform volumes)
        rho_avg = density_a + density_left + 1e-30
        
        # Reconstruct velocities using the proper formulas for each coordinate system
        if grid.coordsys.name == "SPHERICAL":
            sin_theta = torch.sin(zmed)
            rcyl = ymed * sin_theta
            
            vx_total = (momentum_x + momentum_x_left) / (rho_avg * rcyl) - omega_frame * rcyl
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / (rho_avg * ymed)
            
        elif grid.coordsys.name == "CYLINDRICAL":
            vx_total = (momentum_x + momentum_x_left) / (rho_avg * ymed) - omega_frame * ymed
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / rho_avg
            
        else:
            vx_total = (momentum_x + momentum_x_left) / rho_avg
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / rho_avg

        # Copy results back to active cells
        if has_ghost:
            fluid.density.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = density_a
            fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_total
            fluid.vy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vy_total
            fluid.vz.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vz_total
            if energy_a is not None:
                fluid.energy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = energy_a
        else:
            fluid.vx.data.copy_(vx_total)
            fluid.vy.data.copy_(vy_total)
            fluid.vz.data.copy_(vz_total)
    else:
        # CPU NumPy path
        # Get momenta and density at i-1
        momentum_x_left = np.roll(momentum_x, 1, axis=0)
        momentum_y_left = np.roll(momentum_y, 1, axis=0)
        momentum_z_left = np.roll(momentum_z, 1, axis=0)
        density_left = np.roll(density_a, 1, axis=0)
        
        rho_avg = density_a + density_left + 1e-30
        
        if grid.coordsys.name == "SPHERICAL":
            sin_theta = np.sin(zmed)
            rcyl = ymed * sin_theta
            
            vx_total = (momentum_x + momentum_x_left) / (rho_avg * rcyl) - omega_frame * rcyl
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / (rho_avg * ymed)
            
        elif grid.coordsys.name == "CYLINDRICAL":
            vx_total = (momentum_x + momentum_x_left) / (rho_avg * ymed) - omega_frame * ymed
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / rho_avg
            
        else:
            vx_total = (momentum_x + momentum_x_left) / rho_avg
            vy_total = (momentum_y + momentum_y_left) / rho_avg
            vz_total = (momentum_z + momentum_z_left) / rho_avg

        if has_ghost:
            np.copyto(fluid.density.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz], density_a)
            np.copyto(fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz], vx_total)
            np.copyto(fluid.vy.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz], vy_total)
            np.copyto(fluid.vz.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz], vz_total)
        else:
            np.copyto(fluid.vx.data, vx_total)
            np.copyto(fluid.vy.data, vy_total)
            np.copyto(fluid.vz.data, vz_total)

    # Clear nshift
    fluid.nshift = None


def compute_vmed(
    vx: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute azimuthal average of X velocity.
    
    Translated from compute_vmed.c.
    
    This computes the mean velocity at each (y, z) location by
    averaging over the X (azimuthal) direction.
    
    Args:
        vx: X velocity field (3D array)
        grid: Grid object
    
    Returns:
        2D array of azimuthally averaged velocity
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        return _compute_vmed_torch(vx, nx, ny, nz)
    else:
        return _compute_vmed_numpy(vx, nx, ny, nz)


def _compute_vmed_numpy(vx: np.ndarray, nx: int, ny: int, nz: int) -> np.ndarray:
    """
    NumPy implementation of azimuthal averaging.
    
    vx_med[j, k] = (1/nx) * sum_i vx[i, j, k]
    """
    # Average over X (axis 0)
    vx_med = np.mean(vx, axis=0)
    return vx_med


def _compute_vmed_torch(vx, nx: int, ny: int, nz: int):
    """
    PyTorch implementation of azimuthal averaging.
    """
    # Average over X (dim 0)
    vx_med = torch.mean(vx, dim=0)
    return vx_med


@jit(nopython=True, parallel=True)
def compute_vmed_kernel(
    vx: np.ndarray,
    vx_med: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for azimuthal averaging.
    """
    for j in prange(ny):
        for k in range(nz):
            total = 0.0
            for i in range(nx):
                total += vx[i, j, k]
            vx_med[j, k] = total / nx


def change_frame(
    vx: np.ndarray,
    vx_med: np.ndarray,
    direction: int,
    grid: 'Grid',
) -> np.ndarray:
    """
    Change between total and residual velocity frames.
    
    Translated from change_frame.c.
    
    direction = +1: residual -> total (add mean)
    direction = -1: total -> residual (subtract mean)
    
    Args:
        vx: X velocity field
        vx_med: Azimuthal average of velocity (2D)
        direction: +1 or -1
        grid: Grid object
    
    Returns:
        Velocity in new frame
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        return _change_frame_torch(vx, vx_med, direction, nx, ny, nz)
    else:
        return _change_frame_numpy(vx, vx_med, direction, nx, ny, nz)


def _change_frame_numpy(
    vx: np.ndarray,
    vx_med: np.ndarray,
    direction: int,
    nx: int,
    ny: int,
    nz: int,
) -> np.ndarray:
    """NumPy implementation of frame change."""
    vx_new = vx.copy()
    
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                vx_new[i, j, k] = vx[i, j, k] + direction * vx_med[j, k]
    
    return vx_new


def _change_frame_torch(
    vx,
    vx_med,
    direction: int,
    nx: int,
    ny: int,
    nz: int,
):
    """PyTorch implementation of frame change."""
    vx_new = vx.clone()
    
    for j in range(ny):
        for k in range(nz):
            vx_new[:, j, k] = vx[:, j, k] + direction * vx_med[j, k]
    
    return vx_new


def compute_residual_velocity(
    vx: np.ndarray,
    vx_med: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute residual velocity (deviation from mean).

    Args:
        vx: Total X velocity
        vx_med: Azimuthal average
        grid: Grid object

    Returns:
        Residual velocity
    """
    return change_frame(vx, vx_med, -1, grid)


def compute_nshift_and_residual(
    vx_med: np.ndarray,
    dt: float,
    grid: 'Grid',
) -> tuple:
    """
    Compute nshift and fractional residual velocity.

    Translated from compute_residual.c lines 67-73.

    FARGO3D computes both the integer shift and the fractional residual:
    - ntilde = vxmed * dt / zone_size_x
    - nround = floor(ntilde + 0.5)  -- rounds to nearest integer
    - nshift = (int)nround
    - vx_frac = (ntilde - nround) * zone_size_x / dt

    The fractional residual is used for the subsequent transport step.

    Args:
        vx_med: Azimuthal average of velocity (2D: ny x nz)
        dt: Time step
        grid: Grid object

    Returns:
        Tuple of (nshift array [ny, nz], vx_frac 3D array [nx, ny, nz])
    """
    # Use grid dimensions for active cell counts
    ny_active = grid.ny
    nz_active = grid.nz
    nx = grid.nx

    if HAS_TORCH and isinstance(vx_med, torch.Tensor):
        return _compute_nshift_and_residual_gpu(vx_med, dt, grid, nx, ny_active, nz_active)
    else:
        return _compute_nshift_and_residual_cpu(vx_med, dt, grid, nx, ny_active, nz_active)


def _compute_nshift_and_residual_gpu(vx_med, dt: float, grid, nx: int, ny_active: int, nz_active: int):
    """
    Fully vectorized GPU implementation using PyTorch.

    Optimizations:
    - Pre-compute zone_size_x as a 2D tensor (broadcast)
    - Use torch operations for rounding
    - Broadcast vx_frac from 2D to 3D in single operation
    - No Python loops over grid dimensions
    """
    device = vx_med.device
    dtype = vx_med.dtype

    # Get base dx (uniform in azimuthal direction)
    dx = grid.dx[0]

    # Get ghost cell counts (default to 0 if not present)
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nzgh', 0) if hasattr(grid, 'nzgh') else getattr(grid, 'nghz', 0)
    
    # Check if vx_med has ghost cells (larger than active grid)
    vx_med_has_ghost = (vx_med.shape[0] > ny_active) or (vx_med.shape[1] > nz_active)
    
    # Extract active cells from vx_med if it has ghost cells
    if vx_med_has_ghost:
        vx_med_active = vx_med[nghy:nghy + ny_active, nghz:nghz + nz_active]
    else:
        vx_med_active = vx_med

    # Extract active cell coordinates (excluding ghost cells)
    # grid.ymed/zmed include ghost cells, so we need to slice
    ymed_active = grid.ymed[nghy:nghy + ny_active] if len(grid.ymed) > ny_active else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + nz_active] if len(grid.zmed) > nz_active else grid.zmed

    # Build zone_size_x as a 2D tensor [ny, nz]
    if grid.coordsys.name == "SPHERICAL":
        # zone_size_x = dx * r * sin(theta)
        r = torch.tensor(ymed_active, device=device, dtype=dtype).view(-1, 1)  # [ny, 1]
        theta = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, -1)  # [1, nz]
        zone_size_x = dx * r * torch.sin(theta)  # [ny, nz] via broadcast
    elif grid.coordsys.name == "CYLINDRICAL":
        # zone_size_x = dx * r
        r = torch.tensor(ymed_active, device=device, dtype=dtype).view(-1, 1)  # [ny, 1]
        zone_size_x = dx * r  # [ny, 1] broadcast to [ny, nz]
    else:
        # Cartesian: zone_size_x = dx (scalar, broadcast everywhere)
        zone_size_x = dx

    # Compute ntilde = vx_med_active * dt / zone_size_x
    # vx_med_active: [ny_active, nz_active], zone_size_x: [ny_active, nz_active] or scalar
    ntilde = vx_med_active * dt / zone_size_x  # [ny_active, nz_active]

    # Compute nround = floor(ntilde + 0.5) -- round to nearest integer
    nround = torch.floor(ntilde + 0.5)  # [ny_active, nz_active]

    # nshift as int32
    nshift = nround.to(torch.int32)  # [ny_active, nz_active]

    # Compute fractional residual velocity
    # vx_frac_val = (ntilde - nround) * zone_size_x / dt  [ny_active, nz_active]
    vx_frac_val = (ntilde - nround) * zone_size_x / dt

    # Broadcast vx_frac from [ny_active, nz_active] to [nx, ny_active, nz_active]
    # Use expand which creates a view (no memory copy)
    vx_frac = vx_frac_val.view(1, ny_active, nz_active).expand(nx, -1, -1).clone()

    return nshift, vx_frac


def _compute_nshift_and_residual_cpu(vx_med, dt: float, grid, nx: int, ny_active: int, nz_active: int):
    """
    NumPy CPU implementation with vectorization where possible.
    """
    dtype = vx_med.dtype

    # Get base dx
    dx = grid.dx[0]

    # Get ghost cell counts (default to 0 if not present)
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nghz', 0)
    
    # Check if vx_med has ghost cells (larger than active grid)
    vx_med_has_ghost = (vx_med.shape[0] > ny_active) or (vx_med.shape[1] > nz_active)
    
    # Extract active cells from vx_med if it has ghost cells
    if vx_med_has_ghost:
        vx_med_active = vx_med[nghy:nghy + ny_active, nghz:nghz + nz_active]
    else:
        vx_med_active = vx_med
    
    # Extract active cell coordinates
    ymed_active = grid.ymed[nghy:nghy + ny_active] if len(grid.ymed) > ny_active else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + nz_active] if len(grid.zmed) > nz_active else grid.zmed
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nzgh', 0) if hasattr(grid, 'nzgh') else getattr(grid, 'nghz', 0)

    # Extract active cell coordinates (excluding ghost cells)
    ymed_active = grid.ymed[nghy:nghy + ny] if len(grid.ymed) > ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + nz] if len(grid.zmed) > nz else grid.zmed

    # Build zone_size_x as a 2D array
    if grid.coordsys.name == "SPHERICAL":
        r = ymed_active.reshape(-1, 1)  # [ny, 1]
        theta = zmed_active.reshape(1, -1)  # [1, nz]
        zone_size_x = dx * r * np.sin(theta)  # [ny, nz]
    elif grid.coordsys.name == "CYLINDRICAL":
        r = ymed_active.reshape(-1, 1)  # [ny, 1]
        zone_size_x = dx * r  # [ny, 1]
    else:
        zone_size_x = dx

    # Compute ntilde = vx_med * dt / zone_size_x
    ntilde = vx_med * dt / zone_size_x

    # Compute nround = floor(ntilde + 0.5)
    nround = np.floor(ntilde + 0.5)

    # nshift as int32
    nshift = nround.astype(np.int32)

    # Compute fractional residual velocity
    vx_frac_val = (ntilde - nround) * zone_size_x / dt

    # Broadcast to 3D: [nx, ny, nz]
    vx_frac = np.broadcast_to(vx_frac_val[np.newaxis, :, :], (nx, ny, nz)).copy()

    return nshift, vx_frac


def compute_nshift(
    vx_med: np.ndarray,
    dt: float,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute number of cells to shift.

    Translated from compute_residual.c lines 67-71.

    FARGO3D uses rounding to nearest integer (not truncation):
    - ntilde = vxmed * dt / zone_size_x
    - nround = floor(ntilde + 0.5)  -- rounds to nearest integer
    - nshift = (int)nround

    zone_size_x depends on coordinate system:
    - Cartesian: dx
    - Cylindrical: dx * r
    - Spherical: dx * r * sin(theta)

    Args:
        vx_med: Azimuthal average of velocity (2D)
        dt: Time step
        grid: Grid object

    Returns:
        Integer array of shift amounts
    """
    ny, nz = vx_med.shape

    if HAS_TORCH and isinstance(vx_med, torch.Tensor):
        nshift = torch.zeros((ny, nz), dtype=torch.int32, device=vx_med.device)
    else:
        nshift = np.zeros((ny, nz), dtype=np.int32)

    # Get base dx (uniform in azimuthal direction)
    dx = grid.dx[0]  # Assuming uniform spacing in X

    for j in range(ny):
        for k in range(nz):
            # Compute zone_size_x based on coordinate system
            if grid.coordsys.name == "SPHERICAL":
                # zone_size_x = dx * r * sin(theta)
                r = grid.ymed[j]
                theta = grid.zmed[k]
                zone_size_x = dx * r * np.sin(theta)
            elif grid.coordsys.name == "CYLINDRICAL":
                # zone_size_x = dx * r
                r = grid.ymed[j]
                zone_size_x = dx * r
            else:
                # Cartesian: zone_size_x = dx
                zone_size_x = dx

            # FARGO3D: ntilde = vxmed * dt / zone_size_x
            ntilde = vx_med[j, k] * dt / zone_size_x
            # FARGO3D: nround = floor(ntilde + 0.5) -- round to nearest integer
            # This is different from int() which truncates towards zero
            nround = np.floor(ntilde + 0.5)
            nshift[j, k] = int(nround)

    return nshift


def advect_shift(
    field: np.ndarray,
    nshift: np.ndarray,
    grid: 'Grid',
):
    """
    Advect field by shifting in X direction.
    
    Translated from advect_shift.c.
    
    This is the key FARGO operation: instead of advecting with the
    mean velocity using a standard scheme, we simply shift the array
    by an integer number of cells.
    
    Args:
        field: 3D field to shift
        nshift: Integer shift amounts (2D array)
        grid: Grid object
    """
    nx, ny, nz = field.shape
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        _advect_shift_torch(field, nshift, nx, ny, nz)
    else:
        _advect_shift_numpy(field, nshift, nx, ny, nz)


def _advect_shift_numpy(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """NumPy implementation of shift advection.

    FARGO3D logic (advect_shift.c line 50-54):
    - itarget = i - nshift
    - aux[ll] = f[ltarget] where ltarget = ll - nshift
    - This means: value at position (i - nshift) goes to position i
    - If nshift > 0: material moves in +X direction (from lower to higher index)

    NumPy np.roll(arr, shift):
    - np.roll(arr, 1): elements move to the right (higher indices)
    - This matches FARGO3D: value from lower index moves to higher index

    So we use np.roll(field, shift) (positive shift, NOT -shift!)
    """
    # Create a copy for the shifted field
    field_new = field.copy()

    for j in range(ny):
        for k in range(nz):
            shift = nshift[j, k]

            # Shift by rolling (periodic in X)
            if shift != 0:
                # FARGO3D: aux[ll] = f[ll - nshift] means shift to right for positive nshift
                # NumPy: np.roll(arr, nshift) shifts elements to the right
                field_new[:, j, k] = np.roll(field[:, j, k], shift)

    # Copy back
    np.copyto(field, field_new)


def _advect_shift_torch(
    field,
    nshift,
    nx: int,
    ny: int,
    nz: int,
):
    """Optimized PyTorch implementation of shift advection for GPU.

    FARGO3D logic (advect_shift.c line 50-54):
    - itarget = i - nshift
    - aux[ll] = f[ltarget] where ltarget = ll - nshift
    - This means: value at position (i - nshift) goes to position i
    - If nshift > 0: material moves in +X direction (from lower to higher index)

    torch.roll(arr, shifts):
    - torch.roll(arr, 1): elements move to the right (higher indices)
    - This matches FARGO3D: value from lower index moves to higher index

    So we use torch.roll(field, shift) (positive shift, NOT -shift!)

    GPU Optimization:
    - Vectorized using torch.gather instead of Python loops
    - Avoids .item() calls that cause GPU→CPU synchronization
    - Single kernel launch instead of ny*nz individual rolls
    """
    if nx == 0 or ny == 0 or nz == 0:
        return

    # Early exit if no shifts needed
    if torch.all(nshift == 0):
        return

    # Create base indices for x dimension: shape [nx, 1, 1]
    i_idx = torch.arange(nx, device=field.device, dtype=torch.long).view(-1, 1, 1)

    # Compute source indices for gathering:
    # src_idx[i, j, k] = (i - nshift[j, k]) % nx
    # nshift broadcasts from [ny, nz] to [nx, ny, nz]
    # This is equivalent to torch.roll for each slice but fully vectorized
    src_idx = (i_idx - nshift.long()) % nx

    # Gather from field along x dimension, then copy back in-place
    # torch.gather creates a new tensor, so in-place copy is safe
    field.copy_(torch.gather(field, 0, src_idx))


@jit(nopython=True, parallel=True)
def advect_shift_kernel(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for shift advection.

    FARGO3D logic: aux[ll] = f[ll - nshift]
    - output[i] = input[i - nshift]
    - Positive nshift: material moves RIGHT (to higher indices)
    - Negative nshift: material moves LEFT (to lower indices)
    """
    field_new = field.copy()

    for j in prange(ny):
        for k in range(nz):
            shift = nshift[j, k]

            if shift != 0:
                for i in range(nx):
                    # FARGO3D: output[i] = input[i - nshift]
                    i_src = (i - shift) % nx
                    field_new[i, j, k] = field[i_src, j, k]

    # Copy back
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field_new[i, j, k]


def compute_vmed_weighted(
    vx: np.ndarray,
    density: np.ndarray,
    grid: 'Grid',
) -> np.ndarray:
    """
    Compute density-weighted azimuthal average of velocity.
    
    vx_med = sum_i(rho * vx) / sum_i(rho)
    
    Args:
        vx: X velocity field
        density: Density field
        grid: Grid object
    
    Returns:
        Density-weighted azimuthal average
    """
    nx, ny, nz = vx.shape
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # Weighted sum
        numerator = torch.sum(density * vx, dim=0)
        denominator = torch.sum(density, dim=0) + 1e-30
        vx_med = numerator / denominator
    else:
        numerator = np.sum(density * vx, axis=0)
        denominator = np.sum(density, axis=0) + 1e-30
        vx_med = numerator / denominator
    
    return vx_med