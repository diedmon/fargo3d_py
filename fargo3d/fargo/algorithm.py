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
    # Step 1: Compute azimuthal average of post-transport velocity from vx_temp.
    # This matches algogas.c/compute_residual.c, where ComputeVmed(Vx_temp) is
    # called just before ComputeResidual and Vx_temp is the input total X
    # velocity that gets split into:
    # - Vx      -> variable residual
    # - Vx_temp -> fixed/fractional residual
    vx_source = fluid.vx_temp.data
    vx_med = compute_vmed(vx_source, grid)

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

    # Step 3: Compute residual velocity and store it in vx while vx_temp keeps
    # the fixed/fractional residual. This matches compute_residual.c:
    #   INPUT(Vx_temp); OUTPUT(Vx); OUTPUT(Vx_temp)
    if HAS_TORCH and isinstance(fluid.vx.data, torch.Tensor):
        # Get ghost cell counts
        nghy = getattr(grid, 'nghy', 0)
        nghz = getattr(grid, 'nghz', 0)
        
        # Check if fields have ghost cells
        vx_has_ghost = (vx_source.shape[1] > grid.ny) or (vx_source.shape[2] > grid.nz)
        vx_med_has_ghost = (vx_med.shape[0] > grid.ny) or (vx_med.shape[1] > grid.nz)
        
        if vx_has_ghost and vx_med_has_ghost:
            fluid.vx.data.copy_(vx_source - vx_med.view(1, vx_med.shape[0], vx_med.shape[1]))
            fluid.vx_temp.data.copy_(vx_frac)
        else:
            if vx_med_has_ghost:
                vx_med_active = vx_med[nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            else:
                vx_med_active = vx_med

            if vx_has_ghost:
                vx_active = vx_source[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
                vx_residual_active = vx_active - vx_med_active.view(1, vx_med_active.shape[0], vx_med_active.shape[1])
                fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_residual_active
                fluid.vx_temp.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_frac
            else:
                vx_residual = vx_source - vx_med_active.view(1, vx_med_active.shape[0], vx_med_active.shape[1])
                fluid.vx.data.copy_(vx_residual)
                fluid.vx_temp.data.copy_(vx_frac)
    else:
        # CPU path with proper ghost cell handling
        # Get ghost cell counts
        nghy = getattr(grid, 'nghy', 0)
        nghz = getattr(grid, 'nghz', 0)
        
        # Check if fields have ghost cells
        vx_has_ghost = (vx_source.shape[1] > grid.ny) or (vx_source.shape[2] > grid.nz)
        vx_med_has_ghost = (vx_med.shape[0] > grid.ny) or (vx_med.shape[1] > grid.nz)
        
        if vx_has_ghost and vx_med_has_ghost:
            np.copyto(fluid.vx.data, vx_source - vx_med[np.newaxis, :, :])
            np.copyto(fluid.vx_temp.data, vx_frac)
        else:
            if vx_med_has_ghost:
                vx_med_active = vx_med[nghy:nghy + grid.ny, nghz:nghz + grid.nz]
            else:
                vx_med_active = vx_med

            if vx_has_ghost:
                vx_active = vx_source[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
                vx_residual_active = vx_active - vx_med_active[np.newaxis, :, :]
                fluid.vx.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_residual_active
                fluid.vx_temp.data[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_frac
            else:
                vx_residual = vx_source - vx_med_active[np.newaxis, :, :]
                np.copyto(fluid.vx.data, vx_residual)
                np.copyto(fluid.vx_temp.data, vx_frac)


def fargo_shift(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 1.0, isothermal: bool = True):
    """
    Perform FARGO shift after advection and reconstruct velocities.

    This is the second part of the FARGO algorithm.
    Called AFTER X advection.

    Translated from transport.c lines 145-158.

    CRITICAL: FARGO3D shifts the EXISTING momentum fields (Mpx, Mmx, etc.),
    it does NOT recompute them from velocity! The momentum fields were
    computed at the beginning of transport from the total velocity.

    The sequence in FARGO3D transport.c:
    1. momenta_x/y/z() - compute momenta from velocities
    2. Z, Y transport - transport momenta
    3. X transport with residual velocity
    4. AdvectSHIFT(Mpx, Mmx, Mpy, Mmy, Mpz, Mmz, Density)
    5. NewVelocity_x/y/z() - reconstruct from shifted momenta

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
    
    # FARGO3D shifts the EXISTING full fields, including ghosted Y/Z rows.
    density_a = fluid.density.data
    mmx_a = fluid.mmx.data
    mpx_a = fluid.mpx.data
    mmy_a = fluid.mmy.data
    mpy_a = fluid.mpy.data
    mmz_a = fluid.mmz.data
    mpz_a = fluid.mpz.data
    energy_a = fluid.energy.data if fluid.energy is not None else None
    
    # Shift all fields by nshift (density and momenta)
    # FARGO3D transport.c lines 145-158
    advect_shift(density_a, nshift, grid)
    advect_shift(mpx_a, nshift, grid)
    advect_shift(mmx_a, nshift, grid)
    advect_shift(mpy_a, nshift, grid)
    advect_shift(mmy_a, nshift, grid)
    advect_shift(mpz_a, nshift, grid)
    advect_shift(mmz_a, nshift, grid)
    
    # Apply density floor after shift
    if HAS_TORCH and isinstance(density_a, torch.Tensor):
        density_a.clamp_(min=1e-11)
    else:
        np.maximum(density_a, 1e-11, out=density_a)

    # CRITICAL: Only shift energy for ADIABATIC simulations!
    if energy_a is not None and not isothermal:
        advect_shift(energy_a, nshift, grid)
    
    # Reconstruct velocities from shifted momenta/density using new_velocity functions
    # This uses the proper volume-weighted reconstruction
    from ..hydro.momenta import new_velocity_x, new_velocity_y, new_velocity_z
    
    # Reconstruct velocities from the shifted momenta
    new_velocity_x(fluid, grid, omega_frame)
    new_velocity_y(fluid, grid, omega_frame)
    new_velocity_z(fluid, grid, omega_frame)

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
    
    CRITICAL: Only average over ACTIVE cells, not ghost cells!
    Ghost cells in vx have boundary condition values that would corrupt the mean.
    
    Args:
        vx: X velocity field (3D array, may include ghost cells)
        grid: Grid object
    
    Returns:
        2D array of azimuthally averaged velocity (shape: ny+2*nghy, nz+2*nghz)
        Ghost cells in Y/Z are preserved but only active cells in X are averaged.
    """
    nx, ny, nz = vx.shape
    
    # Get ghost cell counts
    nghx = getattr(grid, 'nghx', 0)
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nghz', 0)
    
    # Check if vx has ghost cells
    vx_has_ghost_x = nx > grid.nx
    vx_has_ghost_yz = (ny > grid.ny) or (nz > grid.nz)
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        return _compute_vmed_torch(vx, nx, ny, nz, nghx, nghy, nghz, grid.nx, grid.ny, grid.nz, vx_has_ghost_x, vx_has_ghost_yz)
    else:
        return _compute_vmed_numpy(vx, nx, ny, nz, nghx, nghy, nghz, grid.nx, grid.ny, grid.nz, vx_has_ghost_x, vx_has_ghost_yz)


def _compute_vmed_numpy(vx: np.ndarray, nx: int, ny: int, nz: int, nghx: int, nghy: int, nghz: int, grid_nx: int, grid_ny: int, grid_nz: int, has_ghost_x: bool, has_ghost_yz: bool) -> np.ndarray:
    """
    NumPy implementation of azimuthal averaging.
    
    CRITICAL: Only average over ACTIVE cells in X direction.
    Ghost cells in Y/Z are preserved in the output.
    
    vx_med[j, k] = (1/grid_nx) * sum_{i=nghx}^{nghx+grid_nx-1} vx[i, j, k]
    """
    if has_ghost_x:
        # Only average over active cells in X direction
        vx_active_x = vx[nghx:nghx + grid_nx, :, :]
        vx_med = np.mean(vx_active_x, axis=0)
    else:
        # No ghost cells in X, average over all
        vx_med = np.mean(vx, axis=0)
    
    return vx_med


def _compute_vmed_torch(vx, nx: int, ny: int, nz: int, nghx: int, nghy: int, nghz: int, grid_nx: int, grid_ny: int, grid_nz: int, has_ghost_x: bool, has_ghost_yz: bool):
    """
    PyTorch implementation of azimuthal averaging.
    
    CRITICAL: Only average over ACTIVE cells in X direction.
    Ghost cells in Y/Z are preserved in the output.
    """
    if has_ghost_x:
        # Only average over active cells in X direction
        vx_active_x = vx[nghx:nghx + grid_nx, :, :]
        vx_med = torch.mean(vx_active_x, dim=0)
    else:
        # No ghost cells in X, average over all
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
    
    # FARGO3D ComputeResidual runs on the full Y/Z mesh, including ghost cells.
    vx_med_has_ghost = (vx_med.shape[0] > ny_active) or (vx_med.shape[1] > nz_active)
    if vx_med_has_ghost:
        vx_med_work = vx_med
        ymed_work = grid.ymed
        zmed_work = grid.zmed
        ny_work, nz_work = vx_med.shape
    else:
        vx_med_work = vx_med
        ymed_work = grid.ymed[nghy:nghy + ny_active] if len(grid.ymed) > ny_active else grid.ymed
        zmed_work = grid.zmed[nghz:nghz + nz_active] if len(grid.zmed) > nz_active else grid.zmed
        ny_work, nz_work = vx_med.shape

    # Build zone_size_x as a 2D tensor [ny, nz]
    if grid.coordsys.name == "SPHERICAL":
        # zone_size_x = dx * r * sin(theta)
        r = torch.tensor(ymed_work, device=device, dtype=dtype).view(-1, 1)
        theta = torch.tensor(zmed_work, device=device, dtype=dtype).view(1, -1)
        zone_size_x = dx * r * torch.sin(theta)  # [ny, nz] via broadcast
    elif grid.coordsys.name == "CYLINDRICAL":
        # zone_size_x = dx * r
        r = torch.tensor(ymed_work, device=device, dtype=dtype).view(-1, 1)
        zone_size_x = dx * r  # [ny, 1] broadcast to [ny, nz]
    else:
        # Cartesian: zone_size_x = dx (scalar, broadcast everywhere)
        zone_size_x = dx

    # Compute ntilde = vx_med * dt / zone_size_x on the same mesh as FARGO3D.
    ntilde = vx_med_work * dt / zone_size_x

    # Compute nround = floor(ntilde + 0.5) -- round to nearest integer
    nround = torch.floor(ntilde + 0.5)  # [ny_active, nz_active]

    # nshift as int32
    nshift = nround.to(torch.int32)  # [ny_active, nz_active]

    # Compute fractional residual velocity
    # vx_frac_val = (ntilde - nround) * zone_size_x / dt  [ny_active, nz_active]
    vx_frac_val = (ntilde - nround) * zone_size_x / dt

    # Broadcast vx_frac from [ny, nz] to [nx, ny, nz]
    # Use expand which creates a view (no memory copy)
    vx_frac = vx_frac_val.view(1, ny_work, nz_work).expand(nx, -1, -1).clone()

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
    
    # FARGO3D ComputeResidual runs on the full Y/Z mesh, including ghost cells.
    vx_med_has_ghost = (vx_med.shape[0] > ny_active) or (vx_med.shape[1] > nz_active)
    if vx_med_has_ghost:
        vx_med_work = vx_med
        ymed_work = grid.ymed
        zmed_work = grid.zmed
        ny_work, nz_work = vx_med.shape
    else:
        vx_med_work = vx_med
        ymed_work = grid.ymed[nghy:nghy + ny_active] if len(grid.ymed) > ny_active else grid.ymed
        zmed_work = grid.zmed[nghz:nghz + nz_active] if len(grid.zmed) > nz_active else grid.zmed
        ny_work, nz_work = vx_med.shape

    # Build zone_size_x as a 2D array
    if grid.coordsys.name == "SPHERICAL":
        r = np.asarray(ymed_work).reshape(-1, 1)
        theta = np.asarray(zmed_work).reshape(1, -1)
        zone_size_x = dx * r * np.sin(theta)  # [ny, nz]
    elif grid.coordsys.name == "CYLINDRICAL":
        r = np.asarray(ymed_work).reshape(-1, 1)
        zone_size_x = dx * r  # [ny, 1]
    else:
        zone_size_x = dx

    # Compute ntilde = vx_med * dt / zone_size_x on the same mesh as FARGO3D.
    ntilde = vx_med_work * dt / zone_size_x

    # Compute nround = floor(ntilde + 0.5)
    nround = np.floor(ntilde + 0.5)

    # nshift as int32
    nshift = nround.astype(np.int32)

    # Compute fractional residual velocity
    vx_frac_val = (ntilde - nround) * zone_size_x / dt

    # Broadcast to 3D: [nx, ny, nz]
    vx_frac = np.broadcast_to(vx_frac_val[np.newaxis, :, :], (nx, ny_work, nz_work)).copy()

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
