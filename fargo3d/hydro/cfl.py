"""
CFL module for FARGO3D Python.

Translated from: cfl.c, cfl_b.c, cfl_fluids_min.c

This module handles the CFL (Courant-Friedrichs-Lewy) condition for
determining the time step in hydrodynamic simulations.

All operations use PyTorch for GPU acceleration when available.
"""

import numpy as np
from typing import Optional, List

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Import compute_vmed for FARGO CFL
from ..fargo.algorithm import compute_vmed

# CFL constants (from define.h)
CVNR = 1.41  # Courant number for radial direction
CVNL = 0.05  # Courant number for azimuthal direction


def compute_cfl(
    density,
    vx,
    vy,
    vz,
    grid,
    cs: float = 1.0,
    cfl_factor: float = 0.5,
    energy=None,
    gamma: float = 1.4,
    isothermal: bool = True,
    vx_med=None,
    viscosity: float = 0.0,
) -> float:
    """
    Compute the CFL time step.

    Translated from cfl.c and cfl_b.c.

    FARGO3D uses a comprehensive CFL formula:
    dt = CFL / sqrt(cfl1^2 + cfl2^2 + cfl3^2 + cfl4^2 + cfl5^2 + cfl7^2)

    Where:
    - cfl1 = cs/dx (sound speed)
    - cfl2 = |vx_residual|/dx (FARGO: residual velocity in X)
    - cfl3 = |vy|/dy (radial velocity)
    - cfl4 = |vz|/dz (vertical velocity)
    - cfl5 = velocity differences (for artificial viscosity)
    - cfl7 = viscosity term

    Additionally, cfl_b.c computes a SHEAR LIMIT:
    shearlimit = CFL * dx / |vx_med[j]/r[j] - vx_med[j+1]/r[j+1]|

    This shear limit is critical for FARGO simulations - it constrains
    the time step based on differential rotation between adjacent radial zones.

    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        grid: Grid object
        cs: Sound speed (for isothermal)
        cfl_factor: CFL safety factor (typically 0.3-0.5)
        energy: Energy field (for adiabatic)
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
        vx_med: Azimuthal mean velocity (2D array) for FARGO CFL
        viscosity: Kinematic viscosity (NU parameter)

    Returns:
        Time step satisfying CFL condition
    """
    # Get ghost cell counts for proper indexing
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Keep the full fields around for Y/Z edge-neighbor lookups. FARGO3D samples
    # j+1 and k+1 from ghost cells at the last active row/column.
    density_full = density
    vx_full = vx
    vy_full = vy
    vz_full = vz
    energy_full = energy
    vx_med_full = vx_med

    # Extract active cells only (exclude ghost cells)
    has_ghost_cells = (density.shape[1] > grid.ny) or (density.shape[2] > grid.nz)
    
    if has_ghost_cells:
        active = (slice(nghx, nghx + grid.nx), slice(nghy, nghy + grid.ny), slice(nghz, nghz + grid.nz))
        density = density_full[active]
        vx = vx_full[active]
        vy = vy_full[active]
        vz = vz_full[active]
        if energy is not None:
            energy = energy_full[active]
        if vx_med is not None and (vx_med.shape[0] > grid.ny or vx_med.shape[1] > grid.nz):
            vx_med = vx_med[nghy:nghy + grid.ny, nghz:nghz + grid.nz]
    
    # Convert to tensors if needed
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float64)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)

    # Compute sound speed field
    # FARGO3D has three EOS types:
    # 1. Globally isothermal: constant cs parameter, no energy field
    # 2. Locally isothermal: energy field contains cs (sound speed) at each cell
    #    (NOT cs^2! See condinit.c: e[l] = h*sqrt(G*MSTAR/r) which is cs)
    # 3. Adiabatic: energy field contains internal energy, cs = sqrt(gamma*(gamma-1)*E/rho)
    if energy is not None:
        # Locally isothermal or adiabatic - use energy field
        if not torch.is_tensor(energy):
            energy = torch.tensor(energy, dtype=torch.float64)
        if isothermal:
            # Locally isothermal: energy stores cs directly (FARGO3D convention)
            # See cfl.c line 156-157: soundspeed2 = cs[ll]*cs[ll]
            cs_field = energy
        else:
            # Adiabatic: cs = sqrt(gamma * P / rho) = sqrt(gamma*(gamma-1)*E/rho)
            cs_field = torch.sqrt(gamma * (gamma - 1) * energy / (density + 1e-30))
    else:
        # Globally isothermal: use constant cs parameter
        cs_field = cs * torch.ones_like(density)

    device = density.device
    dtype = density.dtype
    dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed

    dx_t = torch.as_tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
    dy_t = torch.as_tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
    dz_t = torch.as_tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)

    if grid.coordsys.name == "SPHERICAL":
        ymed_t = torch.as_tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_t = torch.as_tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        dx_3d = dx_t * ymed_t * torch.sin(zmed_t)
        dy_3d = dy_t
        dz_3d = dz_t * ymed_t
    elif grid.coordsys.name == "CYLINDRICAL":
        ymed_t = torch.as_tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        dx_3d = dx_t * ymed_t
        dy_3d = dy_t
        dz_3d = dz_t
    else:
        dx_3d = dx_t
        dy_3d = dy_t
        dz_3d = dz_t

    # FARGO3D cfl_b.c uses Mindx = min(Sxi), i.e. the minimum azimuthal face width.
    mindx = float(np.min(dx_active))

    if has_ghost_cells:
        vy_next = vy_full[nghx:nghx + grid.nx, nghy + 1:nghy + grid.ny + 1, nghz:nghz + grid.nz]
        vz_next = vz_full[nghx:nghx + grid.nx, nghy:nghy + grid.ny, nghz + 1:nghz + grid.nz + 1]
    else:
        vy_next = np.empty_like(vy.cpu().numpy() if torch.is_tensor(vy) else vy)
        vz_next = np.empty_like(vz.cpu().numpy() if torch.is_tensor(vz) else vz)
        vy_np = vy.cpu().numpy() if torch.is_tensor(vy) else vy
        vz_np = vz.cpu().numpy() if torch.is_tensor(vz) else vz
        vy_next[:, :-1, :] = vy_np[:, 1:, :]
        vy_next[:, -1, :] = vy_np[:, -1, :]
        vz_next[:, :, :-1] = vz_np[:, :, 1:]
        vz_next[:, :, -1] = vz_np[:, :, -1]

    vy_next = torch.as_tensor(vy_next, device=device, dtype=dtype)
    vz_next = torch.as_tensor(vz_next, device=device, dtype=dtype)

    # FARGO3D CFL formula (line 249 in cfl.c):
    # dtime[ll] = CFL/sqrt(cfl1^2 + cfl2^2 + cfl3^2 + cfl4^2 + cfl5^2 + cfl7^2)

    # cfl1: sound speed term (max over directions)
    cfl1_x = cs_field / dx_3d
    cfl1_y = cs_field / dy_3d
    cfl1_z = cs_field / dz_3d
    cfl1 = torch.maximum(torch.maximum(cfl1_x, cfl1_y), cfl1_z)

    # cfl2: X velocity term (FARGO uses residual velocity)
    if vx_med is not None:
        # FARGO mode: use residual velocity for X direction
        if not torch.is_tensor(vx_med):
            vx_med = torch.tensor(vx_med, device=device, dtype=dtype)
        # Broadcast vx_med (ny, nz) to (nx, ny, nz) and compute residual
        vx_residual = vx - vx_med.view(1, vx_med.shape[0], vx_med.shape[1])
        # FARGO3D uses max(|vx_residual[i]|, |vx_residual[i+1]|)
        vx_shifted = torch.roll(vx_residual, -1, dims=0)
        vx_max = torch.maximum(torch.abs(vx_residual), torch.abs(vx_shifted))
        cfl2 = vx_max / dx_3d
    else:
        # Standard mode: use total velocity
        vx_shifted = torch.roll(vx, -1, dims=0)
        vx_max = torch.maximum(torch.abs(vx), torch.abs(vx_shifted))
        cfl2 = vx_max / dx_3d

    # cfl3: Y velocity term
    vy_max = torch.maximum(torch.abs(vy), torch.abs(vy_next))
    cfl3 = vy_max / dy_3d

    # cfl4: Z velocity term
    vz_max = torch.maximum(torch.abs(vz), torch.abs(vz_next))
    cfl4 = vz_max / dz_3d

    # cfl5: velocity difference term (for artificial viscosity)
    # FARGO3D: cfl5 = max(|vx[i+1]-vx[i]|/dx, |vy[j+1]-vy[j]|/dy, |vz[k+1]-vz[k]|/dz) * 4*CVNR
    # IMPORTANT: cfl5 uses FULL velocity difference, NOT residual (see FARGO3D cfl.c line 211)
    # This captures velocity gradients for artificial viscosity
    vx_full_shifted = torch.roll(vx, -1, dims=0)
    dvx = torch.abs(vx_full_shifted - vx) / dx_3d
    dvy = torch.abs(vy_next - vy) / dy_3d
    dvz = torch.abs(vz_next - vz) / dz_3d
    cfl5 = torch.maximum(torch.maximum(dvx, dvy), dvz) * 4.0 * CVNR

    # cfl7: viscosity term
    # FARGO3D: cfl7 = 4 * viscosity * (max(1/dx, 1/dy, 1/dz))^2
    if viscosity > 0:
        inv_dx = 1.0 / dx_3d
        inv_dy = 1.0 / dy_3d
        inv_dz = 1.0 / dz_3d
        inv_max = torch.maximum(torch.maximum(inv_dx, inv_dy), inv_dz)
        cfl7 = 4.0 * viscosity * inv_max ** 2
    else:
        cfl7 = torch.zeros_like(cfl1)

    # Compute per-cell time step using FARGO3D formula
    cfl_sum_sq = cfl1**2 + cfl2**2 + cfl3**2 + cfl4**2 + cfl5**2 + cfl7**2
    dt_per_cell = cfl_factor / torch.sqrt(cfl_sum_sq + 1e-30)

    # Take minimum across all cells (like FARGO3D's reduction_full_MIN)
    dt = torch.min(dt_per_cell).item()

    # CRITICAL: Compute shear limit from cfl_b.c
    # This is essential for FARGO simulations with Keplerian differential rotation
    # FARGO3D: shearlimit = CFL * Mindx / |vxmed[j]/r[j] - vxmed[j+1]/r[j+1]|
    if vx_med is not None and hasattr(grid, 'ymed'):
        if vx_med_full is not None and hasattr(vx_med_full, 'shape') and (
            vx_med_full.shape[0] > grid.ny or vx_med_full.shape[1] > grid.nz
        ):
            shear_vx_med = vx_med_full
            shear_ymed = grid.ymed
            shear_limit = compute_shear_limit(
                shear_vx_med,
                shear_ymed,
                cfl_factor,
                mindx,
                grid.coordsys.name,
                device,
                dtype,
                nghy=nghy,
                ny_active=grid.ny,
                nghz=nghz,
                nz_active=grid.nz,
            )
        else:
            shear_limit = compute_shear_limit(
                vx_med, ymed_active, cfl_factor, mindx,
                grid.coordsys.name, device, dtype
            )
        if shear_limit < dt:
            dt = shear_limit

    return dt


def compute_shear_limit(
    vx_med,
    ymed: np.ndarray,
    cfl_factor: float,
    mindx: float,
    coordsys_name: str,
    device,
    dtype,
    nghy: int = 0,
    ny_active: int | None = None,
    nghz: int = 0,
    nz_active: int | None = None,
) -> float:
    """
    Compute shear limit for FARGO CFL.

    Translated from cfl_b.c.

    In a Keplerian disk, the azimuthal velocity varies with radius:
    v_phi ∝ r^(-1/2)

    This creates shear between adjacent radial zones. The FARGO algorithm
    handles this by shifting, but there's a limit on how much shear can
    be handled in one time step.

    The shear limit formula from FARGO3D cfl_b.c (lines 23-27):
    - Cartesian: shearlimit = CFL * dx / |vxmed[j] - vxmed[j+1]|
    - Cylindrical/Spherical: shearlimit = CFL * dx / |vxmed[j]/r[j] - vxmed[j+1]/r[j+1]|

    Note: For spherical coordinates, FARGO3D uses the same formula as cylindrical
    (divides by radius only, not r*sin(theta)). This is valid for thin disks
    near the equatorial plane where sin(theta) ≈ 1.

    Args:
        vx_med: Azimuthal mean velocity (2D: ny x nz)
        ymed: Radial coordinates
        cfl_factor: CFL safety factor
        mindx: Minimum dx (from grid)
        coordsys_name: Coordinate system name ("CYLINDRICAL", "SPHERICAL", etc.)
        device: Torch device
        dtype: Torch dtype
        nghy: Lower Y ghost count when vx_med is a full YZ mesh
        ny_active: Active Y cell count when vx_med is a full YZ mesh
        nghz: Lower Z ghost count when vx_med is a full YZ mesh
        nz_active: Active Z cell count when vx_med is a full YZ mesh

    Returns:
        Shear limit time step
    """
    if not torch.is_tensor(vx_med):
        vx_med = torch.tensor(vx_med, device=device, dtype=dtype)

    ny, nz = vx_med.shape
    full_mesh = ny_active is not None and nz_active is not None and ny > ny_active

    if coordsys_name == "CARTESIAN":
        vxmed_shifted = torch.roll(vx_med, -1, dims=0)
        v_diff = torch.abs(vx_med - vxmed_shifted)
        if full_mesh:
            v_diff = v_diff[nghy:nghy + ny_active, nghz:nghz + nz_active]
        else:
            v_diff[-1, :] = v_diff[-2, :]
        shear_limit = cfl_factor * mindx / (torch.max(v_diff) + 1e-30)
    else:
        ymed_tensor = torch.tensor(ymed, device=device, dtype=dtype)
        omega = vx_med / ymed_tensor.view(-1, 1)
        omega_shifted = torch.roll(omega, -1, dims=0)
        omega_diff = torch.abs(omega - omega_shifted)
        if full_mesh:
            omega_diff = omega_diff[nghy:nghy + ny_active, nghz:nghz + nz_active]
        else:
            omega_diff[-1, :] = omega_diff[-2, :]
        shear_limit = cfl_factor * mindx / (torch.max(omega_diff) + 1e-30)

    return shear_limit.item()


def cfl_condition(
    vx,
    vy,
    vz,
    cs: float,
    dx,
    dy,
    dz,
    cfl_factor: float = 0.5,
) -> float:
    """
    Simple CFL condition for uniform sound speed.
    
    Args:
        vx: X velocity array
        vy: Y velocity array
        vz: Z velocity array
        cs: Sound speed (scalar)
        dx: X cell sizes
        dy: Y cell sizes
        dz: Z cell sizes
        cfl_factor: CFL safety factor
    
    Returns:
        Time step satisfying CFL condition
    """
    # Convert to tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(dx):
        dx = torch.tensor(dx, dtype=torch.float64)
    if not torch.is_tensor(dy):
        dy = torch.tensor(dy, dtype=torch.float64)
    if not torch.is_tensor(dz):
        dz = torch.tensor(dz, dtype=torch.float64)
    
    # Create sound speed array
    cs_array = cs * torch.ones_like(vx)
    
    nx, ny, nz = vx.shape
    
    # Create 3D cell size arrays
    dx_3d = dx.view(-1, 1, 1)
    dy_3d = dy.view(1, -1, 1)
    dz_3d = dz.view(1, 1, -1)
    
    # Compute CFL time step
    speed_x = torch.abs(vx) + cs_array
    speed_y = torch.abs(vy) + cs_array
    speed_z = torch.abs(vz) + cs_array
    
    dt_x = torch.min(dx_3d / (speed_x + 1e-30))
    dt_y = torch.min(dy_3d / (speed_y + 1e-30))
    dt_z = torch.min(dz_3d / (speed_z + 1e-30))
    
    dt = min(dt_x.item(), dt_y.item(), dt_z.item())
    dt *= cfl_factor
    
    return dt


def cfl_fluids_min(
    fluids: List,
    grid,
    cfl_factor: float = 0.5,
    cs: float = 1.0,
    gamma: float = 1.4,
    isothermal: bool = True,
    use_fargo: bool = True,
    viscosity: float = 0.0,
) -> float:
    """
    Compute minimum CFL time step across all fluids.

    Translated from cfl_fluids_min.c.

    For FARGO simulations, uses vx_med (azimuthal mean velocity) and
    residual velocity for X-direction CFL constraint.

    IMPORTANT: vx_med must be computed BEFORE calling this function,
    at the top of the DT loop (like in FARGO3D main.c).

    Args:
        fluids: List of Fluid objects
        grid: Grid object
        cfl_factor: CFL safety factor
        cs: Sound speed
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
        use_fargo: Whether to use FARGO CFL (residual velocity for X)
        viscosity: Kinematic viscosity (NU parameter)

    Returns:
        Minimum time step across all fluids
    """
    min_dt = float('inf')

    for fluid in fluids:
        # Use pre-computed vx_med (should be computed at top of DT loop)
        vx_med = None
        if use_fargo and fluid.vx_med is not None:
            vx_med = fluid.vx_med.data
        elif use_fargo:
            # Fallback: compute vx_med on the fly (should not happen normally)
            vx_med = compute_vmed(fluid.vx.data, grid)

        dt = compute_cfl(
            density=fluid.density.data,
            vx=fluid.vx.data,
            vy=fluid.vy.data,
            vz=fluid.vz.data,
            grid=grid,
            cs=cs,
            cfl_factor=cfl_factor,
            energy=fluid.energy.data if fluid.energy is not None else None,
            gamma=gamma,
            isothermal=isothermal,
            vx_med=vx_med,
            viscosity=viscosity,
        )
        min_dt = min(min_dt, dt)

    return min_dt
