"""
Transport module for FARGO3D Python using staggered momentum fields.

This is a simplified implementation that follows FARGO3D's approach:
1. Compute momenta from velocities BEFORE transport
2. Transport density and each momentum field using Van Leer
3. Reconstruct velocities from momenta AFTER all transport

This is much simpler than the previous implementation and matches FARGO3D exactly.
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


def _get_transport_scratch(fluid: 'Fluid', name: str, template):
    """
    Reuse persistent transport scratch arrays like FARGO3D's global Qs/DensStar.

    FARGO3D allocates these work fields once and each Van Leer pass only
    overwrites the interior interfaces, leaving the outer layers untouched.
    Keeping persistent scratch arrays lets the Python port mirror that behavior
    instead of reseeding those layers from the current cell-centered state.
    """
    scratch = getattr(fluid, name, None)

    if HAS_TORCH and isinstance(template, torch.Tensor):
        if (
            scratch is None
            or not isinstance(scratch, torch.Tensor)
            or scratch.shape != template.shape
            or scratch.device != template.device
            or scratch.dtype != template.dtype
        ):
            scratch = torch.zeros_like(template)
            setattr(fluid, name, scratch)
        return scratch

    if (
        scratch is None
        or (HAS_TORCH and isinstance(scratch, torch.Tensor))
        or scratch.shape != template.shape
        or scratch.dtype != template.dtype
    ):
        scratch = np.zeros_like(template)
        setattr(fluid, name, scratch)
    return scratch


def _as_torch_transport_field(field):
    """Return a tensor view for transport, sharing NumPy storage when possible."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for exact transport operations.")
    if torch.is_tensor(field):
        return field
    return torch.from_numpy(field)


def _transport_z_momentum_exact(fluid: 'Fluid', grid: 'Grid', dt: float, rho, vz, isothermal: bool = True):
    """Exact FARGO3D Z transport on torch tensors (CPU or GPU)."""
    from .transport import (
        _vanleer_z_a,
        _vanleer_z_b,
        _update_density_z_fargo3d_exact,
        _update_z_exact,
    )
    from .transport_optimized import _get_cached_geometry

    geom = _get_cached_geometry(grid, rho.device, rho.dtype)
    zone_size_z = geom['zone_size_z']
    surf_z = geom['surf_z']
    cell_volume = geom['cell_volume']

    rho_old = rho.clone()

    slope = _vanleer_z_a(
        rho_old,
        zone_size_z,
        scratch=_get_transport_scratch(fluid, "_slope_scratch", rho_old),
    )
    dens_star = _vanleer_z_b(
        rho_old,
        slope,
        vz,
        zone_size_z,
        dt,
        scratch=_get_transport_scratch(fluid, "_dens_star_scratch", rho_old),
    )

    fields = [
        _as_torch_transport_field(fluid.mpx.data),
        _as_torch_transport_field(fluid.mmx.data),
        _as_torch_transport_field(fluid.mpy.data),
        _as_torch_transport_field(fluid.mmy.data),
        _as_torch_transport_field(fluid.mpz.data),
        _as_torch_transport_field(fluid.mmz.data),
    ]
    if fluid.energy is not None and not isothermal:
        fields.append(_as_torch_transport_field(fluid.energy.data))

    for field in fields:
        div_rho = field / (rho_old + 1e-30)
        slope = _vanleer_z_a(
            div_rho,
            zone_size_z,
            scratch=_get_transport_scratch(fluid, "_slope_scratch", div_rho),
        )
        qs = _vanleer_z_b(
            div_rho,
            slope,
            vz,
            zone_size_z,
            dt,
            scratch=_get_transport_scratch(fluid, "_qs_scratch", div_rho),
        )
        _update_z_exact(field, qs, dens_star, vz, surf_z, cell_volume, dt)

    _update_density_z_fargo3d_exact(rho, dens_star, vz, surf_z, cell_volume, dt)
    rho.clamp_(min=1e-11)


def _transport_y_momentum_exact(fluid: 'Fluid', grid: 'Grid', dt: float, rho, vy, isothermal: bool = True):
    """Exact FARGO3D Y transport on torch tensors (CPU or GPU)."""
    from .transport import (
        _vanleer_y_a,
        _vanleer_y_b,
        _update_density_y_fargo3d_exact,
        _update_y_exact,
    )
    from .transport_optimized import _get_cached_geometry

    geom = _get_cached_geometry(grid, rho.device, rho.dtype)
    zone_size_y = geom['zone_size_y']
    surf_y = geom['surf_y']
    cell_volume = geom['cell_volume']

    rho_old = rho.clone()

    slope = _vanleer_y_a(
        rho_old,
        zone_size_y,
        scratch=_get_transport_scratch(fluid, "_slope_scratch", rho_old),
    )
    dens_star = _vanleer_y_b(
        rho_old,
        slope,
        vy,
        zone_size_y,
        dt,
        scratch=_get_transport_scratch(fluid, "_dens_star_scratch", rho_old),
    )

    fields = [
        _as_torch_transport_field(fluid.mpx.data),
        _as_torch_transport_field(fluid.mmx.data),
        _as_torch_transport_field(fluid.mpy.data),
        _as_torch_transport_field(fluid.mmy.data),
        _as_torch_transport_field(fluid.mpz.data),
        _as_torch_transport_field(fluid.mmz.data),
    ]
    if fluid.energy is not None and not isothermal:
        fields.append(_as_torch_transport_field(fluid.energy.data))

    for field in fields:
        div_rho = field / (rho_old + 1e-30)
        slope = _vanleer_y_a(
            div_rho,
            zone_size_y,
            scratch=_get_transport_scratch(fluid, "_slope_scratch", div_rho),
        )
        qs = _vanleer_y_b(
            div_rho,
            slope,
            vy,
            zone_size_y,
            dt,
            scratch=_get_transport_scratch(fluid, "_qs_scratch", div_rho),
        )
        _update_y_exact(field, qs, dens_star, vy, surf_y, cell_volume, dt)

    _update_density_y_fargo3d_exact(rho, dens_star, vy, surf_y, cell_volume, dt)
    rho.clamp_(min=1e-11)


def _transport_x_momentum_exact(fluid: 'Fluid', grid: 'Grid', dt: float, rho, vx_adv, isothermal: bool = True, use_ppa: bool = False):
    """Exact FARGO3D X transport on torch tensors (CPU or GPU)."""
    rho_old = rho.clone()
    if use_ppa:
        dens_star = _compute_x_ppa_interface_states_gpu(rho_old, vx_adv, grid, dt)
        update_quantity = _transport_field_x_quantity_ppa_gpu
    else:
        dens_star = _compute_x_vanleer_interface_states_gpu(rho_old, vx_adv, grid, dt)
        update_quantity = _transport_field_x_quantity_vanleer_gpu

    fields = [
        _as_torch_transport_field(fluid.mpx.data),
        _as_torch_transport_field(fluid.mmx.data),
        _as_torch_transport_field(fluid.mpy.data),
        _as_torch_transport_field(fluid.mmy.data),
        _as_torch_transport_field(fluid.mpz.data),
        _as_torch_transport_field(fluid.mmz.data),
    ]
    if fluid.energy is not None and not isothermal:
        fields.append(_as_torch_transport_field(fluid.energy.data))

    for field in fields:
        update_quantity(field, rho_old, dens_star, vx_adv, grid, dt)

    _update_density_x_exact_gpu(rho, dens_star, vx_adv, grid, dt)
    rho.clamp_(min=1e-11)


def transport_z_momentum(fluid: 'Fluid', grid: 'Grid', dt: float, isothermal: bool = True):
    """
    Transport ALL momentum fields and density in Z direction using Van Leer.
    
    CRITICAL: FARGO3D transports ALL momenta in each direction, not just Z-momentum!
    From transport.c:
        TransportZ(Mpx, Qs, dt); TransportZ(Mmx, Qs, dt);  // X-momenta
        TransportZ(Mpy, Qs, dt); TransportZ(Mmy, Qs, dt);  // Y-momenta
        TransportZ(Mpz, Qs, dt); TransportZ(Mmz, Qs, dt);  // Z-momenta
        TransportZ(Density, Qs, dt);
    """
    # Get advection velocity (vz_temp from sources)
    vz = fluid.vz_temp.data
    rho = fluid.density.data

    if HAS_TORCH:
        rho_t = _as_torch_transport_field(rho)
        vz_t = _as_torch_transport_field(vz)
        _transport_z_momentum_exact(fluid, grid, dt, rho_t, vz_t, isothermal=isothermal)
    else:
        # Legacy fallback when torch is unavailable.
        _transport_field_z_cpu(fluid.density.data, vz, grid, dt)
        fluid.density.data = np.maximum(fluid.density.data, 1e-11)
        _transport_field_z_cpu(fluid.mpx.data, vz, grid, dt)
        _transport_field_z_cpu(fluid.mmx.data, vz, grid, dt)
        _transport_field_z_cpu(fluid.mpy.data, vz, grid, dt)
        _transport_field_z_cpu(fluid.mmy.data, vz, grid, dt)
        _transport_field_z_cpu(fluid.mpz.data, vz, grid, dt)
        _transport_field_z_cpu(fluid.mmz.data, vz, grid, dt)
        if fluid.energy is not None and not isothermal:
            _transport_field_z_cpu(fluid.energy.data, vz, grid, dt)


def _transport_field_z_gpu(field, vz, grid, dt):
    """Transport a single field in Z direction using Van Leer."""
    from .transport import (
        _vanleer_z_a,
        _vanleer_z_b,
        _update_density_z_fargo3d_exact,
        _compute_zone_sizes_full,
        _compute_volumes_and_surfaces_full,
    )
    
    nx, ny, nz = field.shape
    device = field.device
    dtype = field.dtype
    
    # Get zone sizes and volumes
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(grid)
    
    # Van Leer transport
    slope = _vanleer_z_a(field, zone_size_z)
    qs = _vanleer_z_b(field, slope, vz, zone_size_z, dt)
    _update_density_z_fargo3d_exact(field, qs, vz, surf_z, cell_volume, dt)


def _transport_field_z_cpu(field, vz, grid, dt):
    """Simple upwind transport for CPU."""
    nx, ny, nz = field.shape
    nghz = getattr(grid, 'nghz', 3)
    
    # Get cell sizes
    if len(grid.dz) >= nz:
        dz = grid.dz
    else:
        dz_active = grid.dz[nghz:nghz + grid.nz]
        dz_left = [dz_active[0]] * nghz
        dz_right = [dz_active[-1]] * nghz
        dz = np.concatenate([dz_left, dz_active, dz_right])
    
    field_new = field.copy()
    for k in range(nz):
        kp1 = min(k + 1, nz - 1)
        km1 = max(k - 1, 0)
        
        for i in range(nx):
            for j in range(ny):
                # Right flux
                if vz[i, j, k] > 0:
                    flux_right = vz[i, j, k] * field[i, j, k]
                else:
                    flux_right = vz[i, j, k] * field[i, j, kp1]
                
                # Left flux
                vz_km1 = vz[i, j, km1]
                if vz_km1 > 0:
                    flux_left = vz_km1 * field[i, j, km1]
                else:
                    flux_left = vz_km1 * field[i, j, k]
                
                field_new[i, j, k] = field[i, j, k] - dt * (flux_right - flux_left) / dz[k]
    
    field[:] = field_new


def transport_y_momentum(fluid: 'Fluid', grid: 'Grid', dt: float, isothermal: bool = True):
    """
    Transport ALL momentum fields and density in Y direction using Van Leer.
    
    CRITICAL: FARGO3D transports ALL momenta in each direction, not just Y-momentum!
    From transport.c:
        TransportY(Mpx, Qs, dt); TransportY(Mmx, Qs, dt);  // X-momenta
        TransportY(Mpy, Qs, dt); TransportY(Mmy, Qs, dt);  // Y-momenta
        TransportY(Mpz, Qs, dt); TransportY(Mmz, Qs, dt);  // Z-momenta
        TransportY(Density, Qs, dt);
    """
    # Get advection velocity (vy_temp from sources)
    vy = fluid.vy_temp.data
    rho = fluid.density.data

    if HAS_TORCH:
        rho_t = _as_torch_transport_field(rho)
        vy_t = _as_torch_transport_field(vy)
        _transport_y_momentum_exact(fluid, grid, dt, rho_t, vy_t, isothermal=isothermal)
    else:
        # Legacy fallback when torch is unavailable.
        _transport_field_y_cpu(fluid.density.data, vy, grid, dt)
        fluid.density.data = np.maximum(fluid.density.data, 1e-11)
        _transport_field_y_cpu(fluid.mpx.data, vy, grid, dt)
        _transport_field_y_cpu(fluid.mmx.data, vy, grid, dt)
        _transport_field_y_cpu(fluid.mpy.data, vy, grid, dt)
        _transport_field_y_cpu(fluid.mmy.data, vy, grid, dt)
        _transport_field_y_cpu(fluid.mpz.data, vy, grid, dt)
        _transport_field_y_cpu(fluid.mmz.data, vy, grid, dt)
        if fluid.energy is not None and not isothermal:
            _transport_field_y_cpu(fluid.energy.data, vy, grid, dt)


def _transport_field_y_gpu(field, vy, grid, dt):
    """Transport a single field in Y direction using Van Leer."""
    from .transport import (
        _vanleer_y_a,
        _vanleer_y_b,
        _update_density_y_fargo3d_exact,
        _compute_zone_sizes_full,
        _compute_volumes_and_surfaces_full,
    )
    
    # Get zone sizes and volumes
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(grid)
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(grid)
    
    # Van Leer transport
    slope = _vanleer_y_a(field, zone_size_y)
    qs = _vanleer_y_b(field, slope, vy, zone_size_y, dt)
    _update_density_y_fargo3d_exact(field, qs, vy, surf_y, cell_volume, dt)


def _transport_field_y_cpu(field, vy, grid, dt):
    """Simple upwind transport for CPU."""
    nx, ny, nz = field.shape
    nghy = getattr(grid, 'nghy', 3)
    
    # Get cell sizes
    if len(grid.dy) >= ny:
        dy = grid.dy
    else:
        dy_active = grid.dy[nghy:nghy + grid.ny]
        dy_left = [dy_active[0]] * nghy
        dy_right = [dy_active[-1]] * (ny - nghy - grid.ny)
        dy = np.concatenate([dy_left, dy_active, dy_right])
    
    field_new = field.copy()
    for j in range(ny):
        jp1 = min(j + 1, ny - 1)
        jm1 = max(j - 1, 0)
        
        for i in range(nx):
            for k in range(nz):
                # Right flux
                if vy[i, j, k] > 0:
                    flux_right = vy[i, j, k] * field[i, j, k]
                else:
                    flux_right = vy[i, j, k] * field[i, jp1, k]
                
                # Left flux
                vy_jm1 = vy[i, jm1, k]
                if vy_jm1 > 0:
                    flux_left = vy_jm1 * field[i, jm1, k]
                else:
                    flux_left = vy_jm1 * field[i, j, k]
                
                field_new[i, j, k] = field[i, j, k] - dt * (flux_right - flux_left) / dy[j]
    
    field[:] = field_new


def transport_x_momentum(fluid: 'Fluid', grid: 'Grid', dt: float, vx_adv=None, isothermal: bool = True):
    """
    Transport all X-advection quantities using the FARGO residual velocity.
    
    This must follow FARGO3D transport.c, where the X pass advects:
    - Mpx / Mmx
    - Mpy / Mmy
    - Mpz / Mmz
    - Energy (adiabatic only)
    - Density

    The staggered momentum fields are reconstructed after the later SHIFT step,
    so every transported quantity has to participate in the X advection before
    AdvectSHIFT() is applied.
    """
    if vx_adv is None:
        vx_adv = fluid.vx_temp.data
    
    rho = fluid.density.data

    if HAS_TORCH:
        rho_t = _as_torch_transport_field(rho)
        vx_t = _as_torch_transport_field(vx_adv)
        _transport_x_momentum_exact(fluid, grid, dt, rho_t, vx_t, isothermal=isothermal, use_ppa=False)
    else:
        # Legacy fallback when torch is unavailable.
        dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
        _transport_field_x_cpu(fluid.density.data, vx_adv, dx, dt)
        fluid.density.data = np.maximum(fluid.density.data, 1e-11)
        _transport_field_x_cpu(fluid.mpx.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmx.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mpy.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmy.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mpz.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmz.data, vx_adv, dx, dt)
        if fluid.energy is not None and not isothermal:
            _transport_field_x_cpu(fluid.energy.data, vx_adv, dx, dt)


def _transport_field_x_gpu(field, vx, grid, dt):
    """Transport a single field in X direction using Van Leer (periodic)."""
    from .transport import _update_density_x_fargo3d, _compute_volumes_and_surfaces_full
    
    # Get volumes and surfaces for full field
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(grid)
    
    # Update using Van Leer (periodic in X)
    _update_density_x_fargo3d(field, vx, surf_x, cell_volume, dt)


def _compute_x_vanleer_interface_states_gpu(q, vx, grid, dt):
    """Compute exact FARGO3D VanLeerX_b interface states on the full X mesh."""
    from .transport import _compute_zone_sizes_full

    zone_size_x, _, _ = _compute_zone_sizes_full(grid)
    zone_size_x = zone_size_x.to(device=q.device, dtype=q.dtype)

    q_im1 = torch.roll(q, 1, dims=0)
    q_ip1 = torch.roll(q, -1, dims=0)
    zone_size_x_ip1 = torch.roll(zone_size_x, -1, dims=0)

    dqm = (q - q_im1) / (zone_size_x + 1e-30)
    dqp = (q_ip1 - q) / (zone_size_x_ip1 + 1e-30)
    slope = torch.where(
        (dqp * dqm) > 0.0,
        2.0 * dqp * dqm / (dqm + dqp + 1e-30),
        torch.zeros_like(q),
    )

    slope_im1 = torch.roll(slope, 1, dims=0)
    zone_size_x_im1 = torch.roll(zone_size_x, 1, dims=0)

    q_pos = q_im1 + 0.5 * (zone_size_x_im1 - vx * dt) * slope_im1
    q_neg = q - 0.5 * (zone_size_x + vx * dt) * slope
    qs = torch.where(vx > 0.0, q_pos, q_neg)

    xim = 1 if getattr(grid, 'nghx', 0) > 0 else 0
    if xim > 0:
        qs = qs.clone()
        qs[:xim, :, :] = 0.0

    return qs


def _transport_field_x_quantity_vanleer_gpu(field, rho_old, dens_star, vx, grid, dt):
    """Apply exact FARGO3D TransportX(Q!=Density) using VanLeerX on Q/rho."""
    from .transport import _compute_volumes_and_surfaces_full

    cell_volume, surf_x, _, _ = _compute_volumes_and_surfaces_full(grid)
    div_rho = field / (rho_old + 1e-30)
    qs = _compute_x_vanleer_interface_states_gpu(div_rho, vx, grid, dt)
    qs_ip1 = torch.roll(qs, -1, dims=0)
    dens_star_ip1 = torch.roll(dens_star, -1, dims=0)
    vx_ip1 = torch.roll(vx, -1, dims=0)

    field += (vx * qs * dens_star - vx_ip1 * qs_ip1 * dens_star_ip1) * surf_x * dt / (cell_volume + 1e-30)


def _compute_x_ppa_interface_states_gpu(q, vx, grid, dt):
    """Compute FARGO3D VanLeerX_PPA interface states on the full X mesh."""
    from .transport import _compute_zone_sizes_full

    zone_size_x, _, _ = _compute_zone_sizes_full(grid)
    zone_size_x = zone_size_x.to(device=q.device, dtype=q.dtype)

    q_im1 = torch.roll(q, 1, dims=0)
    q_ip1 = torch.roll(q, -1, dims=0)

    dqm = q - q_im1
    dqp = q_ip1 - q
    slope_raw = 0.5 * (q_ip1 - q_im1)
    work = torch.min(torch.abs(slope_raw), 2.0 * torch.abs(dqm))
    work = torch.min(work, 2.0 * torch.abs(dqp))
    slope = torch.where(
        dqp * dqm > 0.0,
        torch.where(slope_raw < 0.0, -work, work),
        torch.zeros_like(q),
    )

    slope_ip1 = torch.roll(slope, -1, dims=0)
    temp = q + 0.5 * (q_ip1 - q) - (slope_ip1 - slope) / 6.0
    qR = temp
    qL = torch.roll(temp, 1, dims=0)

    extremum = (qR - q) * (q - qL) < 0.0
    qL = torch.where(extremum, q, qL)
    qR = torch.where(extremum, q, qR)

    diff = qR - qL
    cord = q - 0.5 * (qL + qR)
    cond1 = 6.0 * diff * cord > diff * diff
    cond2 = -diff * diff > 6.0 * diff * cord
    qL_new = torch.where(cond1, 3.0 * q - 2.0 * qR, qL)
    qR = torch.where(cond2, 3.0 * q - 2.0 * qL_new, qR)
    qL = qL_new

    q_im1 = torch.roll(q, 1, dims=0)
    qR_im1 = torch.roll(qR, 1, dims=0)
    qL_im1 = torch.roll(qL, 1, dims=0)
    ksi = torch.abs(vx) * dt / (zone_size_x + 1e-30)

    qs_pos = qR_im1 + ksi * (q_im1 - qR_im1)
    qs_pos = qs_pos + ksi * (1.0 - ksi) * (2.0 * q_im1 - qR_im1 - qL_im1)
    qs_neg = qL + ksi * (q - qL)
    qs_neg = qs_neg + ksi * (1.0 - ksi) * (2.0 * q - qR - qL)

    return torch.where(vx > 0.0, qs_pos, qs_neg)


def _update_density_x_exact_gpu(rho, dens_star, vx, grid, dt):
    """Apply FARGO3D UpdateDensityX with precomputed interface density."""
    from .transport import _compute_volumes_and_surfaces_full

    cell_volume, surf_x, _, _ = _compute_volumes_and_surfaces_full(grid)
    dens_star_ip1 = torch.roll(dens_star, -1, dims=0)
    vx_ip1 = torch.roll(vx, -1, dims=0)

    rho += (vx * dens_star - vx_ip1 * dens_star_ip1) * surf_x * dt / (cell_volume + 1e-30)


def _transport_field_x_quantity_ppa_gpu(field, rho_old, dens_star, vx, grid, dt):
    """Apply FARGO3D TransportX(Q!=Density) using VanLeerX_PPA on Q/rho."""
    from .transport import _compute_volumes_and_surfaces_full

    cell_volume, surf_x, _, _ = _compute_volumes_and_surfaces_full(grid)
    div_rho = field / (rho_old + 1e-30)
    qs = _compute_x_ppa_interface_states_gpu(div_rho, vx, grid, dt)
    qs_ip1 = torch.roll(qs, -1, dims=0)
    dens_star_ip1 = torch.roll(dens_star, -1, dims=0)
    vx_ip1 = torch.roll(vx, -1, dims=0)

    field += (vx * qs * dens_star - vx_ip1 * qs_ip1 * dens_star_ip1) * surf_x * dt / (cell_volume + 1e-30)


def transport_x_momentum_ppa(fluid: 'Fluid', grid: 'Grid', dt: float, vx_adv=None, isothermal: bool = True):
    """Transport the fixed FARGO residual pass with FARGO3D's PPA X operator."""
    if vx_adv is None:
        vx_adv = fluid.vx_temp.data

    rho = fluid.density.data

    if HAS_TORCH:
        rho_t = _as_torch_transport_field(rho)
        vx_t = _as_torch_transport_field(vx_adv)
        _transport_x_momentum_exact(fluid, grid, dt, rho_t, vx_t, isothermal=isothermal, use_ppa=True)
    else:
        dx = grid.dx[0] if hasattr(grid, 'dx') else 2 * np.pi / grid.nx
        _transport_field_x_cpu(fluid.density.data, vx_adv, dx, dt)
        fluid.density.data = np.maximum(fluid.density.data, 1e-11)
        _transport_field_x_cpu(fluid.mpx.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmx.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mpy.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmy.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mpz.data, vx_adv, dx, dt)
        _transport_field_x_cpu(fluid.mmz.data, vx_adv, dx, dt)
        if fluid.energy is not None and not isothermal:
            _transport_field_x_cpu(fluid.energy.data, vx_adv, dx, dt)


def _transport_field_x_cpu(field, vx, dx, dt):
    """Simple upwind transport for CPU (periodic in X)."""
    nx, ny, nz = field.shape
    field_new = field.copy()
    
    for i in range(nx):
        ip1 = (i + 1) % nx
        im1 = (i - 1) % nx
        
        for j in range(ny):
            for k in range(nz):
                # Right flux
                if vx[i, j, k] > 0:
                    flux_right = vx[i, j, k] * field[i, j, k]
                else:
                    flux_right = vx[i, j, k] * field[ip1, j, k]
                
                # Left flux
                vx_im1 = vx[im1, j, k]
                if vx_im1 > 0:
                    flux_left = vx_im1 * field[im1, j, k]
                else:
                    flux_left = vx_im1 * field[i, j, k]
                
                field_new[i, j, k] = field[i, j, k] - dt * (flux_right - flux_left) / dx
    
    field[:] = field_new


class Transport:
    """
    Transport class using staggered momentum approach.
    
    This follows FARGO3D exactly:
    1. Compute momenta BEFORE transport
    2. Transport density and each momentum field
    3. Reconstruct velocities AFTER all transport
    """
    
    def __init__(self, grid: 'Grid', params):
        self.grid = grid
        self.params = params
        self.omega_frame = params.get("OMEGAFRAME", 0.0)
    
    def __call__(self, fluid: 'Fluid', dt: float, isothermal: bool = True):
        """
        Perform Z and Y transport.
        
        This is called BEFORE FARGO X transport.
        """
        from .momenta import compute_all_momenta
        
        # Step 1: Compute momenta from velocities
        # This populates mmx, mpx, mmy, mpy, mmz, mpz
        compute_all_momenta(fluid, self.grid, self.omega_frame)
        
        # Step 2: Z transport (if NZ > 1)
        if self.grid.nz > 1:
            transport_z_momentum(fluid, self.grid, dt, isothermal=isothermal)
        
        # Step 3: Y transport (if NY > 1)
        if self.grid.ny > 1:
            transport_y_momentum(fluid, self.grid, dt, isothermal=isothermal)
    
    def transport_x_only(self, fluid: 'Fluid', dt: float, isothermal: bool = True):
        """
        Perform X transport with residual velocity (FARGO).
        
        This is called AFTER fargo_step computes the residual.
        """
        # FARGO3D transport.c performs two X-advection passes in FARGO mode:
        # first with the variable residual velocity stored in Vx, then with the
        # fixed/fractional residual stored in Vx_temp using VanLeerX_PPA.
        transport_x_momentum(fluid, self.grid, dt, vx_adv=fluid.vx.data, isothermal=isothermal)
        transport_x_momentum_ppa(fluid, self.grid, dt, vx_adv=fluid.vx_temp.data, isothermal=isothermal)
