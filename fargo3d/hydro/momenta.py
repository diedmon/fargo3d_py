"""
Momentum computation and velocity reconstruction for FARGO3D Python.

Translated from: momenta_x.c, momenta_y.c, momenta_z.c,
                 newvel_x.c, newvel_y.c, newvel_z.c

This module implements FARGO3D's staggered momentum system:
- Mmx/Mpx: X-direction momentum at cell interfaces
- Mmy/Mpy: Y-direction momentum at cell interfaces  
- Mmz/Mpz: Z-direction momentum at cell interfaces

The momentum fields are used for conservative transport, and velocities
are reconstructed using volume-weighted averages after transport.
"""

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def compute_momenta_x(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Compute X-direction staggered momentum fields.
    
    Translated from FARGO3D momenta_x.c
    
    Mmx stores momentum at cell i (left interface)
    Mpx stores momentum at cell i+1 (right interface)
    
    Both use the SAME density at cell i.
    
    In spherical coordinates:
    Mmx = (vx[i] + rcyl*OMEGAFRAME) * rcyl * rho[i]
    Mpx = (vx[i+1] + rcyl*OMEGAFRAME) * rcyl * rho[i]
    
    Args:
        fluid: Fluid object with vx_temp and density fields
        grid: Grid object
        omega_frame: Frame rotation rate
    """
    vx = fluid.vx_temp.data
    rho = fluid.density.data
    
    nx, ny, nz = vx.shape
    device = vx.device if HAS_TORCH and isinstance(vx, torch.Tensor) else None
    dtype = vx.dtype if HAS_TORCH and isinstance(vx, torch.Tensor) else np.float64
    
    # Get coordinate arrays
    nghx = getattr(grid, 'nghx', 0)
    nghy = getattr(grid, 'nghy', 3)
    nghz = getattr(grid, 'nghz', 3)
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # GPU implementation
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
        zmed = torch.tensor(grid.zmed, device=device, dtype=dtype)
        
        # Build 3D coordinate arrays
        ymed_3d = ymed.view(1, -1, 1).expand(nx, ny, nz)
        zmed_3d = zmed.view(1, 1, -1).expand(nx, ny, nz)
        
        if grid.coordsys.name == "SPHERICAL":
            rcyl = ymed_3d * torch.sin(zmed_3d)
            # Mmx = (vx[i] + rcyl*OMEGAFRAME) * rcyl * rho[i]
            if nghx > 0:
                fluid.mmx.data[:-1] = (vx[:-1] + rcyl[:-1] * omega_frame) * rcyl[:-1] * rho[:-1]
            else:
                fluid.mmx.data = (vx + rcyl * omega_frame) * rcyl * rho
            if nghx > 0:
                fluid.mpx.data[:-1] = (vx[1:] + rcyl[:-1] * omega_frame) * rcyl[:-1] * rho[:-1]
            else:
                vx_xp = torch.roll(vx, -1, dims=0)
                fluid.mpx.data = (vx_xp + rcyl * omega_frame) * rcyl * rho
            
        elif grid.coordsys.name == "CYLINDRICAL":
            if nghx > 0:
                fluid.mmx.data[:-1] = (vx[:-1] + ymed_3d[:-1] * omega_frame) * ymed_3d[:-1] * rho[:-1]
            else:
                fluid.mmx.data = (vx + ymed_3d * omega_frame) * ymed_3d * rho
            if nghx > 0:
                fluid.mpx.data[:-1] = (vx[1:] + ymed_3d[:-1] * omega_frame) * ymed_3d[:-1] * rho[:-1]
            else:
                vx_xp = torch.roll(vx, -1, dims=0)
                fluid.mpx.data = (vx_xp + ymed_3d * omega_frame) * ymed_3d * rho
            
        else:  # CARTESIAN
            if nghx > 0:
                fluid.mmx.data[:-1] = vx[:-1] * rho[:-1]
            else:
                fluid.mmx.data = vx * rho
            if nghx > 0:
                fluid.mpx.data[:-1] = vx[1:] * rho[:-1]
            else:
                vx_xp = torch.roll(vx, -1, dims=0)
                fluid.mpx.data = vx_xp * rho
    else:
        # CPU implementation
        ymed = grid.ymed
        zmed = grid.zmed
        size_x = nx - 1 if nghx > 0 else nx
        
        if grid.coordsys.name == "SPHERICAL":
            for k in range(nz):
                for j in range(ny):
                    r = ymed[j]
                    sin_theta = np.sin(zmed[k])
                    rcyl = r * sin_theta
                    
                    for i in range(size_x):
                        ip1 = i + 1 if nghx > 0 else (i + 1) % nx
                        
                        fluid.mmx.data[i, j, k] = (vx[i, j, k] + rcyl * omega_frame) * rcyl * rho[i, j, k]
                        fluid.mpx.data[i, j, k] = (vx[ip1, j, k] + rcyl * omega_frame) * rcyl * rho[i, j, k]
                        
        elif grid.coordsys.name == "CYLINDRICAL":
            for j in range(ny):
                r = ymed[j]
                for i in range(size_x):
                    ip1 = i + 1 if nghx > 0 else (i + 1) % nx
                    for k in range(nz):
                        fluid.mmx.data[i, j, k] = (vx[i, j, k] + r * omega_frame) * r * rho[i, j, k]
                        fluid.mpx.data[i, j, k] = (vx[ip1, j, k] + r * omega_frame) * r * rho[i, j, k]
        else:
            # CARTESIAN
            for i in range(size_x):
                ip1 = i + 1 if nghx > 0 else (i + 1) % nx
                for j in range(ny):
                    for k in range(nz):
                        fluid.mmx.data[i, j, k] = vx[i, j, k] * rho[i, j, k]
                        fluid.mpx.data[i, j, k] = vx[ip1, j, k] * rho[i, j, k]


def compute_momenta_y(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Compute Y-direction staggered momentum fields.
    
    Translated from FARGO3D momenta_y.c
    
    Mmy stores momentum at cell j (inner interface)
    Mpy stores momentum at cell j+1 (outer interface)
    
    Both use the SAME density at cell j.
    
    Args:
        fluid: Fluid object with vy_temp and density fields
        grid: Grid object
        omega_frame: Frame rotation rate (not used for Y momentum)
    """
    vy = fluid.vy_temp.data
    rho = fluid.density.data
    
    nx, ny, nz = vy.shape
    device = vy.device if HAS_TORCH and isinstance(vy, torch.Tensor) else None
    dtype = vy.dtype if HAS_TORCH and isinstance(vy, torch.Tensor) else np.float64
    
    if HAS_TORCH and isinstance(vy, torch.Tensor):
        # GPU implementation
        # Mmy = vy[j] * rho[j]
        # Mpy = vy[j+1] * rho[j]
        fluid.mmy.data[:, :-1, :] = vy[:, :-1, :] * rho[:, :-1, :]
        fluid.mpy.data[:, :-1, :] = vy[:, 1:, :] * rho[:, :-1, :]
    else:
        # CPU implementation
        for j in range(ny - 1):
            jp1 = j + 1
            for i in range(nx):
                for k in range(nz):
                    fluid.mmy.data[i, j, k] = vy[i, j, k] * rho[i, j, k]
                    fluid.mpy.data[i, j, k] = vy[i, jp1, k] * rho[i, j, k]


def compute_momenta_z(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Compute Z-direction staggered momentum fields.
    
    Translated from FARGO3D momenta_z.c
    
    Mmz stores momentum at cell k (lower interface)
    Mpz stores momentum at cell k+1 (upper interface)
    
    Both use the SAME density at cell k.
    
    In spherical coordinates, Z-momentum includes radius:
    Mmz = vz[k] * r * rho[k]
    Mpz = vz[k+1] * r * rho[k]
    
    Args:
        fluid: Fluid object with vz_temp and density fields
        grid: Grid object
        omega_frame: Frame rotation rate (not used for Z momentum)
    """
    vz = fluid.vz_temp.data
    rho = fluid.density.data
    
    nx, ny, nz = vz.shape
    device = vz.device if HAS_TORCH and isinstance(vz, torch.Tensor) else None
    dtype = vz.dtype if HAS_TORCH and isinstance(vz, torch.Tensor) else np.float64
    
    # Get coordinate arrays
    nghy = getattr(grid, 'nghy', 3)
    
    if HAS_TORCH and isinstance(vz, torch.Tensor):
        # GPU implementation
        ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
        
        if grid.coordsys.name == "SPHERICAL":
            # Z-momentum includes r factor
            ymed_3d = ymed.view(1, -1, 1).expand(nx, ny, nz)
            fluid.mmz.data[:, :, :-1] = vz[:, :, :-1] * ymed_3d[:, :, :-1] * rho[:, :, :-1]
            fluid.mpz.data[:, :, :-1] = vz[:, :, 1:] * ymed_3d[:, :, :-1] * rho[:, :, :-1]
        else:
            # CARTESIAN and CYLINDRICAL: no r factor
            fluid.mmz.data[:, :, :-1] = vz[:, :, :-1] * rho[:, :, :-1]
            fluid.mpz.data[:, :, :-1] = vz[:, :, 1:] * rho[:, :, :-1]
    else:
        # CPU implementation
        ymed = grid.ymed
        
        if grid.coordsys.name == "SPHERICAL":
            for k in range(nz - 1):
                kp1 = k + 1
                for j in range(ny):
                    r = ymed[j]
                    for i in range(nx):
                        fluid.mmz.data[i, j, k] = vz[i, j, k] * r * rho[i, j, k]
                        fluid.mpz.data[i, j, k] = vz[i, j, kp1] * r * rho[i, j, k]
        else:
            for k in range(nz - 1):
                kp1 = k + 1
                for i in range(nx):
                    for j in range(ny):
                        fluid.mmz.data[i, j, k] = vz[i, j, k] * rho[i, j, k]
                        fluid.mpz.data[i, j, k] = vz[i, j, kp1] * rho[i, j, k]


def compute_all_momenta(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Compute all staggered momentum fields.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        omega_frame: Frame rotation rate
    """
    compute_momenta_x(fluid, grid, omega_frame)
    compute_momenta_y(fluid, grid, omega_frame)
    compute_momenta_z(fluid, grid, omega_frame)


def new_velocity_x(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Reconstruct X velocity from staggered momenta.
    
    Translated from FARGO3D newvel_x.c
    
    Uses volume-weighted average of momenta from both sides:
    vx[i] = (Mmx[i]*Vol[i] + Mpx[i-1]*Vol[i-1]) / ((rho[i]*Vol[i] + rho[i-1]*Vol[i-1]) * rcyl) - OMEGAFRAME*rcyl
    
    Args:
        fluid: Fluid object with mmx, mpx, density fields
        grid: Grid object
        omega_frame: Frame rotation rate
    """
    mmx = fluid.mmx.data
    mpx = fluid.mpx.data
    rho = fluid.density.data
    
    nx, ny, nz = rho.shape
    device = rho.device if HAS_TORCH and isinstance(rho, torch.Tensor) else None
    dtype = rho.dtype if HAS_TORCH and isinstance(rho, torch.Tensor) else np.float64
    
    # Get cell volumes
    cell_volume = _get_cell_volumes(grid, device, dtype, rho.shape)
    nghx = getattr(grid, 'nghx', 0)
    xim = 1 if nghx > 0 else 0
    
    if HAS_TORCH and isinstance(rho, torch.Tensor):
        # GPU implementation
        if nghx > 0:
            mpx_xm = torch.zeros_like(mpx)
            mpx_xm[1:] = mpx[:-1]
            rho_xm = torch.zeros_like(rho)
            rho_xm[1:] = rho[:-1]
            vol_xm = torch.zeros_like(cell_volume)
            vol_xm[1:] = cell_volume[:-1]
        else:
            mpx_xm = torch.roll(mpx, 1, dims=0)
            rho_xm = torch.roll(rho, 1, dims=0)
            vol_xm = torch.roll(cell_volume, 1, dims=0)
        
        # Volume-weighted reconstruction
        numerator = mmx * cell_volume + mpx_xm * vol_xm
        denominator = (rho * cell_volume + rho_xm * vol_xm)
        i_slice = slice(xim, nx)
        j_slice = slice(1, ny)
        k_slice = slice(1, nz)
        
        if grid.coordsys.name == "SPHERICAL":
            ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
            zmed = torch.tensor(grid.zmed, device=device, dtype=dtype)
            ymed_3d = ymed.view(1, -1, 1).expand(nx, ny, nz)
            zmed_3d = zmed.view(1, 1, -1).expand(nx, ny, nz)
            rcyl = ymed_3d * torch.sin(zmed_3d)

            fluid.vx.data[i_slice, j_slice, k_slice] = (
                numerator[i_slice, j_slice, k_slice] /
                (denominator[i_slice, j_slice, k_slice] * rcyl[i_slice, j_slice, k_slice] + 1e-30)
                - omega_frame * rcyl[i_slice, j_slice, k_slice]
            )
        elif grid.coordsys.name == "CYLINDRICAL":
            ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
            ymed_3d = ymed.view(1, -1, 1).expand(nx, ny, nz)

            fluid.vx.data[i_slice, j_slice, k_slice] = (
                numerator[i_slice, j_slice, k_slice] /
                (denominator[i_slice, j_slice, k_slice] * ymed_3d[i_slice, j_slice, k_slice] + 1e-30)
                - omega_frame * ymed_3d[i_slice, j_slice, k_slice]
            )
        else:
            fluid.vx.data[i_slice, j_slice, k_slice] = (
                numerator[i_slice, j_slice, k_slice] /
                (denominator[i_slice, j_slice, k_slice] + 1e-30)
            )
    else:
        # CPU implementation
        ymed = grid.ymed
        zmed = grid.zmed
        
        for i in range(xim, nx):
            im1 = i - 1 if nghx > 0 else (i - 1) % nx
            for j in range(1, ny):
                for k in range(1, nz):
                    vol = cell_volume[i, j, k] if hasattr(cell_volume, 'shape') else 1.0
                    vol_im1 = cell_volume[im1, j, k] if hasattr(cell_volume, 'shape') else 1.0
                    
                    numerator = mmx[i, j, k] * vol + mpx[im1, j, k] * vol_im1
                    denominator = rho[i, j, k] * vol + rho[im1, j, k] * vol_im1
                    
                    if grid.coordsys.name == "SPHERICAL":
                        r = ymed[j]
                        sin_theta = np.sin(zmed[k])
                        rcyl = r * sin_theta
                        fluid.vx.data[i, j, k] = numerator / (denominator * rcyl + 1e-30) - omega_frame * rcyl
                    elif grid.coordsys.name == "CYLINDRICAL":
                        r = ymed[j]
                        fluid.vx.data[i, j, k] = numerator / (denominator * r + 1e-30) - omega_frame * r
                    else:
                        fluid.vx.data[i, j, k] = numerator / (denominator + 1e-30)


def new_velocity_y(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Reconstruct Y velocity from staggered momenta.
    
    Translated from FARGO3D newvel_y.c
    
    Uses volume-weighted average of momenta from both sides:
    vy[j] = (Mmy[j]*Vol[j] + Mpy[j-1]*Vol[j-1]) / (rho[j]*Vol[j] + rho[j-1]*Vol[j-1])
    
    Args:
        fluid: Fluid object with mmy, mpy, density fields
        grid: Grid object
        omega_frame: Frame rotation rate (not used for Y velocity)
    """
    mmy = fluid.mmy.data
    mpy = fluid.mpy.data
    rho = fluid.density.data
    
    nx, ny, nz = rho.shape
    device = rho.device if HAS_TORCH and isinstance(rho, torch.Tensor) else None
    dtype = rho.dtype if HAS_TORCH and isinstance(rho, torch.Tensor) else np.float64
    
    # Get cell volumes
    cell_volume = _get_cell_volumes(grid, device, dtype, rho.shape)
    nghx = getattr(grid, 'nghx', 0)
    xim = 1 if nghx > 0 else 0
    
    if HAS_TORCH and isinstance(rho, torch.Tensor):
        # GPU implementation
        # Get momentum from inner neighbor
        mpy_ym = torch.zeros_like(mpy)
        mpy_ym[:, 1:, :] = mpy[:, :-1, :]
        mpy_ym[:, 0, :] = mpy[:, 0, :]
        
        # Get density from inner neighbor
        rho_ym = torch.zeros_like(rho)
        rho_ym[:, 1:, :] = rho[:, :-1, :]
        rho_ym[:, 0, :] = rho[:, 0, :]
        
        # Get volume from inner neighbor
        vol_ym = torch.zeros_like(cell_volume)
        vol_ym[:, 1:, :] = cell_volume[:, :-1, :]
        vol_ym[:, 0, :] = cell_volume[:, 0, :]
        
        # Volume-weighted reconstruction
        numerator = mmy * cell_volume + mpy_ym * vol_ym
        denominator = rho * cell_volume + rho_ym * vol_ym
        i_slice = slice(xim, nx)
        j_slice = slice(1, ny)
        k_slice = slice(1, nz)

        fluid.vy.data[i_slice, j_slice, k_slice] = (
            numerator[i_slice, j_slice, k_slice] /
            (denominator[i_slice, j_slice, k_slice] + 1e-30)
        )
    else:
        # CPU implementation
        for j in range(1, ny):
            jm1 = max(j - 1, 0)
            for i in range(xim, nx):
                for k in range(1, nz):
                    vol = cell_volume[i, j, k] if hasattr(cell_volume, 'shape') else 1.0
                    vol_jm1 = cell_volume[i, jm1, k] if hasattr(cell_volume, 'shape') else 1.0
                    
                    numerator = mmy[i, j, k] * vol + mpy[i, jm1, k] * vol_jm1
                    denominator = rho[i, j, k] * vol + rho[i, jm1, k] * vol_jm1
                    
                    fluid.vy.data[i, j, k] = numerator / (denominator + 1e-30)


def new_velocity_z(fluid: 'Fluid', grid: 'Grid', omega_frame: float = 0.0):
    """
    Reconstruct Z velocity from staggered momenta.
    
    Translated from FARGO3D newvel_z.c
    
    Uses volume-weighted average of momenta from both sides:
    vz[k] = (Mmz[k]*Vol[k] + Mpz[k-1]*Vol[k-1]) / (rho[k]*Vol[k] + rho[k-1]*Vol[k-1]) / r (spherical)
    
    Args:
        fluid: Fluid object with mmz, mpz, density fields
        grid: Grid object
        omega_frame: Frame rotation rate (not used for Z velocity)
    """
    mmz = fluid.mmz.data
    mpz = fluid.mpz.data
    rho = fluid.density.data
    
    nx, ny, nz = rho.shape
    device = rho.device if HAS_TORCH and isinstance(rho, torch.Tensor) else None
    dtype = rho.dtype if HAS_TORCH and isinstance(rho, torch.Tensor) else np.float64
    
    # Get cell volumes
    cell_volume = _get_cell_volumes(grid, device, dtype, rho.shape)
    nghx = getattr(grid, 'nghx', 0)
    xim = 1 if nghx > 0 else 0
    
    if HAS_TORCH and isinstance(rho, torch.Tensor):
        # GPU implementation
        # Get momentum from lower neighbor
        mpz_zm = torch.zeros_like(mpz)
        mpz_zm[:, :, 1:] = mpz[:, :, :-1]
        mpz_zm[:, :, 0] = mpz[:, :, 0]
        
        # Get density from lower neighbor
        rho_zm = torch.zeros_like(rho)
        rho_zm[:, :, 1:] = rho[:, :, :-1]
        rho_zm[:, :, 0] = rho[:, :, 0]
        
        # Get volume from lower neighbor
        vol_zm = torch.zeros_like(cell_volume)
        vol_zm[:, :, 1:] = cell_volume[:, :, :-1]
        vol_zm[:, :, 0] = cell_volume[:, :, 0]
        
        # Volume-weighted reconstruction
        numerator = mmz * cell_volume + mpz_zm * vol_zm
        denominator = rho * cell_volume + rho_zm * vol_zm
        i_slice = slice(xim, nx)
        j_slice = slice(1, ny)
        k_slice = slice(1, nz)
        
        if grid.coordsys.name == "SPHERICAL":
            ymed = torch.tensor(grid.ymed, device=device, dtype=dtype)
            ymed_3d = ymed.view(1, -1, 1).expand(nx, ny, nz)
            fluid.vz.data[i_slice, j_slice, k_slice] = (
                numerator[i_slice, j_slice, k_slice] /
                (denominator[i_slice, j_slice, k_slice] * ymed_3d[i_slice, j_slice, k_slice] + 1e-30)
            )
        else:
            fluid.vz.data[i_slice, j_slice, k_slice] = (
                numerator[i_slice, j_slice, k_slice] /
                (denominator[i_slice, j_slice, k_slice] + 1e-30)
            )
    else:
        # CPU implementation
        ymed = grid.ymed
        
        for k in range(1, nz):
            km1 = max(k - 1, 0)
            for i in range(xim, nx):
                for j in range(1, ny):
                    vol = cell_volume[i, j, k] if hasattr(cell_volume, 'shape') else 1.0
                    vol_km1 = cell_volume[i, j, km1] if hasattr(cell_volume, 'shape') else 1.0
                    
                    numerator = mmz[i, j, k] * vol + mpz[i, j, km1] * vol_km1
                    denominator = rho[i, j, k] * vol + rho[i, j, km1] * vol_km1
                    
                    if grid.coordsys.name == "SPHERICAL":
                        r = ymed[j]
                        fluid.vz.data[i, j, k] = numerator / (denominator * r + 1e-30)
                    else:
                        fluid.vz.data[i, j, k] = numerator / (denominator + 1e-30)


def _get_cell_volumes(grid: 'Grid', device, dtype, shape=None):
    """
    Compute cell volumes for the grid including ghost cells.
    
    In spherical coordinates:
    Vol = r^2 * sin(theta) * dr * dtheta * dphi
    
    For simplicity, we use normalized volumes (relative to base volume).
    The important thing is the RATIO of volumes, not absolute values.
    
    Returns volumes for the FULL field including ghost cells.
    """
    if shape is None:
        nx_tot = len(grid.dx)
        ny_tot = len(grid.dy)
        nz_tot = len(grid.dz)
    else:
        nx_tot, ny_tot, nz_tot = shape

    nghx = getattr(grid, 'nghx', 0)
    nghy = getattr(grid, 'nghy', 0)
    nghz = getattr(grid, 'nghz', 0)

    def _select_faces(face, ncell, nghost):
        if len(face) == ncell + 1:
            return face
        if ncell == getattr(grid, 'nx', -1) and len(face) >= nghost + ncell + 1:
            return face[nghost:nghost + ncell + 1]
        if ncell == getattr(grid, 'ny', -1) and len(face) >= nghost + ncell + 1:
            return face[nghost:nghost + ncell + 1]
        if ncell == getattr(grid, 'nz', -1) and len(face) >= nghost + ncell + 1:
            return face[nghost:nghost + ncell + 1]
        raise ValueError(f"Cannot match face array of length {len(face)} to {ncell} cells")

    x_faces = _select_faces(grid.xmin, nx_tot, nghx)
    y_faces = _select_faces(grid.ymin, ny_tot, nghy)
    z_faces = _select_faces(grid.zmin, nz_tot, nghz)

    if HAS_TORCH and device is not None:
        x_faces_t = torch.as_tensor(x_faces, device=device, dtype=dtype)
        y_faces_t = torch.as_tensor(y_faces, device=device, dtype=dtype)
        z_faces_t = torch.as_tensor(z_faces, device=device, dtype=dtype)

        dx = (x_faces_t[1:] - x_faces_t[:-1]).view(nx_tot, 1, 1)

        if grid.coordsys.name == "SPHERICAL":
            shell = ((y_faces_t[1:] ** 3 - y_faces_t[:-1] ** 3) / 3.0).view(1, ny_tot, 1)
            polar = (torch.cos(z_faces_t[:-1]) - torch.cos(z_faces_t[1:])).view(1, 1, nz_tot)
            return dx * shell * polar
        if grid.coordsys.name == "CYLINDRICAL":
            annulus = (0.5 * (y_faces_t[1:] ** 2 - y_faces_t[:-1] ** 2)).view(1, ny_tot, 1)
            dz = (z_faces_t[1:] - z_faces_t[:-1]).view(1, 1, nz_tot)
            return dx * annulus * dz

        dy = (y_faces_t[1:] - y_faces_t[:-1]).view(1, ny_tot, 1)
        dz = (z_faces_t[1:] - z_faces_t[:-1]).view(1, 1, nz_tot)
        return dx * dy * dz

    x_faces_np = np.asarray(x_faces, dtype=np.float64)
    y_faces_np = np.asarray(y_faces, dtype=np.float64)
    z_faces_np = np.asarray(z_faces, dtype=np.float64)

    dx = (x_faces_np[1:] - x_faces_np[:-1]).reshape(nx_tot, 1, 1)

    if grid.coordsys.name == "SPHERICAL":
        shell = ((y_faces_np[1:] ** 3 - y_faces_np[:-1] ** 3) / 3.0).reshape(1, ny_tot, 1)
        polar = (np.cos(z_faces_np[:-1]) - np.cos(z_faces_np[1:])).reshape(1, 1, nz_tot)
        return dx * shell * polar
    if grid.coordsys.name == "CYLINDRICAL":
        annulus = (0.5 * (y_faces_np[1:] ** 2 - y_faces_np[:-1] ** 2)).reshape(1, ny_tot, 1)
        dz = (z_faces_np[1:] - z_faces_np[:-1]).reshape(1, 1, nz_tot)
        return dx * annulus * dz

    dy = (y_faces_np[1:] - y_faces_np[:-1]).reshape(1, ny_tot, 1)
    dz = (z_faces_np[1:] - z_faces_np[:-1]).reshape(1, 1, nz_tot)
    return dx * dy * dz
