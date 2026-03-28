"""
GPU utilities module for FARGO3D Python.

This module provides GPU-accelerated operations using PyTorch.
All Numba JIT kernels are replaced with PyTorch CUDA operations.
"""

import numpy as np
from typing import Optional

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        GPU_AVAILABLE = True
    else:
        DEVICE = torch.device('cpu')
        GPU_AVAILABLE = False
except ImportError:
    HAS_TORCH = False
    DEVICE = None
    GPU_AVAILABLE = False


def to_gpu(array: np.ndarray) -> 'torch.Tensor':
    """
    Convert numpy array to GPU tensor.
    
    Args:
        array: NumPy array
    
    Returns:
        PyTorch tensor on GPU (if available) or CPU
    """
    if HAS_TORCH:
        return torch.from_numpy(array).to(DEVICE)
    return array


def to_cpu(tensor: 'torch.Tensor') -> np.ndarray:
    """
    Convert GPU tensor to numpy array.
    
    Args:
        tensor: PyTorch tensor
    
    Returns:
        NumPy array
    """
    if HAS_TORCH and isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


def ensure_tensor(data):
    """
    Ensure data is a PyTorch tensor on the correct device.
    
    Args:
        data: NumPy array or PyTorch tensor
    
    Returns:
        PyTorch tensor on GPU (if available) or CPU
    """
    if HAS_TORCH:
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data).to(DEVICE)
        elif isinstance(data, torch.Tensor):
            return data.to(DEVICE)
    return data


def ensure_numpy(data):
    """
    Ensure data is a NumPy array.
    
    Args:
        data: NumPy array or PyTorch tensor
    
    Returns:
        NumPy array
    """
    if HAS_TORCH and isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return data


# GPU-accelerated operations

def gpu_sum(array) -> float:
    """Compute sum on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return array.sum().item()
    return np.sum(array)


def gpu_max(array) -> float:
    """Compute max on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return array.max().item()
    return np.max(array)


def gpu_min(array) -> float:
    """Compute min on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return array.min().item()
    return np.min(array)


def gpu_mean(array) -> float:
    """Compute mean on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return array.mean().item()
    return np.mean(array)


def gpu_abs(array):
    """Compute absolute value on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.abs(array)
    return np.abs(array)


def gpu_sqrt(array):
    """Compute square root on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.sqrt(array)
    return np.sqrt(array)


def gpu_pow(array, exponent):
    """Compute power on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.pow(array, exponent)
    return np.power(array, exponent)


def gpu_roll(array, shift, axis=None):
    """Roll array along axis on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.roll(array, shift, dims=axis)
    return np.roll(array, shift, axis=axis)


def gpu_zeros_like(array):
    """Create zeros like array on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.zeros_like(array)
    return np.zeros_like(array)


def gpu_ones_like(array):
    """Create ones like array on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return torch.ones_like(array)
    return np.ones_like(array)


def gpu_copy(array):
    """Create a copy on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        return array.clone()
    return array.copy()


def gpu_fill(array, value):
    """Fill array with value on GPU."""
    if HAS_TORCH and isinstance(array, torch.Tensor):
        array.fill_(value)
    else:
        array.fill(value)


# GPU kernel operations (replacing Numba JIT)

def gpu_compute_mean_x(field):
    """
    Compute mean in X direction on GPU.
    
    Replaces: @jit compute_mean_x_kernel
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        return torch.mean(field, dim=0)
    return np.mean(field, axis=0)


def gpu_compute_weighted_mean_x(field, weight):
    """
    Compute weighted mean in X direction on GPU.
    
    Replaces: @jit compute_weighted_mean_x_kernel
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        numerator = torch.sum(weight * field, dim=0)
        denominator = torch.sum(weight, dim=0) + 1e-30
        return numerator / denominator
    numerator = np.sum(weight * field, axis=0)
    denominator = np.sum(weight, axis=0) + 1e-30
    return numerator / denominator


def gpu_advect_shift(field, nshift, nx, ny, nz):
    """
    Shift advection on GPU.
    
    Replaces: @jit advect_shift_kernel
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        field_new = field.clone()
        for j in range(ny):
            for k in range(nz):
                shift = int(nshift[j, k].item())
                if shift != 0:
                    field_new[:, j, k] = torch.roll(field[:, j, k], -shift)
        field.copy_(field_new)
    else:
        field_new = field.copy()
        for j in range(ny):
            for k in range(nz):
                shift = int(nshift[j, k])
                if shift != 0:
                    field_new[:, j, k] = np.roll(field[:, j, k], -shift)
        np.copyto(field, field_new)


def gpu_fill_ghosts_x(field, nx, ny, nz, nghx):
    """
    Fill X ghost cells on GPU.
    
    Replaces: @jit fill_ghosts_x_kernel
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        # Left ghost cells
        for i in range(nghx):
            i_src = nx - 2 * nghx + i
            field[i, :, :] = field[i_src, :, :].clone()
        # Right ghost cells
        for i in range(nx - nghx, nx):
            i_src = i - (nx - 2 * nghx)
            field[i, :, :] = field[i_src, :, :].clone()
    else:
        for i in range(nghx):
            i_src = nx - 2 * nghx + i
            field[i, :, :] = field[i_src, :, :]
        for i in range(nx - nghx, nx):
            i_src = i - (nx - 2 * nghx)
            field[i, :, :] = field[i_src, :, :]


def gpu_fill_ghosts_y(field, nx, ny, nz, nghy):
    """
    Fill Y ghost cells on GPU.
    
    Replaces: @jit fill_ghosts_y_kernel
    """
    if HAS_TORCH and isinstance(field, torch.Tensor):
        # Inner boundary
        for j in range(nghy):
            field[:, j, :] = field[:, nghy, :].clone()
        # Outer boundary
        for j in range(ny - nghy, ny):
            field[:, j, :] = field[:, ny - nghy - 1, :].clone()
    else:
        for j in range(nghy):
            field[:, j, :] = field[:, nghy, :]
        for j in range(ny - nghy, ny):
            field[:, j, :] = field[:, ny - nghy - 1, :]


def gpu_compute_cfl(vx, vy, vz, cs, dx, dy, dz, cfl_factor):
    """
    Compute CFL time step on GPU.
    
    Replaces: @jit cfl_condition_kernel
    """
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        speed_x = torch.abs(vx) + cs
        speed_y = torch.abs(vy) + cs
        speed_z = torch.abs(vz) + cs
        
        dt_x = torch.min(dx / (speed_x + 1e-30))
        dt_y = torch.min(dy / (speed_y + 1e-30))
        dt_z = torch.min(dz / (speed_z + 1e-30))
        
        dt = min(dt_x.item(), dt_y.item(), dt_z.item())
        return cfl_factor * dt
    else:
        speed_x = np.abs(vx) + cs
        speed_y = np.abs(vy) + cs
        speed_z = np.abs(vz) + cs
        
        dt_x = np.min(dx / (speed_x + 1e-30))
        dt_y = np.min(dy / (speed_y + 1e-30))
        dt_z = np.min(dz / (speed_z + 1e-30))
        
        dt = min(dt_x, dt_y, dt_z)
        return cfl_factor * dt


def gpu_compute_momentum(density, vx, vy, vz, volume, nx, ny, nz):
    """
    Compute momentum on GPU.
    
    Replaces: @jit compute_momentum_kernel
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        mom_x = torch.sum(density * vx * volume).item()
        mom_y = torch.sum(density * vy * volume).item()
        mom_z = torch.sum(density * vz * volume).item()
        return (mom_x, mom_y, mom_z)
    else:
        mom_x = np.sum(density * vx * volume)
        mom_y = np.sum(density * vy * volume)
        mom_z = np.sum(density * vz * volume)
        return (mom_x, mom_y, mom_z)


def gpu_compute_total_mass(density, volume, nx, ny, nz):
    """
    Compute total mass on GPU.
    
    Replaces: @jit compute_total_mass_kernel
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        return torch.sum(density * volume).item()
    return np.sum(density * volume)


def gpu_compute_emf(vx, vy, vz, bx, by, bz, emfx, emfy, emfz, nx, ny, nz):
    """
    Compute EMF on GPU.
    
    Replaces: @jit compute_emf_kernel
    """
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # EMFx at (i, j+0.5, k+0.5)
        for i in range(nx):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    vy_edge = 0.5 * (vy[i, j % ny, k % nz] + vy[(i + 1) % nx, j % ny, k % nz])
                    vz_edge = 0.5 * (vz[i, j % ny, k % nz] + vz[i, j % ny, (k + 1) % nz])
                    by_edge = 0.5 * (by[i, j, k % nz] + by[i, j, (k + 1) % nz])
                    bz_edge = 0.5 * (bz[i, j % ny, k] + bz[i, (j + 1) % (ny + 1), k])
                    emfx[i, j, k] = vy_edge * bz_edge - vz_edge * by_edge
        
        # EMFy at (i+0.5, j, k+0.5)
        for i in range(nx + 1):
            for j in range(ny):
                for k in range(nz + 1):
                    vx_edge = 0.5 * (vx[i % nx, j, k % nz] + vx[i % nx, (j + 1) % ny, k % nz])
                    vz_edge = 0.5 * (vz[i % nx, j, k % nz] + vz[i % nx, j, (k + 1) % nz])
                    bx_edge = 0.5 * (bx[i, j, k % nz] + bx[i, j, (k + 1) % nz])
                    bz_edge = 0.5 * (bz[i % nx, j, k] + bz[(i + 1) % (nx + 1), j, k])
                    emfy[i, j, k] = vz_edge * bx_edge - vx_edge * bz_edge
        
        # EMFz at (i+0.5, j+0.5, k)
        for i in range(nx + 1):
            for j in range(ny + 1):
                for k in range(nz):
                    vx_edge = 0.5 * (vx[i % nx, j % ny, k] + vx[i % nx, (j + 1) % ny, k])
                    vy_edge = 0.5 * (vy[i % nx, j % ny, k] + vy[(i + 1) % nx, j % ny, k])
                    bx_edge = 0.5 * (bx[i, j % ny, k] + bx[i, (j + 1) % (ny + 1), k])
                    by_edge = 0.5 * (by[i % nx, j, k] + by[(i + 1) % (nx + 1), j, k])
                    emfz[i, j, k] = vx_edge * by_edge - vy_edge * bx_edge
    else:
        # NumPy fallback
        for i in range(nx):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    vy_edge = 0.5 * (vy[i, j % ny, k % nz] + vy[(i + 1) % nx, j % ny, k % nz])
                    vz_edge = 0.5 * (vz[i, j % ny, k % nz] + vz[i, j % ny, (k + 1) % nz])
                    by_edge = 0.5 * (by[i, j, k % nz] + by[i, j, (k + 1) % nz])
                    bz_edge = 0.5 * (bz[i, j % ny, k] + bz[i, (j + 1) % (ny + 1), k])
                    emfx[i, j, k] = vy_edge * bz_edge - vz_edge * by_edge


def gpu_compute_current(bx, by, bz, jx, jy, jz, dx, dy, dz, nx, ny, nz):
    """
    Compute current density on GPU.
    
    Replaces: @jit compute_current_kernel
    """
    if HAS_TORCH and isinstance(bx, torch.Tensor):
        # Jx
        for i in range(nx):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    dbz_dy = (bz[i, min(j + 1, ny), k % (nz + 1)] - bz[i, j, k % (nz + 1)]) / dy[j % ny]
                    dby_dz = (by[i, j % (ny + 1), min(k + 1, nz)] - by[i, j % (ny + 1), k]) / dz[k % nz]
                    jx[i, j, k] = dbz_dy - dby_dz
        
        # Jy
        for i in range(nx + 1):
            for j in range(ny):
                for k in range(nz + 1):
                    dbx_dz = (bx[i % (nx + 1), j, min(k + 1, nz)] - bx[i % (nx + 1), j, k]) / dz[k % nz]
                    dbz_dx = (bz[min(i + 1, nx), j, k % (nz + 1)] - bz[i, j, k % (nz + 1)]) / dx[i % nx]
                    jy[i, j, k] = dbx_dz - dbz_dx
        
        # Jz
        for i in range(nx + 1):
            for j in range(ny + 1):
                for k in range(nz):
                    dby_dx = (by[min(i + 1, nx), j % (ny + 1), k] - by[i, j % (ny + 1), k]) / dx[i % nx]
                    dbx_dy = (bx[i % (nx + 1), min(j + 1, ny), k] - bx[i % (nx + 1), j, k]) / dy[j % ny]
                    jz[i, j, k] = dby_dx - dbx_dy


def gpu_compute_lorentz(jx, jy, jz, bx, by, bz, fx, fy, fz, nx, ny, nz):
    """
    Compute Lorentz force on GPU.
    
    Replaces: @jit compute_lorentz_kernel
    """
    if HAS_TORCH and isinstance(jx, torch.Tensor):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    jx_c = 0.25 * (jx[i, j, k] + jx[i, min(j+1, ny), k] + 
                                  jx[i, j, min(k+1, nz)] + jx[i, min(j+1, ny), min(k+1, nz)])
                    jy_c = 0.25 * (jy[i, j, k] + jy[min(i+1, nx), j, k] + 
                                  jy[i, j, min(k+1, nz)] + jy[min(i+1, nx), j, min(k+1, nz)])
                    jz_c = 0.25 * (jz[i, j, k] + jz[min(i+1, nx), j, k] + 
                                  jz[i, min(j+1, ny), k] + jz[min(i+1, nx), min(j+1, ny), k])
                    
                    bx_c = 0.5 * (bx[i, j, k] + bx[min(i+1, nx+1), j, k])
                    by_c = 0.5 * (by[i, j, k] + by[i, min(j+1, ny+1), k])
                    bz_c = 0.5 * (bz[i, j, k] + bz[i, j, min(k+1, nz+1)])
                    
                    fx[i, j, k] = jy_c * bz_c - jz_c * by_c
                    fy[i, j, k] = jz_c * bx_c - jx_c * bz_c
                    fz[i, j, k] = jx_c * by_c - jy_c * bx_c


def gpu_compute_potential(potential, xmed, ymed, zmed, xp, yp, zp, mass, eps, nx, ny, nz):
    """
    Compute gravitational potential on GPU.
    
    Replaces: @jit compute_potential_kernel
    """
    if HAS_TORCH and isinstance(potential, torch.Tensor):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    xc = xmed[i]
                    yc = ymed[j]
                    zc = zmed[k]
                    
                    dx = xc - xp
                    dy = yc - yp
                    dz = zc - zp
                    r = torch.sqrt(dx*dx + dy*dy + dz*dz)
                    
                    potential[i, j, k] = -mass / torch.sqrt(r*r + eps*eps)


def gpu_compute_force(density, volume, xmed, ymed, zmed, xp, yp, zp, hill_radius, nx, ny, nz):
    """
    Compute gravitational force on GPU.
    
    Replaces: @jit compute_force_kernel
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        fx = torch.tensor(0.0, device=DEVICE)
        fy = torch.tensor(0.0, device=DEVICE)
        fz = torch.tensor(0.0, device=DEVICE)
        
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    xc = xmed[i]
                    yc = ymed[j]
                    zc = zmed[k]
                    
                    dx = xc - xp
                    dy = yc - yp
                    dz = zc - zp
                    r = torch.sqrt(dx*dx + dy*dy + dz*dz)
                    
                    if r > hill_radius:
                        dV = volume[i, j, k]
                        dm = density[i, j, k] * dV
                        
                        force = dm / (r*r*r)
                        fx += force * dx
                        fy += force * dy
                        fz += force * dz
        
        return (fx.item(), fy.item(), fz.item())
    else:
        fx = 0.0
        fy = 0.0
        fz = 0.0
        
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    xc = xmed[i]
                    yc = ymed[j]
                    zc = zmed[k]
                    
                    dx = xc - xp
                    dy = yc - yp
                    dz = zc - zp
                    r = np.sqrt(dx*dx + dy*dy + dz*dz)
                    
                    if r > hill_radius:
                        dV = volume[i, j, k]
                        dm = density[i, j, k] * dV
                        
                        force = dm / (r*r*r)
                        fx += force * dx
                        fy += force * dy
                        fz += force * dz
        
        return (fx, fy, fz)


def gpu_diffuse_dust(density, diff_coeff, dx, dt, nx, ny, nz):
    """
    Diffuse dust on GPU.
    
    Replaces: @jit diffuse_dust_kernel
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        density_new = density.clone()
        
        for i in range(nx):
            ip = (i + 1) % nx
            im = (i - 1) % nx
            
            for j in range(ny):
                for k in range(nz):
                    dxi = dx[i]
                    D = diff_coeff[i, j, k]
                    
                    flux_right = -D * (density[ip, j, k] - density[i, j, k]) / dxi
                    flux_left = -D * (density[i, j, k] - density[im, j, k]) / dxi
                    
                    density_new[i, j, k] = density[i, j, k] - dt / dxi * (flux_right - flux_left)
        
        density.copy_(density_new)
    else:
        density_new = density.copy()
        
        for i in range(nx):
            ip = (i + 1) % nx
            im = (i - 1) % nx
            
            for j in range(ny):
                for k in range(nz):
                    dxi = dx[i]
                    D = diff_coeff[i, j, k]
                    
                    flux_right = -D * (density[ip, j, k] - density[i, j, k]) / dxi
                    flux_left = -D * (density[i, j, k] - density[im, j, k]) / dxi
                    
                    density_new[i, j, k] = density[i, j, k] - dt / dxi * (flux_right - flux_left)
        
        np.copyto(density, density_new)


def gpu_compute_drag(vx_gas, vy_gas, vz_gas, rho_gas, vx_dust, vy_dust, vz_dust, rho_dust, t_s, dt, nx, ny, nz):
    """
    Compute drag on GPU.
    
    Replaces: @jit compute_drag_kernel
    """
    if HAS_TORCH and isinstance(vx_gas, torch.Tensor):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    dvx = vx_dust[i, j, k] - vx_gas[i, j, k]
                    dvy = vy_dust[i, j, k] - vy_gas[i, j, k]
                    dvz = vz_dust[i, j, k] - vz_gas[i, j, k]
                    
                    if t_s > 0:
                        ax = -dvx / t_s
                        ay = -dvy / t_s
                        az = -dvz / t_s
                        
                        vx_dust[i, j, k] += dt * ax
                        vy_dust[i, j, k] += dt * ay
                        vz_dust[i, j, k] += dt * az
                        
                        factor = rho_dust[i, j, k] / (rho_gas[i, j, k] + 1e-30)
                        vx_gas[i, j, k] -= dt * ax * factor
                        vy_gas[i, j, k] -= dt * ay * factor
                        vz_gas[i, j, k] -= dt * az * factor
    else:
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    dvx = vx_dust[i, j, k] - vx_gas[i, j, k]
                    dvy = vy_dust[i, j, k] - vy_gas[i, j, k]
                    dvz = vz_dust[i, j, k] - vz_gas[i, j, k]
                    
                    if t_s > 0:
                        ax = -dvx / t_s
                        ay = -dvy / t_s
                        az = -dvz / t_s
                        
                        vx_dust[i, j, k] += dt * ax
                        vy_dust[i, j, k] += dt * ay
                        vz_dust[i, j, k] += dt * az
                        
                        factor = rho_dust[i, j, k] / (rho_gas[i, j, k] + 1e-30)
                        vx_gas[i, j, k] -= dt * ax * factor
                        vy_gas[i, j, k] -= dt * ay * factor
                        vz_gas[i, j, k] -= dt * az * factor