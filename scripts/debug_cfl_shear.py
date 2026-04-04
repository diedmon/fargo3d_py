"""Diagnose shear limit specifically as the CFL difference."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import h5py
import torch
import math

from examples.p3diso import (
    get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config,
)
from fargo3d.core.grid import CoordinateSystem
from fargo3d.fargo.algorithm import compute_vmed
from fargo3d.hydro.cfl import compute_shear_limit

torch.set_float32_matmul_precision('high')

config = get_p3diso_config()
config['PLANETS'] = []
h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

def analyze(label, density, vx, vy, vz, energy, grid, vx_med, params):
    """Analyze CFL components."""
    from fargo3d.hydro.cfl import CVNR
    
    isothermal = not params.get("ADIABATIC", False)
    cfl_factor = params.get('CFL', 0.5)
    gamma = params.get('GAMMA', 5.0/3.0)
    
    nghx = grid.nghx; nghy = grid.nghy; nghz = grid.nghz
    has_ghost = (density.shape[1] > grid.ny) or (density.shape[2] > grid.nz)
    
    if has_ghost:
        da = density[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vxa = vx[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vya = vy[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vza = vz[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        if vx_med is not None and (vx_med.shape[0] > grid.ny or vx_med.shape[1] > grid.nz):
            vx_med_a = vx_med[nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        else:
            vx_med_a = vx_med
    else:
        da, vxa, vya, vza = density, vx, vy, vz
        vx_med_a = vx_med
    
    if not torch.is_tensor(da): da = torch.tensor(da, dtype=torch.float32)
    if not torch.is_tensor(vxa): vxa = torch.tensor(vxa, dtype=torch.float32)
    if not torch.is_tensor(vya): vya = torch.tensor(vya, dtype=torch.float32)
    if not torch.is_tensor(vza): vza = torch.tensor(vza, dtype=torch.float32)
    
    # Sound speed
    if isothermal and energy is not None:
        e = energy[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if has_ghost else energy
        if not torch.is_tensor(e): e = torch.tensor(e, dtype=torch.float32)
        cs_field = e
    else:
        cs_field = params.get('CS', 1.0) * torch.ones_like(da)
    
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
    ymed = torch.tensor(ymed_active, device=da.device, dtype=torch.float32)
    zmed = torch.tensor(zmed_active, device=da.device, dtype=torch.float32)
    
    dx_g = torch.tensor(grid.dx, device=da.device, dtype=torch.float32)
    dx_3d = dx_g.view(-1, 1, 1) * ymed.view(1, -1, 1) * torch.sin(zmed.view(1, 1, -1))
    dy_3d = torch.tensor(grid.dy[nghy:nghy+grid.ny] if len(grid.dy) > grid.ny else grid.dy, device=da.device, dtype=torch.float32).view(1, -1, 1)
    dz_3d = torch.tensor(grid.dz[nghz:nghz+grid.nz] if len(grid.dz) > grid.nz else grid.dz, device=da.device, dtype=torch.float32).view(1, 1, -1)
    mindx = np.min(grid.dx)
    
    cfl1_x = cs_field / dx_3d; cfl1_y = cs_field / dy_3d; cfl1_z = cs_field / dz_3d
    cfl1 = torch.maximum(torch.maximum(cfl1_x, cfl1_y), cfl1_z)
    
    if vx_med_a is not None:
        if not torch.is_tensor(vx_med_a): vx_med_a = torch.tensor(vx_med_a, device=da.device, dtype=torch.float32)
        vx_residual = vxa - vx_med_a.view(1, vx_med_a.shape[0], vx_med_a.shape[1])
        vx_max = torch.maximum(torch.abs(vx_residual), torch.abs(torch.roll(vx_residual, -1, dims=0)))
        cfl2 = vx_max / dx_3d
    else:
        vx_max = torch.maximum(torch.abs(vxa), torch.abs(torch.roll(vxa, -1, dims=0)))
        cfl2 = vx_max / dx_3d
    
    vy_max = torch.maximum(torch.abs(vya), torch.abs(torch.roll(vya, -1, dims=1)))
    cfl3 = vy_max / dy_3d
    
    vz_max = torch.maximum(torch.abs(vza), torch.abs(torch.roll(vza, -1, dims=2)))
    cfl4 = vz_max / dz_3d
    
    dvx = torch.abs(torch.roll(vxa, -1, dims=0) - vxa) / dx_3d
    dvy = torch.abs(torch.roll(vya, -1, dims=1) - vya) / dy_3d
    dvz = torch.abs(torch.roll(vza, -1, dims=2) - vza) / dz_3d
    cfl5 = torch.maximum(torch.maximum(dvx, dvy), dvz) * 4.0 * CVNR
    
    cfl_sum_sq = cfl1**2 + cfl2**2 + cfl3**2 + cfl4**2 + cfl5**2
    cfl_sum_max = cfl_sum_sq.max().item()
    dt_main = cfl_factor / math.sqrt(cfl_sum_max + 1e-30)
    
    # Shear limit
    device = da.device; dtype = da.dtype
    shear_dt = compute_shear_limit(vx_med_a if torch.is_tensor(vx_med_a) else vx_med_a.cpu().numpy(),
                                    ymed_active, zmed_active, cfl_factor, mindx,
                                    grid.coordsys.name, device, dtype)
    
    dt = min(dt_main, shear_dt)
    
    # Shear details
    vma = vx_med_a.cpu().numpy() if torch.is_tensor(vx_med_a) else np.asarray(vx_med_a)
    omega = vma / ymed_active.reshape(-1, 1)
    omega_diff = np.abs(omega - np.roll(omega, -1, axis=0))
    omega_diff[-1, :] = omega_diff[-2, :]
    
    print(f"\n  {label}:")
    print(f"    cfl1 (sound):  {cfl1.max():.4f}")
    print(f"    cfl2 (vx):     {cfl2.max():.4f}")
    print(f"    cfl3 (vy):     {cfl3.max():.4f}")
    print(f"    cfl4 (vz):     {cfl4.max():.4f}")
    print(f"    cfl5 (dv):     {cfl5.max():.4f}")
    print(f"    cfl_sum_sq:    {cfl_sum_sq.max():.6f}")
    print(f"    dt_main:       {dt_main:.10f}")
    print(f"    omega_diff_max:{omega_diff.max():.6e}")
    print(f"    shear_dt:      {shear_dt:.10f}")
    print(f"    FINAL dt:      {dt:.10f}")
    
    return dt

# FRESH
print("FRESH")
sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp1')
sim.coordinate_system = CoordinateSystem.SPHERICAL; apply_boundary_config(sim)
sim.init_conditions = lambda: init_p3diso_conditions(sim)
sim.init_conditions()
f = sim.fluids[0]
vx_med_f = compute_vmed(f.vx.data, sim.grid)
dt1 = analyze("FRESH", f.density.data, f.vx.data, f.vy.data, f.vz.data,
               f.energy.data if f.energy is not None else None, sim.grid, vx_med_f, sim.params)

# RESUME
print("\nRESUME")
sim2 = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp2')
sim2.coordinate_system = CoordinateSystem.SPHERICAL
with h5py.File(h5_path, 'r') as hf:
    fr = sim2.fluids[0]
    for dn, fld in [('density', fr.density), ('vx', fr.vx), ('vy', fr.vy), ('vz', fr.vz)]:
        arr = np.array(hf['gas'][dn])
        nxh, nyh, nzh = fld.nghx, fld.nghy, fld.nghz
        if torch.is_tensor(fld.data):
            fa = torch.zeros_like(fld.data); fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = torch.from_numpy(arr).to(fld.data.device)
        else:
            fa = np.zeros_like(fld.data); fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = arr
        if nxh > 0: fa[:nxh, :, :] = fa[nxh:nxh+1, :, :]; fa[nxh+arr.shape[0]:, :, :] = fa[nxh+arr.shape[0]-1:nxh+arr.shape[0], :, :]
        if nyh > 0: fa[:, :nyh, :] = fa[:, nyh:nyh+1, :]; fa[:, nyh+arr.shape[1]:, :] = fa[:, nyh+arr.shape[1]-1:nyh+arr.shape[1], :]
        if nzh > 0: fa[:, :, :nzh] = fa[:, :, nzh:nzh+1]; fa[:, :, nzh+arr.shape[2]:] = fa[:, :, nzh+arr.shape[2]-1:nzh+arr.shape[2]]
        fld.data[:] = fa
    if fr.energy is not None and 'energy' in hf['gas']:
        arr = np.array(hf['gas']['energy'])
        fld = fr.energy
        nxh, nyh, nzh = fld.nghx, fld.nghy, fld.nghz
        if torch.is_tensor(fld.data):
            fa = torch.zeros_like(fld.data); fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = torch.from_numpy(arr).to(fld.data.device)
        else:
            fa = np.zeros_like(fld.data); fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = arr
        if nxh > 0: fa[:nxh, :, :] = fa[nxh:nxh+1, :, :]; fa[nxh+arr.shape[0]:, :, :] = fa[nxh+arr.shape[0]-1:nxh+arr.shape[0], :, :]
        if nyh > 0: fa[:, :nyh, :] = fa[:, nyh:nyh+1, :]; fa[:, nyh+arr.shape[1]:, :] = fa[:, nyh+arr.shape[1]-1:nyh+arr.shape[1], :]
        if nzh > 0: fa[:, :, :nzh] = fa[:, :, nzh:nzh+1]; fa[:, :, nzh+arr.shape[2]:] = fa[:, :, nzh+arr.shape[2]-1:nzh+arr.shape[2]]
        fld.data[:] = fa

sim2._prepare_initial_boundaries_and_damping()
vx_med_r = compute_vmed(fr.vx.data, sim2.grid)
dt2 = analyze("RESUME", fr.density.data, fr.vx.data, fr.vy.data, fr.vz.data,
               fr.energy.data if fr.energy is not None else None, sim2.grid, vx_med_r, sim2.params)

print(f"\n{'='*40}")
print(f"  Fresh dt:  {dt1:.10f}")
print(f"  Resume dt: {dt2:.10f}")
print(f"  Ratio:     {dt1/dt2:.1f}x")
