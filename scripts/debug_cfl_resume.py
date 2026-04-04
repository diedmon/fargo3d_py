"""Diagnose CFL difference between fresh and resume runs."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import h5py
import torch

from examples.p3diso import (
    get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config,
)
from fargo3d.core.grid import CoordinateSystem
from fargo3d.fargo.algorithm import compute_vmed
from fargo3d.hydro.cfl import compute_cfl

torch.set_float32_matmul_precision('high')

config = get_p3diso_config()
config['PLANETS'] = []

h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"
print(f"Loading H5: {h5_path}")

# === Fresh run ===
print("\n" + "=" * 60)
print("FRESH RUN")
print("=" * 60)

sim_fresh = HDF5Simulation(
    config=config, setup_name='p3diso',
    use_gpu=torch.cuda.is_available(), resume_from=None,
    output_dir='outputs/p3diso_diag_fresh'
)
sim_fresh.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim_fresh)
sim_fresh.init_conditions = lambda: init_p3diso_conditions(sim_fresh, adiabatic=False)

# init_conditions populates fields with ghost cells
fluid = sim_fresh.fluids[0]
fluid.init_conditions = lambda: init_p3diso_conditions(sim_fresh, adiabatic=False)
sim_fresh.init_conditions()

# Run CFL
vx_med_fresh = compute_vmed(fluid.vx.data, sim_fresh.grid)
dt_fresh = compute_cfl(
    density=fluid.density.data, vx=fluid.vx.data,
    vy=fluid.vy.data, vz=fluid.vz.data,
    grid=sim_fresh.grid,
    cs=1.0, cfl_factor=sim_fresh.params.get('CFL', 0.5),
    energy=fluid.energy.data if fluid.energy is not None else None,
    gamma=sim_fresh.params.get('GAMMA', 5.0/3.0),
    isothermal=True, vx_med=vx_med_fresh,
    viscosity=sim_fresh.params.get('NU', 0.0),
)
print(f"  step_dt (fresh): {dt_fresh:.10f}")

# Analyze velocity gradients
def analyze_gradients(vx, vy, vz, grid, name):
    """Check velocity gradients that could affect CFL."""
    vx_np = vx.cpu().numpy() if torch.is_tensor(vx) else vx
    vy_np = vy.cpu().numpy() if torch.is_tensor(vy) else vy
    vz_np = vz.cpu().numpy() if torch.is_tensor(vz) else vz
    
    # Extract active cells
    nghx = grid.nghx; nghy = grid.nghy; nghz = grid.nghz
    active = lambda a: a[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
    
    vx_a = active(vx_np); vy_a = active(vy_np); vz_a = active(vz_np)
    
    # Check gradients at ghost-active boundary in Y
    print(f"\n  {name} - Velocity analysis:")
    print(f"    vx range: [{vx_a.min():.6f}, {vx_a.max():.6f}]")
    
    # Ghost-active boundary velocities in Y
    if vy_np.shape[1] > grid.ny:
        print(f"    vy ghost-active boundary (y=nghy-1,nghy): [{vy_np[:, nghy-1, :].mean():.6e}, {vy_np[:, nghy, :].mean():.6e}]")
        print(f"    vy ghost-active boundary diff (Y): {(vy_np[:, nghy, :] - vy_np[:, nghy-1, :]).max():.6e}")
        
        max_dvy_boundary = np.abs(vy_np[:, nghy:, :] - vy_np[:, nghy-1:-1, :]).max()
        print(f"    max |vy[j+1] - vy[j]| at boundary: {max_dvy_boundary:.6e}")
        
    if vz_np.shape[2] > grid.nz:
        max_dvz_boundary = np.abs(vz_np[:, :, nghz:] - vz_np[:, :, nghz-1:-1]).max()
        print(f"    max |vz[k+1] - vz[k]| at boundary: {max_dvz_boundary:.6e}")
    
    # max velocity differences within active region
    max_dvx = np.abs(vx_a[1:, :, :] - vx_a[:-1, :, :]).max() if vx_a.shape[0] > 1 else 0
    max_dvy = np.abs(vy_a[:, 1:, :] - vy_a[:, :-1, :]).max() if vy_a.shape[1] > 1 else 0
    max_dvz = np.abs(vz_a[:, :, 1:] - vz_a[:, :, :-1]).max() if vz_a.shape[2] > 1 else 0
    print(f"    max active |dvx/dx|: {max_dvx:.6e}")
    print(f"    max active |dvy/dy|: {max_dvy:.6e}")
    print(f"    max active |dvz/dz|: {max_dvz:.6e}")
    
    # Ghost cell velocity values (in full field, outside active region)
    if vy_np.shape[1] > grid.ny + 2 * nghy:
        vy_ghost_outer = vy_np[:, nghy+grid.ny:, :].mean()
    else:
        vy_ghost_outer = "N/A"
    print(f"    vy outer ghost avg: {vy_ghost_outer}")

analyze_gradients(fluid.vx.data, fluid.vy.data, fluid.vz.data, sim_fresh.grid, "FRESH")

# === Resume from HDF5 (just the state, no steps) ===
print("\n" + "=" * 60)
print("RESUME (state loaded from H5)")
print("=" * 60)

sim_resume = HDF5Simulation(
    config=config, setup_name='p3diso',
    use_gpu=torch.cuda.is_available(), resume_from=None,  # Don't call load_state yet
    output_dir='outputs/p3diso_diag_resume'
)
sim_resume.coordinate_system = CoordinateSystem.SPHERICAL

# Manually load the HDF5 state like load_state_from_hdf5 does
with h5py.File(h5_path, 'r') as f:
    fluid_r = sim_resume.fluids[0]
    for dataset_name in ['density', 'vx', 'vy', 'vz']:
        arr = np.array(f['gas'][dataset_name])
        field = getattr(fluid_r, dataset_name if dataset_name != 'density' else 'density')
        
        nghx = field.nghx; nghy = field.nghy; nghz = field.nghz
        field_shape = field.data.shape
        arr_shape = arr.shape
        
        # Expand active cells into full field
        if torch.is_tensor(field.data):
            full_arr = torch.zeros_like(field.data)
            full_arr[nghx:nghx+arr_shape[0], nghy:nghy+arr_shape[1], nghz:nghz+arr_shape[2]] = \
                torch.from_numpy(arr).to(field.data.device)
        else:
            full_arr = np.zeros_like(field.data)
            full_arr[nghx:nghx+arr_shape[0], nghy:nghy+arr_shape[1], nghz:nghz+arr_shape[2]] = arr
        
        # Fill ghost cells (matching _load_state_from_hdf5)
        if nghx > 0:
            full_arr[:nghx, :, :] = full_arr[nghx:nghx+1, :, :]
            full_arr[nghx+arr_shape[0]:, :, :] = full_arr[nghx+arr_shape[0]-1:nghx+arr_shape[0], :, :]
        if nghy > 0:
            full_arr[:, :nghy, :] = full_arr[:, nghy:nghy+1, :]
            full_arr[:, nghy+arr_shape[1]:, :] = full_arr[:, nghy+arr_shape[1]-1:nghy+arr_shape[1], :]
        if nghz > 0:
            full_arr[:, :, :nghz] = full_arr[:, :, nghz:nghz+1]
            full_arr[:, :, nghz+arr_shape[2]:] = full_arr[:, :, nghz+arr_shape[2]-1:nghz+arr_shape[2]]
        
        field.data[:] = full_arr

# Don't apply boundary conditions yet - this is exactly what happens during the first step
print("\n  Before _prepare_initial_boundaries_and_damping():")
analyze_gradients(fluid_r.vx.data, fluid_r.vy.data, fluid_r.vz.data, sim_resume.grid, "RESUME (pre-BC)")

# Now compute CFL with the same logic as run()
vx_med_resume = compute_vmed(fluid_r.vx.data, sim_resume.grid)
dt_resume = compute_cfl(
    density=fluid_r.density.data, vx=fluid_r.vx.data,
    vy=fluid_r.vy.data, vz=fluid_r.vz.data,
    grid=sim_resume.grid,
    cs=1.0, cfl_factor=sim_resume.params.get('CFL', 0.5),
    energy=fluid_r.energy.data if fluid_r.energy is not None else None,
    gamma=sim_resume.params.get('GAMMA', 5.0/3.0),
    isothermal=True, vx_med=vx_med_resume,
    viscosity=sim_resume.params.get('NU', 0.0),
)
print(f"  step_dt (resume pre-BC): {dt_resume:.10f}")

# === Now apply BCs and check ===
print("\n  After _prepare_initial_boundaries_and_damping():")
sim_resume._prepare_initial_boundaries_and_damping()
analyze_gradients(fluid_r.vx.data, fluid_r.vy.data, fluid_r.vz.data, sim_resume.grid, "RESUME (post-BC)")

vx_med_resume_bc = compute_vmed(fluid_r.vx.data, sim_resume.grid)
dt_resume_bc = compute_cfl(
    density=fluid_r.density.data, vx=fluid_r.vx.data,
    vy=fluid_r.vy.data, vz=fluid_r.vz.data,
    grid=sim_resume.grid,
    cs=1.0, cfl_factor=sim_resume.params.get('CFL', 0.5),
    energy=fluid_r.energy.data if fluid_r.energy is not None else None,
    gamma=sim_resume.params.get('GAMMA', 5.0/3.0),
    isothermal=True, vx_med=vx_med_resume_bc,
    viscosity=sim_resume.params.get('NU', 0.0),
)
print(f"  step_dt (resume post-BC): {dt_resume_bc:.10f}")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Fresh run step_dt:   {dt_fresh:.10f}")
print(f"  Resume pre-BC dt:    {dt_resume:.10f}")
print(f"  Resume post-BC dt:   {dt_resume_bc:.10f}")
print(f"  Ratio (fresh/resume post-BC): {dt_fresh/dt_resume_bc:.1f}x")
