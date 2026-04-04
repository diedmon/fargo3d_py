"""Trace substep1_y execution at source level."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np

from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.hydro.pressure import compute_pressure_iso
from examples.p3diso import init_p3diso_conditions, HDF5Simulation, get_p3diso_config, apply_boundary_config

config = get_p3diso_config()
config['NTOT'] = 1
sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), output_dir='outputs/p3diso')
sim.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim)
sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic=False)
sim.init_conditions()
sim._prepare_initial_boundaries_and_damping()

grid = sim.grid
fluid = sim.fluids[0]
dt = 0.314159265359
device = fluid.density.data.device
dtype_v = fluid.vy.data.dtype

# Check what the function ACTUALLY sees
print(f"grid.coordsys: {grid.coordsys}")
print(f"grid.coordsys.name: '{grid.coordsys.name}'")
print(f"grid.coordsys == CoordinateSystem.SPHERICAL: {grid.coordsys == CoordinateSystem.SPHERICAL}")
print(f"grid.coordsys.name == 'SPHERICAL': {grid.coordsys.name == 'SPHERICAL'}")
print(f"type(grid.coordsys): {type(grid.coordsys)}")

# Check: is grid.coordsys maybe a string instead of enum?
print(f"type(grid.coordsys.name): {type(grid.coordsys.name)}")

# Run actual substep1_y with tracing
from fargo3d.hydro.sources import _extract_active_cells

density = fluid.density.data
vx = fluid.vx.data
vy = fluid.vy.data
vz = fluid.vz.data
vy_temp = fluid.vy_temp.data
pressure = compute_pressure_iso(density, fluid.energy.data)
potential = -1.0 / torch.tensor(grid.ymed, device=device, dtype=dtype_v).view(1, -1, 1)

# Simulate what happens in the function
density_a, has_ghost, slices = _extract_active_cells(density, grid)
vx_a, _, _ = _extract_active_cells(vx, grid)
vy_temp_a, _, _ = _extract_active_cells(vy_temp, grid)
pressure_a, p_ghost, p_slices = _extract_active_cells(pressure, grid) if pressure is not None else (None, False, (0,0,0))
potential_a, pot_ghost, pot_slices = _extract_active_cells(potential, grid) if potential is not None else (None, False, (0,0,0))

device = vy_temp_a.device
dtype = vy_temp_a.dtype

nghy = grid.nghy if hasattr(grid, 'nghy') else 0
nghz = grid.nghz if hasattr(grid, 'nghz') else 0
nghx = grid.nghx if hasattr(grid, 'nghx') else 0

print(f"\nFunction-internal values:")
print(f"  has_ghost: {has_ghost}")
print(f"  slices: {slices}")
print(f"  vy_temp_a.shape: {vy_temp_a.shape}")
print(f"  device: {device}")
print(f"  dtype: {dtype}")
print(f"  nghy={nghy}, nghz={nghz}, nghx={nghx}")

# Check which path is taken
name = grid.coordsys.name
print(f"\nPath check: name = '{name}'")

if name == "CYLINDRICAL":
    print("  -> CYLINDRICAL path would be taken")
elif name == "SPHERICAL":
    print("  -> SPHERICAL path would be taken")
else:
    print(f"  -> ELSE (CARTESIAN) path would be taken")

# MANUALLY execute ONLY the SPHERICAL path
print("\n=== Manual SPHERICAL path execution ===")

# Reset vy_temp
vy_temp.zero_()

density_full = density if torch.is_tensor(density) else torch.tensor(density, device=device, dtype=dtype)
vx_full = vx if torch.is_tensor(vx) else torch.tensor(vx, device=device, dtype=dtype)
vz_full = vz if torch.is_tensor(vz) else torch.tensor(vz, device=device, dtype=dtype)
vy_temp_full = vy_temp
pressure_full = pressure if torch.is_tensor(pressure) else torch.tensor(pressure, device=device, dtype=dtype)
potential_full = potential if torch.is_tensor(potential) else torch.tensor(potential, device=device, dtype=dtype)

if pressure_full.shape != density_full.shape:
    pressure_full = pressure_full.expand_as(density_full)
if potential_full.shape != density_full.shape:
    potential_full = potential_full.expand_as(density_full)

ymed_full = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
zmed_full = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
ymin_full = torch.tensor(grid.ymin, device=device, dtype=dtype).view(1, -1, 1)
dy_full_local = ymin_full[:, 1:, :] - ymin_full[:, :-1, :]

# Check shapes
print(f"density_full.shape: {density_full.shape}")
print(f"vx_full.shape: {vx_full.shape}")
print(f"vy_temp_full.shape: {vy_temp_full.shape}")
print(f"zmed_full.shape: {zmed_full.shape}")
print(f"ymin_full.shape: {ymin_full.shape}")

j_slice = slice(1, -1)
k_slice = slice(1, -1)
vx_xp = torch.roll(vx_full, -1, dims=0)

rho_cur = density_full[:, j_slice, k_slice]
rho_ym = density_full[:, :-2, k_slice]
dy_cur = dy_full_local[:, 1:-1, :]
dy_prev = dy_full_local[:, :-2, :]
dymed = ymed_full[:, 1:-1, :] - ymed_full[:, :-2, :]
dt_over_rhom = 2.0 * dt / (rho_cur * dy_cur + rho_ym * dy_prev + 1e-30) * dymed

print(f"\ndt_over_rhom.shape: {dt_over_rhom.shape}")
print(f"dt_over_rhom[50, 42, 12]: {dt_over_rhom[50, 42, 12].item():.4e}")

# STAGE 1: Pressure gradient
vy_temp_full[:, j_slice, k_slice] -= dt_over_rhom * (
    pressure_full[:, j_slice, k_slice] - pressure_full[:, :-2, k_slice]
) / dymed  # cancel dymed from dt_over_rhom

# STAGE 2: Geometric terms
vphi = 0.25 * (
    vx_full[:, j_slice, k_slice]
    + vx_xp[:, j_slice, k_slice]
    + vx_full[:, :-2, k_slice]
    + vx_xp[:, :-2, k_slice]
)
print(f"\nBefore frame term:")
print(f"  vphi.shape: {vphi.shape}")
print(f"  vphi[50, 42, 12]: {vphi[50, 42, 12].item():.6e}")

vphi_frame = ymin_full[:, 1:-2, :] * torch.sin(zmed_full[:, :, 1:-1]) * 1.0
print(f"  vphi_frame.shape: {vphi_frame.shape}")
print(f"  vphi_frame (at broadcasted 50,42,12): {vphi_frame[0, 42, 12].item():.6e}")

vphi = vphi + vphi_frame
print(f"  vphi[50, 42, 12] AFTER = {vphi[50, 42, 12].item():.6e}")

vzz = 0.25 * (
    vz_full[:, j_slice, k_slice]
    + vz_full[:, j_slice, 2:]
    + vz_full[:, :-2, k_slice]
    + vz_full[:, :-2, 2:]
)

geom = dt * (vphi * vphi + vzz * vzz) / ymin_full[:, 1:-2, :]
print(f"  geom.shape: {geom.shape}")
print(f"  geom[50, 42, 12]: {geom[50, 42, 12].item():.6e}")

vy_temp_full[:, j_slice, k_slice] += geom

# STAGE 3: Potential
if potential_full is not None:
    pot_grad = dt * (
        potential_full[:, j_slice, k_slice] - potential_full[:, :-2, k_slice]
    ) / (dymed + 1e-30)
    print(f"  pot_grad.shape: {pot_grad.shape}")
    print(f"  pot_grad[50, 42, 12]: {pot_grad[50, 42, 12].item():.6e}")
    vy_temp_full[:, j_slice, k_slice] -= pot_grad

print(f"\n=== FINAL RESULTS ===")
print(f"vy_temp_full[50, 43, 13] = {vy_temp_full[50, 43, 13].item():.6e}")
print(f"vy_temp_full[50, 43, 12] = {vy_temp_full[50, 43, 12].item():.6e}")

# Also check: is vy_temp_full the same object as fluid.vy_temp.data?
print(f"\nvy_temp_full is fluid.vy_temp.data: {vy_temp_full is fluid.vy_temp.data}")

# Check fluid.vy_temp.data
print(f"fluid.vy_temp.data[50, 43, 13] = {fluid.vy_temp.data[50, 43, 13].item():.6e}")
