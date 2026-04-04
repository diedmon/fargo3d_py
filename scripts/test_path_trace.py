"""Test what path substep1_y actually takes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np

from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
from fargo3d.hydro.pressure import compute_pressure_iso
from fargo3d.hydro.sources import substep1_y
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

# Patch substep1_y to trace which path it takes
original_substep1_y = substep1_y.__module__
import fargo3d.hydro.sources as sources_module

# Get original function source
import inspect
src = inspect.getsource(sources_module.substep1_y)
print("First 20 lines of substep1_y:")
for i, line in enumerate(src.split('\n')[:20]):
    print(f"  {i}: {line}")

# Create test data
pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
device = fluid.density.data.device
dtype = fluid.density.data.dtype
r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
potential = -1.0 / r

print(f"\nCoordsys.name: {grid.coordsys.name}")
print(f"Coordsys: {grid.coordsys}")
print(f"Coordsys == SPHERICAL: {str(grid.coordsys.name) == 'SPHERICAL'}")

# Save before
vy_temp_before = fluid.vy_temp.data.clone()

# Call substep1_y
substep1_y(
    fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
    fluid.vy_temp.data, grid, dt,
    G=1.0, MSTAR=1.0, omega_frame=1.0,
    pressure=pressure, potential=potential,
)

# Print after
nghy = grid.nghy = 3  # Force the value in case attr missing
print(f"\nAfter substep1_y:")
print(f"  vy_temp.data[50, 43, 13] = {fluid.vy_temp.data[50, 43, 13].item():.6e}")
print(f"  vy_temp.data[50, 43, 12] = {fluid.vy_temp.data[50, 43, 12].item():.6e}")
print(f"  vy_temp.data[50, 42, 13] = {fluid.vy_temp.data[50, 42, 13].item():.6e}")
print(f"  vy_temp.data[50, 42, 12] = {fluid.vy_temp.data[50, 42, 12].item():.6e}")

# Check the actual ymed/zmed index mapping
print(f"\nGrid ymed length: {len(grid.ymed)}")
print(f"Grid ymed[43]: {grid.ymed[43]}")
print(f"Grid zmed length: {len(grid.zmed)}")
print(f"Grid zmed[13]: {grid.zmed[13]}")

# Check what _extract_active_cells returns
from fargo3d.hydro.sources import _extract_active_cells
density_a, has_ghost, slices = _extract_active_cells(fluid.density.data, grid)
vy_temp_a, has_ghost2, slices2 = _extract_active_cells(fluid.vy_temp.data, grid)
print(f"\nExtract active:")
print(f"  density_a.shape: {density_a.shape}")
print(f"  has_ghost: {has_ghost}")
print(f"  slices: {slices}")
print(f"  vy_temp_a.shape: {vy_temp_a.shape}")

# Check: After substep1_y, what are the values in the ACTIVE cell region?
print(f"\nActive cell region (nghy={grid.nghy}, nghz={grid.nghz}):")
print(f"  Shape: ({grid.nx}, {grid.ny}, {grid.nz})")
# Active cells are at [nghx:nghx+nx, nghy:nghy+ny, nghz:nghz+nz]
# But wait - fluid.vy_temp.data shape is (100, 86, 26)
# nx=100, ny=80, nz=20, nghx=0, nghy=3, nghz=3
# Active Y: [3:83] (80 cells), Active Z: [3:23] (20 cells)
active = fluid.vy_temp.data[:, grid.nghy:grid.nghy+grid.ny, grid.nghz:grid.nghz+grid.nz]
print(f"  Active shape: {active.shape}")
print(f"  Active mean: {active.mean().item():.6e}")
print(f"  Active min: {active.min().item():.6e}")
print(f"  Active max: {active.max().item():.6e}")

# Now manually compare with what SHOULD be there
print(f"\nManual geometric term at [50, 43, 13]:")
vx = fluid.vx.data[50, 43, 13].item()
vx_xp_val = fluid.vx.data[50 + 1 if 50 + 1 < 100 else 0, 43, 13].item()
vx_ym = fluid.vx.data[50, 43 - 1, 13].item()
vx_xpym = fluid.vx.data[50 + 1 if 50 + 1 < 100 else 0, 43 - 1, 13].item()
vphi = 0.25 * (vx + vx_xp_val + vx_ym + vx_xpym)
vphi += grid.ymin[43] * np.sin(grid.zmed[13]) * 1.0
geometric = vphi**2 / grid.ymin[43] * dt
print(f"  vx = {vx:.6e}")
print(f"  vx_xp = {vx_xp_val:.6e}")
print(f"  vx_ym = {vx_ym:.6e}")
print(f"  vx_xpym = {vx_xpym:.6e}")
print(f"  vphi = {vphi:.6e}")
print(f"  geometric = {geometric:.6e}")

# Check the cell that should have this geometric term
# In the full field, it's at [50, 43, 13]
# In j_slice = [1:85], it's at [50, 42, 12]
# k_slice = [1:25]
print(f"\nActual vy_temp.data[50, 43, 13] = {fluid.vy_temp.data[50, 43, 13].item():.6e}")
print(f"Expected (geometric - pressure) ≈ {geometric:.6e}")
print(f"Actual vy_temp.data[50, 44, 14] = {fluid.vy_temp.data[50, 44, 14].item():.6e}")
print(f"Actual vy_temp.data[50, 40, 10] = {fluid.vy_temp.data[50, 40, 10].item():.6e}")

# Check if the SPHERICAL path is even running
print("\n\n=== CHECKING FUNCTION EXECUTION ===")
# Re-initialize
sim.init_conditions()
sim._prepare_initial_boundaries_and_damping()
pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
potential = -1.0 / r

# Save original vy_temp
original_vy_temp = fluid.vy_temp.data.clone()

# Manually test the SPHERICAL branch
print("Testing SPHERICAL branch manually:")
density_full = fluid.density.data
vx_full = fluid.vx.data
vz_full = fluid.vz.data
vy_temp_full = fluid.vy_temp.data
from fargo3d.hydro.sources import _extract_active_cells

# Extract active
density_a, has_ghost, slices = _extract_active_cells(density_full, grid)
vx_a, _, _ = _extract_active_cells(vx_full, grid)
vz_a, _, _ = _extract_active_cells(vz_full, grid)
vy_temp_a, _, _ = _extract_active_cells(vy_temp_full, grid)
pressure_a, _, _ = _extract_active_cells(pressure, grid) if pressure is not None else (None, False, (0,0,0))
potential_a, _, _ = _extract_active_cells(potential, grid) if potential is not None else (None, False, (0,0,0))

print(f"  has_ghost: {has_ghost}")
print(f"  slices: {slices}")
print(f"  vy_temp_a.shape: {vy_temp_a.shape}")

# Now test what happens in the SPHERICAL branch
device = vy_temp_a.device
dtype = vy_temp_a.dtype

nghy = grid.nghy
nghz = grid.nghz
nghx = grid.nghx

print(f"\n  nghy={nghy}, nghz={nghz}, nghx={nghx}")
print(f"  grid.coordsys.name = '{grid.coordsys.name}'")
print(f"  grid.coordsys.name == 'SPHERICAL': {grid.coordsys.name == 'SPHERICAL'}")
print(f"  grid.coordsys.name == 'CYLINDRICAL': {grid.coordsys.name == 'CYLINDRICAL'}")
print(f"  grid.coordsys.name == 'CARTESIAN': {grid.coordsys.name == 'CARTESIAN'}")

# Reset vy_temp
vy_temp_full.zero_()
vy_temp_full.copy_(fluid.vy.data)  # Copy vy=0 to vy_temp

# Check: Does substep1_y enter SPHERICAL or CYLINDRICAL?
# The key check: grid.coordsys.name
print(f"\n  grid.coordsys object: {grid.coordsys}")
print(f"  Type: {type(grid.coordsys)}")
print(f"  Name attribute: {grid.coordsys.name}")
print(f"  repr: '{repr(grid.coordsys.name)}'")

# Test with string comparison
name = grid.coordsys.name
print(f"\n  String checks:")
print(f"    name == 'SPHERICAL': {name == 'SPHERICAL'}")
print(f"    name == 'CYLINDRICAL': {name == 'CYLINDRICAL'}")
print(f"    name == 'CARTESIAN': {name == 'CARTESIAN'}")
