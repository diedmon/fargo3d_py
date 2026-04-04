"""Check if substep1_y actually modifies vy_temp_full."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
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
dtype = fluid.density.data.dtype

pressure_full = compute_pressure_iso(fluid.density.data, fluid.energy.data)
r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
potential_full = -1.0 / r

density_full = fluid.density.data
vx_full = fluid.vx.data
vz_full = fluid.vz.data

# CRITICAL TEST: Make a fresh copy and modify it manually to see if assignment works
vy_temp_test = fluid.vy_temp.data.clone()

# Reset to 0
vy_temp_test.zero_()

# Manually write to it using in-place indexing
j_slice = slice(1, -1)
k_slice = slice(1, -1)

# Write a known value
vy_temp_test[:, j_slice, k_slice] = 0.25

print(f"After manual assignment of 0.25:")
print(f"  vy_temp_test[50, 43, 13] = {vy_temp_test[50, 43, 13].item():.6e}")
print(f"  vy_temp_test[50, 1, 1] = {vy_temp_test[50, 1, 1].item():.6e}")
print(f"  vy_temp_test[50, 0, 0] = {vy_temp_test[50, 0, 0].item():.6e}")  # should still be 0
print(f"  vy_temp_test[50, 85, 25] = {vy_temp_test[50, 85, 25].item():.6e}")  # should still be 0

# OK so the indexing works. Now what about the actual substep1_y call?
print("\n\n=== Testing actual substep1_y ===")

# Reset
sim.init_conditions()
sim._prepare_initial_boundaries_and_damping()
pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
potential = -1.0 / torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)

# Get the ID of the actual tensor
vy_temp_id_before = id(fluid.vy_temp.data)
print(f"fluid.vy_temp.data id: {vy_temp_id_before}")
print(f"fluid.vy_temp.data.shape: {fluid.vy_temp.data.shape}")

# Save a copy of the data
vy_temp_copy = fluid.vy_temp.data.clone()
print(f"vy_temp_copy[50, 43, 13] before = {vy_temp_copy[50, 43, 13].item():.6e}")

from fargo3d.hydro.sources import substep1_y

# Call the function
substep1_y(
    fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
    fluid.vy_temp.data, grid, dt,
    G=1.0, MSTAR=1.0, omega_frame=1.0,
    pressure=pressure, potential=potential,
)

vy_temp_id_after = id(fluid.vy_temp.data)
print(f"fluid.vy_temp.data id after: {vy_temp_id_after}")
print(f"Same tensor: {vy_temp_id_before == vy_temp_id_after}")
print(f"vy_temp.data[50, 43, 13] after = {fluid.vy_temp.data[50, 43, 13].item():.6e}")

# Check if it changed from the copy
diff = (fluid.vy_temp.data - vy_temp_copy).abs()
print(f"Max absolute difference from before: {diff.max().item():.6e}")
print(f"Mean absolute difference: {diff.mean().item():.6e}")

# Count non-zero differences
nonzero = (diff > 1e-10).sum().item()
total = diff.numel()
print(f"Non-zero diff cells: {nonzero}/{total}")

# Check the full field stats
print(f"\nFull field stats after substep1_y:")
print(f"  min: {fluid.vy_temp.data.min().item():.6e}")
print(f"  max: {fluid.vy_temp.data.max().item():.6e}")
print(f"  mean: {fluid.vy_temp.data.mean().item():.6e}")
