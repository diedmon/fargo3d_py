"""Test that _load_state_from_hdf5 properly restores grid geometry."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import h5py
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'examples'))

from p3diso import get_p3diso_config, HDF5Simulation, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

# Inspect H5 grid
print("HDF5 grid/dz:")
with h5py.File(h5_path, 'r') as f:
    grid_dz_h5 = np.array(f['grid/dz'])
    print(f"  Shape: {grid_dz_h5.shape}, min={grid_dz_h5.min():.8f}, max={grid_dz_h5.max():.8f}")
    print(f"  First 5: {grid_dz_h5[:5]}")
    print(f"  Last 5:  {grid_dz_h5[-5:]}")

# Fresh run grid
config = get_p3diso_config()
config['PLANETS'] = []

sim_f = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_f')
sim_f.coordinate_system = CoordinateSystem.SPHERICAL
from p3diso import init_p3diso_conditions
apply_boundary_config(sim_f)
print(f"\nFresh grid.dz before init_conditions:")
print(f"  Shape: {sim_f.grid.dz.shape}")
print(f"  First 5: {sim_f.grid.dz[:5]}")
print(f"  Last 5:  {sim_f.grid.dz[-5:]}")

# Resume: create same sim, call load_state
print("\nResume:")
sim_r = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_r')
sim_r.coordinate_system = CoordinateSystem.SPHERICAL

print(f"Before load_state, grid.dz:")
print(f"  Shape: {sim_r.grid.dz.shape}")
print(f"  First 5: {sim_r.grid.dz[:5]}")
print(f"  Last 5:  {sim_r.grid.dz[-5:]}")

# Load state
sim_r.load_state(h5_path)

print(f"\nAfter load_state, grid.dz:")
print(f"  Shape: {sim_r.grid.dz.shape}")
print(f"  First 5: {sim_r.grid.dz[:5]}")
print(f"  Last 5:  {sim_r.grid.dz[-5:]}")

# Compare
matched = np.allclose(sim_f.grid.dz, sim_r.grid.dz)
print(f"\nFresh vs Resume grid.dz match: {matched}")
if not matched:
    print(f"  Max diff: {np.abs(sim_f.grid.dz - sim_r.grid.dz).max():.2e}")
    print("  => GRID MISMATCH IS THE CAUSE")
else:
    print("  => Grid matches, something else causes CFL difference")
