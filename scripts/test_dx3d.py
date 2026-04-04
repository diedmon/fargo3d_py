"""Quick check: dump CFL dx_3d min from both cases."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'examples'))

import numpy as np
import torch
import h5py

from p3diso import get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

config = get_p3diso_config()
config['PLANETS'] = []
h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

# Check what's in H5: grid/dx length
print("HDF5 grid/dx:")
with h5py.File(h5_path, 'r') as f:
    dx_h5 = np.array(f['grid/dx'])
    print(f"  length: {len(dx_h5)}, min={dx_h5.min():.8f}, max={dx_h5.max():.8f}")

# Fresh
print("\nFRESH:")
sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_f')
sim.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim)
print(f"  grid.nx={sim.grid.nx}, nghx={sim.grid.nghx}")
print(f"  grid.dx len={len(sim.grid.dx)}")
print(f"  grid.dx[:3]={sim.grid.dx[:3]}")

# Resume
print("\nRESUME:")
sim2 = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_r')
sim2.coordinate_system = CoordinateSystem.SPHERICAL
sim2.load_state(h5_path)
print(f"  grid.nx={sim2.grid.nx}, nghx={sim2.grid.nghx}")
print(f"  grid.dx len={len(sim2.grid.dx)}")
print(f"  grid.dx[:3]={sim2.grid.dx[:3]}")

# Now test actual CFL
print("\n\n=== CFL dx_3d computation ===")
sim.init_conditions = lambda: init_p3diso_conditions(sim)
sim.init_conditions()
sim._prepare_initial_boundaries_and_damping()

sim2._prepare_initial_boundaries_and_damping()

# Compute dx_3d as CFL does
for label, grd, nghx, nghy, nghz in [
    ("FRESH", sim.grid, sim.grid.nghx, sim.grid.nghy, sim.grid.nghz),
    ("RESUME", sim2.grid, sim2.grid.nghx, sim2.grid.nghy, sim2.grid.nghz),
]:
    print(f"\n{label}:")
    print(f"  nghx={nghx}, nghy={nghy}, nghz={nghz}")
    print(f"  grid.nx={grd.nx}, grid.ny={grd.ny}, grid.nz={grd.nz}")
    print(f"  grid.dx len={len(grd.dx)}")
    print(f"  grid.ymed len={len(grd.ymed)}")
    print(f"  grid.zmed len={len(grd.zmed)}")

    ymed_active = grd.ymed[nghy:nghy + grd.ny] if len(grd.ymed) > grd.ny else grd.ymed
    print(f"  ymed_active len={len(ymed_active)}, first 3: {ymed_active[:3]}")

    zmed_active = grd.zmed[nghz:nghz + grd.nz] if len(grd.zmed) > grd.nz else grd.zmed
    print(f"  zmed_active len={len(zmed_active)}, first 3: {zmed_active[:3]}")

    import math
    sin_min = math.sin(zmed_active[0])
    dx0 = grd.dx[0] if hasattr(grd.dx, '__getitem__') else grd.dx
    y0 = ymed_active[0]
    dx_3d_min = dx0 * y0 * sin_min
    print(f"  dx[0]={dx0}, ymed[0]={y0}, sin(zmed[0])={sin_min:.6f}")
    print(f"  dx_3d_min = {dx0} * {y0} * {sin_min:.6f} = {dx_3d_min:.8f}")
