"""Check energy field values directly."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import h5py
import torch

from examples.p3diso import get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

config = get_p3diso_config()
config['PLANETS'] = []

h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

# Check what's in the H5
print("HDF5 energy field (active cells):")
with h5py.File(h5_path, 'r') as hf:
    e_h5 = hf['gas']['energy'][:]
    print(f"  Shape: {e_h5.shape}")
    print(f"  Min: {e_h5.min():.6e}, Max: {e_h5.max():.6e}, Mean: {e_h5.mean():.6e}")
    
    d_h5 = hf['gas']['density'][:]
    print(f"\n  density min: {d_h5.min():.6e}, max: {d_h5.max():.6e}")
    print(f"  vx min: {hf['gas']['vx'][:].min():.6e}, max: {hf['gas']['vx'][:].max():.6e}")

print("\n\n=== Compare energy from fresh init vs HDF5 load ===")

# Fresh run
sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp1')
sim.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim)
sim.init_conditions = lambda: init_p3diso_conditions(sim)
sim.init_conditions()

f = sim.fluids[0]
nghx = f.energy.nghx; nghy = f.energy.nghy; nghz = f.energy.nghz
e_fresh_full = f.energy.data
e_fresh_active = e_fresh_full[nghx:nghx+sim.grid.nx, nghy:nghy+sim.grid.ny, nghz:nghz+sim.grid.nz]
e_fresh_np = e_fresh_active.cpu().numpy() if torch.is_tensor(e_fresh_active) else e_fresh_active
print(f"\nFresh energy (active):  min={e_fresh_np.min():.6e}, max={e_fresh_np.max():.6e}")

# Resume
sim2 = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp2')
sim2.coordinate_system = CoordinateSystem.SPHERICAL
with h5py.File(h5_path, 'r') as hf:
    fr = sim2.fluids[0]
    for dn, fld in [('density', fr.density), ('vx', fr.vx), ('vy', fr.vy), ('vz', fr.vz), ('energy', fr.energy)]:
        arr = np.array(hf['gas'][dn])
        nxh, nyh, nzh = fld.nghx, fld.nghy, fld.nghz
        if torch.is_tensor(fld.data):
            fa = torch.zeros_like(fld.data)
            fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = torch.from_numpy(arr).to(fld.data.device)
        else:
            fa = np.zeros_like(fld.data)
            fa[nxh:nxh+arr.shape[0], nyh:nyh+arr.shape[1], nzh:nzh+arr.shape[2]] = arr
        if nxh > 0: fa[:nxh, :, :] = fa[nxh:nxh+1, :, :]; fa[nxh+arr.shape[0]:, :, :] = fa[nxh+arr.shape[0]-1:nxh+arr.shape[0], :, :]
        if nyh > 0: fa[:, :nyh, :] = fa[:, nyh:nyh+1, :]; fa[:, nyh+arr.shape[1]:, :] = fa[:, nyh+arr.shape[1]-1:nyh+arr.shape[1], :]
        if nzh > 0: fa[:, :, :nzh] = fa[:, :, nzh:nzh+1]; fa[:, :, nzh+arr.shape[2]:] = fa[:, :, nzh+arr.shape[2]-1:nzh+arr.shape[2]]
        fld.data[:] = fa

e_resume = fr.energy.data
e_resume_active = e_resume[nghx:nghx+sim2.grid.nx, nghy:nghy+sim2.grid.ny, nghz:nghz+sim2.grid.nz]
e_resume_np = e_resume_active.cpu().numpy() if torch.is_tensor(e_resume_active) else e_resume_active
print(f"Resume energy (active): min={e_resume_np.min():.6e}, max={e_resume_np.max():.6e}")

print(f"\nRatio fresh/resume: {e_fresh_np.max()/e_resume_np.max():.4f}")
print(f"\nDiff max: {np.abs(e_fresh_np - e_resume_np).max():.6e}")
