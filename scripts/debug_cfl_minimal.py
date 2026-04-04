"""Minimal test: print actual CFL from the simulation's compute_cfl method for both cases."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import h5py
import torch

from examples.p3diso import get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

config = get_p3diso_config()
config['PLANETS'] = []
config['NTOT'] = 2
config['NINTERM'] = 100

h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

def test_fresh():
    print("=== FRESH ===")
    sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_f')
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    apply_boundary_config(sim)
    sim.init_conditions = lambda: init_p3diso_conditions(sim)
    sim.init_conditions()
    
    fluid = sim.fluids[0]
    sim._prepare_initial_boundaries_and_damping()
    
    # Compute CFL directly
    dt = sim.compute_cfl()
    print(f"  compute_cfl() = {dt:.10f}")
    
    # Check energy
    e = fluid.energy.data
    if hasattr(e, 'cpu'): e_np = e.cpu().numpy()
    else: e_np = e
    print(f"  energy[0,0,0] = {e_np[3,3,3]}")
    print(f"  density[3,3,3] = {fluid.density.data.cpu().numpy()[3,3,3]}")
    return dt

def test_resume():
    print("\n=== RESUME ===")
    sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(), resume_from=None, output_dir='tmp_r')
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    
    # Load state manually
    with h5py.File(h5_path, 'r') as hf:
        fr = sim.fluids[0]
        for dn, fld in [('density', fr.density), ('vx', fr.vx), ('vy', fr.vy), ('vz', fr.vz)]:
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
        
        # Also load energy if present
        if fr.energy is not None and 'energy' in hf['gas']:
            arr = np.array(hf['gas']['energy'])
            fld = fr.energy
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

    sim._prepare_initial_boundaries_and_damping()
    
    fluid = sim.fluids[0]
    
    # Check energy  
    e = fluid.energy.data
    if hasattr(e, 'cpu'): e_np = e.cpu().numpy()
    else: e_np = e
    print(f"  energy[3,3,3] = {e_np[3,3,3]}")
    if hasattr(e_np, 'min'): print(f"  energy min={e_np.min():.6e}, max={e_np.max():.6e}")
    
    # Compute CFL
    dt = sim.compute_cfl()
    print(f"  compute_cfl() = {dt:.10f}")
    
    return dt

dt_f = test_fresh()
dt_r = test_resume()
print(f"\nRatio: {dt_f/dt_r:.1f}x")
