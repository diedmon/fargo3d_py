import sys
sys.path.insert(0, '.')
from examples.p3diso import HDF5Simulation, init_p3diso_conditions
from fargo3d import CoordinateSystem
from fargo3d.hydro.momenta import compute_all_momenta
from fargo3d.fargo.algorithm import compute_vmed, fargo_step, fargo_shift
import torch

sim = HDF5Simulation(param_file='examples/p3diso_short.par', setup_name='p3diso_test', use_gpu=True)
sim.coordinate_system = CoordinateSystem.SPHERICAL
init_p3diso_conditions(sim, adiabatic=False)

fluid = sim.fluids[0]
nghy = fluid.density.nghy
nghz = fluid.density.nghz
j_mid = nghy + sim.grid.ny // 2
k_mid = nghz + sim.grid.nz // 2

dt = sim.compute_cfl()
print(f'dt = {dt:.6e}')

# Sources step
sim.sources(dt)
print('\nAfter sources:')
print(f'  vx at ({j_mid},{k_mid}): {fluid.vx.data[0, j_mid, k_mid].item():.6f}')
print(f'  vx range: {fluid.vx.data.min().item():.6f} to {fluid.vx.data.max().item():.6f}')

# Compute momenta
compute_all_momenta(fluid, sim.grid, 1.0)
print('\nAfter compute_momenta:')
print(f'  mmx at (0,{j_mid},{k_mid}): {fluid.mmx.data[0, j_mid, k_mid].item():.6e}')

# FARGO step
fargo_step(fluid, sim.grid, dt, 1.0, isothermal=True)
print('\nAfter fargo_step:')
print(f'  vx residual at (0,{j_mid},{k_mid}): {fluid.vx.data[0, j_mid, k_mid].item():.6f}')
print(f'  nshift shape: {fluid.nshift.shape if hasattr(fluid.nshift, "shape") else "scalar"}')
print(f'  nshift range: {fluid.nshift.min().item()} to {fluid.nshift.max().item()}')

# Shift
fargo_shift(fluid, sim.grid, omega_frame=1.0, isothermal=True)
print('\nAfter fargo_shift:')
print(f'  vx at (0,{j_mid},{k_mid}): {fluid.vx.data[0, j_mid, k_mid].item():.6f}')
print(f'  vx range: {fluid.vx.data.min().item():.6f} to {fluid.vx.data.max().item():.6f}')