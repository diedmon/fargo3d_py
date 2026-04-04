"""Test actual resume through p3diso.py --resume, capturing first step_dt."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'examples'))

import numpy as np
import torch

from p3diso import get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

config = get_p3diso_config()
config['PLANETS'] = []
config['NTOT'] = 2        # Just 2 steps
config['NINTERM'] = 100   # No HDF5 output needed

h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"

# Fresh: run 2 steps, capture first step_dt
print("=== FRESH RUN ===")
sim = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(),
                      resume_from=None, output_dir='outputs/test_fresh')
sim.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim)
sim.init_conditions = lambda: init_p3diso_conditions(sim)

# Monkey-patch run to capture first step_dt
original_sources = sim.sources
original_transport = sim.transport
first_step_dt_fresh = None
def capture_sources(dt):
    nonlocal first_step_dt_fresh
    if first_step_dt_fresh is None:
        first_step_dt_fresh = dt
    return original_sources(dt)
sim.sources = capture_sources

ntot = sim.params.get('NTOT', 100)
dt_outer = sim.params.get('DT', 0.04)
print(f"Outer DT = {dt_outer}")

sim.init_conditions()
sim._prepare_initial_boundaries_and_damping()

# Write initial state
sim.write_outputs(0)

# First time step
dtemp = 0.0
if not sim.params.get("STANDARD", False):
    from fargo3d.fargo.algorithm import compute_vmed
    for fluid in sim.fluids:
        fluid.vx_med.data = compute_vmed(fluid.vx.data, sim.grid)
step_dt = sim.compute_cfl()
print(f"FRESH first computed cfl step_dt: {step_dt:.10f}")

# Now test RESUME via the same sim.run() call
print(f"\n=== RESUME RUN ===")
sim2 = HDF5Simulation(config=config, setup_name='p3diso', use_gpu=torch.cuda.is_available(),
                       resume_from=h5_path, output_dir='outputs/test_resume')
sim2.coordinate_system = CoordinateSystem.SPHERICAL
# Don't override init_conditions for resume - load_state handles it
apply_boundary_config(sim2)

sim2._prepare_initial_boundaries_and_damping()

dtemp2 = 0.0
if not sim2.params.get("STANDARD", False):
    from fargo3d.fargo.algorithm import compute_vmed
    for fluid in sim2.fluids:
        fluid.vx_med.data = compute_vmed(fluid.vx.data, sim2.grid)
step_dt2 = sim2.compute_cfl()
print(f"RESUME first computed cfl step_dt: {step_dt2:.10f}")

print(f"\n{'='*40}")
print(f"Fresh:  {step_dt:.10f}")
print(f"Resume: {step_dt2:.10f}")
print(f"Ratio:  {step_dt/step_dt2:.1f}x")
