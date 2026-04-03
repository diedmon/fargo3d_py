import sys
sys.path.insert(0, '.')
from examples.p3diso import HDF5Simulation, init_p3diso_conditions
from fargo3d import CoordinateSystem
from fargo3d.hydro.transport import _compute_zone_sizes_full, _compute_volumes_and_surfaces_full
from fargo3d.hydro.transport import _vanleer_y_a, _vanleer_y_b, _update_y_exact
import torch
import time

sim = HDF5Simulation(param_file='p3diso_test.par', setup_name='p3diso_test', use_gpu=True)
sim.coordinate_system = CoordinateSystem.SPHERICAL
init_p3diso_conditions(sim, adiabatic=False)

fluid = sim.fluids[0]
field = fluid.density.data.clone()

# Profile individual operations
print("Profiling individual operations (100 calls each):")

# Zone sizes
t0 = time.perf_counter()
for _ in range(100):
    zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(sim.grid)
    cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(sim.grid)
torch.cuda.synchronize()
print(f"  Zone sizes: {(time.perf_counter()-t0)*10:.2f}ms per call")

zone_size_x, zone_size_y, zone_size_z = _compute_zone_sizes_full(sim.grid)
cell_volume, surf_x, surf_y, surf_z = _compute_volumes_and_surfaces_full(sim.grid)

# Van Leer slope
t0 = time.perf_counter()
for _ in range(100):
    slope = _vanleer_y_a(field, zone_size_y)
torch.cuda.synchronize()
print(f"  VanLeer slope: {(time.perf_counter()-t0)*10:.2f}ms per call")

slope = _vanleer_y_a(field, zone_size_y)
vy = fluid.vy_temp.data
dt = 0.01

# Van Leer b
t0 = time.perf_counter()
for _ in range(100):
    qs = _vanleer_y_b(field, slope, vy, zone_size_y, dt)
torch.cuda.synchronize()
print(f"  VanLeer qs: {(time.perf_counter()-t0)*10:.2f}ms per call")

qs = _vanleer_y_b(field, slope, vy, zone_size_y, dt)

# Update
t0 = time.perf_counter()
for _ in range(100):
    _update_y_exact(field, qs, vy, surf_y, cell_volume, dt)
torch.cuda.synchronize()
print(f"  Update: {(time.perf_counter()-t0)*10:.2f}ms per call")

# Check types
print(f"\nzone_size_y type: {type(zone_size_y)}")
print(f"zone_size_y shape: {zone_size_y.shape if hasattr(zone_size_y, 'shape') else 'N/A'}")

# Check if zone sizes are being recomputed each time
print(f"\nzone_size_y is tensor: {torch.is_tensor(zone_size_y)}")
print(f"zone_size_y device: {zone_size_y.device if torch.is_tensor(zone_size_y) else 'N/A'}")