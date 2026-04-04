"""Test substep1_y SPHERICAL path in isolation."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np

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

print(f"Coordsys: {grid.coordsys.name}")
print(f"density.shape: {fluid.density.data.shape}")

# Manually compute what the SPHERICAL path should produce
density_full = fluid.density.data
vx_full = fluid.vx.data
vz_full = fluid.vz.data
vy_temp_full = torch.zeros_like(fluid.vy_temp.data)
vy_temp_full.copy_(fluid.vy.data)  # Start with vy=0

pressure_full = compute_pressure_iso(density_full, fluid.energy.data)
device = density_full.device
dtype = density_full.dtype

# Potential
r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
potential_full = -1.0 / r

ymed_full = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
zmed_full = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
ymin_full = torch.tensor(grid.ymin, device=device, dtype=dtype).view(1, -1, 1)
dy_full = ymin_full[:, 1:, :] - ymin_full[:, :-1, :]

j_slice = slice(1, -1)  # [1:85]
k_slice = slice(1, -1)  # [1:25]
vx_xp = torch.roll(vx_full, -1, dims=0)

print(f"\nShapes:")
print(f"  density_full: {density_full.shape}")
print(f"  vx_full: {vx_full.shape}")
print(f"  vy_temp_full: {vy_temp_full.shape}")
print(f"  pressure_full: {pressure_full.shape}")
print(f"  potential_full: {potential_full.shape}")
print(f"  j_slice: [{1}, {-1}) = [1:{85})")
print(f"  k_slice: [{1}, {-1}) = [1:{25})")

# Check what density_full[:, j_slice, k_slice] gives
rho_cur = density_full[:, j_slice, k_slice]
rho_ym = density_full[:, :-2, k_slice]
dy_cur = dy_full[:, 1:-1, :]
dy_prev = dy_full[:, :-2, :]

print(f"\n  rho_cur.shape: {rho_cur.shape}")
print(f"  rho_ym.shape: {rho_ym.shape}")
print(f"  dy_cur.shape: {dy_cur.shape}")
print(f"  dy_prev.shape: {dy_prev.shape}")

# dt_over_rhom
dt_over_rhom = 2.0 * dt / (rho_cur * dy_cur + rho_ym * dy_prev + 1e-30)
print(f"  dt_over_rhom.shape: {dt_over_rhom.shape}")

# Pressure gradient
print(f"\n  pressure_full[:, j_slice, k_slice].shape: {pressure_full[:, j_slice, k_slice].shape}")
print(f"  pressure_full[:, :-2, k_slice].shape: {pressure_full[:, :-2, k_slice].shape}")

# Geometric term
vphi = 0.25 * (
    vx_full[:, j_slice, k_slice]
    + vx_xp[:, j_slice, k_slice]
    + vx_full[:, :-2, k_slice]
    + vx_xp[:, :-2, k_slice]
)
print(f"\n  vphi.shape: {vphi.shape}")
print(f"  ymin_full[:, 1:-2, :].shape: {ymin_full[:, 1:-2, :].shape}")
print(f"  zmed_full[:, :, 1:-1].shape: {zmed_full[:, :, 1:-1].shape}")

# Check values at a specific cell
# Active cell j=40, k=10 maps to full indices j=43, k=13
# j_slice = [1:85], so j=43 maps to index 43 in the slice
# k_slice = [1:25], so k=13 maps to index 13 in the slice
print(f"\nVphi at cell [50, 43, 13]:")
print(f"  vx_full[50, 43, 13] = {vx_full[50, 43, 13].item():.6e}")
print(f"  vx_xp[50, 43, 13] = {vx_xp[50, 43, 13].item():.6e}")
print(f"  vx_full[50, 41, 13] = {vx_full[50, 41, 13].item():.6e}")
print(f"  vx_xp[50, 41, 13] = {vx_xp[50, 41, 13].item():.6e}")

vphi_val = 0.25 * (
    vx_full[50, 43, 13].item() + vx_xp[50, 43, 13].item() +
    vx_full[50, 41, 13].item() + vx_xp[50, 41, 13].item()
)
print(f"  vphi_base = {vphi_val:.6e}")

ymin_val = grid.ymin[43]
sin_zmed = np.sin(grid.zmed[13])
frame_term = ymin_val * sin_zmed * 1.0
print(f"  ymin[43] = {ymin_val:.4f}")
print(f"  sin(zmed[13]) = {sin_zmed:.4f}")
print(f"  frame_term = {frame_term:.4f}")

vphi_total = vphi_val + frame_term
print(f"  vphi_total = {vphi_total:.6e}")
print(f"  geometric_term = vphi^2/ymin*dt = {vphi_total**2/ymin_val*dt:.6e}")

# Check what the actual vphi tensor has at this location
vphi_at_cell = vphi[50, 42, 12].item()  # j=43-1=42 in slice, k=13-1=12 in slice
print(f"\n  vphi tensor at [50, 42, 12] = {vphi_at_cell:.6e}")
print(f"  vphi tensor [50, 42, 12] should equal vphi_base = {vphi_val:.6e}")

# Now check the frame term addition
expected_vphi_after = vphi_val + frame_term
actual_vphi_after = vphi_at_cell + frame_term
print(f"\n  After frame term: expected = {expected_vphi_after:.6e}")
print(f"  geometric would be = {expected_vphi_after**2/ymin_val*dt:.6e}")

# Now actually apply the geometric term and check
vy_temp_full[:, j_slice, k_slice].copy_(fluid.vy.data[:, j_slice, k_slice])  # reset to 0

# Apply pressure gradient first
vy_temp_full[:, j_slice, k_slice] -= dt_over_rhom * (
    pressure_full[:, j_slice, k_slice] - pressure_full[:, :-2, k_slice]
)

# Apply geometric term
vphi = 0.25 * (
    vx_full[:, j_slice, k_slice]
    + vx_xp[:, j_slice, k_slice]
    + vx_full[:, :-2, k_slice]
    + vx_xp[:, :-2, k_slice]
)
vphi = vphi + ymin_full[:, 1:-2, :] * torch.sin(zmed_full[:, :, 1:-1]) * 1.0

vzz = 0.25 * (
    vz_full[:, j_slice, k_slice]
    + vz_full[:, j_slice, 2:]
    + vz_full[:, :-2, k_slice]
    + vz_full[:, :-2, 2:]
)

print(f"\n  vphi at [50, 42, 12] after frame term = {vphi[50, 42, 12].item():.6e}")
print(f"  vzz at [50, 42, 12] = {vzz[50, 42, 12].item():.6e}")

vy_temp_full[:, j_slice, k_slice] += dt * (
    vphi * vphi + vzz * vzz
) / ymin_full[:, 1:-2, :]

print(f"\n  vy_temp_full at [50, 43, 13] AFTER = {vy_temp_full[50, 43, 13].item():.6e}")
print(f"  Should be ~ -pressure_grad + geometric = {(vphi_val+frame_term)**2/ymin_val*dt:.6e}")
