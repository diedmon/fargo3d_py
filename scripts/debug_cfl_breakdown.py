"""Diagnose WHICH CFL sub-component differs between fresh and resume."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import h5py
import torch
from fargo3d.fargo.algorithm import compute_vmed

torch.set_float32_matmul_precision('high')

def compute_cfl_breakdown(density, vx, vy, vz, energy, grid, vx_med, params):
    """Break down CFL computation to find the dominant constraint."""
    from fargo3d.hydro.cfl import compute_cfl, CVNR
    
    isothermal = not params.get("ADIABATIC", False)
    cfl_factor = params.get('CFL', 0.5)
    gamma = params.get('GAMMA', 5.0/3.0)
    viscosity = params.get('NU', 0.0)
    cs_param = params.get('CS', 1.0)
    
    nghx = grid.nghx; nghy = grid.nghy; nghz = grid.nghz
    has_ghost = (density.shape[1] > grid.ny) or (density.shape[2] > grid.nz)
    
    if has_ghost:
        density_a = density[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vx_a = vx[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vy_a = vy[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        vz_a = vz[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        if energy is not None:
            energy_a = energy[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        else:
            energy_a = None
        if vx_med is not None and (vx_med.shape[0] > grid.ny or vx_med.shape[1] > grid.nz):
            vx_med_a = vx_med[nghy:nghy+grid.ny, nghz:nghz+grid.nz]
        else:
            vx_med_a = vx_med
    else:
        density_a, vx_a, vy_a, vz_a = density, vx, vy, vz
        energy_a = energy
        vx_med_a = vx_med
    
    # Convert to float32 tensors
    if not torch.is_tensor(density_a):
        density_a = torch.tensor(density_a, dtype=torch.float32)
    if not torch.is_tensor(vx_a):
        vx_a = torch.tensor(vx_a, dtype=torch.float32)
    if not torch.is_tensor(vy_a):
        vy_a = torch.tensor(vy_a, dtype=torch.float32)
    if not torch.is_tensor(vz_a):
        vz_a = torch.tensor(vz_a, dtype=torch.float32)
    if energy_a is not None and not torch.is_tensor(energy_a):
        energy_a = torch.tensor(energy_a, dtype=torch.float32)
    
    # Sound speed field
    if energy_a is not None:
        if isothermal:
            cs_field = energy_a  # Locally isothermal: energy stores cs
        else:
            cs_field = torch.sqrt(gamma * (gamma - 1) * energy_a / (density_a + 1e-30))
    else:
        cs_field = cs_param * torch.ones_like(density_a)
    
    print(f"  cs_field range: [{cs_field.min():.6e}, {cs_field.max():.6e}]")
    print(f"  cs_field mean:  {cs_field.mean():.6e}")
    print(f"  density range:  [{density_a.min():.6e}, {density_a.max():.6e}]")
    print(f"  density mean:   {density_a.mean():.6e}")
    
    # Compare with fresh: energy field stats
    if energy_a is not None:
        print(f"  energy field range: [{energy_a.min():.6e}, {energy_a.max():.6e}]")
        print(f"  energy field mean:  {energy_a.mean():.6e}")
    
    # Build cell sizes
    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    ymed = torch.tensor(ymed_active, device=density_a.device, dtype=torch.float64)
    dx_grid = grid.dx
    
    device = density_a.device
    dtype = density_a.dtype
    
    if grid.coordsys.name == "SPHERICAL":
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        zmed = torch.tensor(zmed_active, device=device, dtype=torch.float64)
        dx_3d = torch.tensor(dx_grid, device=device, dtype=torch.float32).view(-1, 1, 1) * ymed.view(1, -1, 1).to(torch.float32) * torch.sin(zmed.view(1, 1, -1)).to(torch.float32)
    elif grid.coordsys.name == "CYLINDRICAL":
        dx_3d = torch.tensor(dx_grid, device=device, dtype=torch.float32).view(-1, 1, 1) * ymed.view(1, -1, 1).to(torch.float32)
    else:
        dx_3d = torch.tensor(dx_grid, device=device, dtype=torch.float32).view(-1, 1, 1)
    
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz
    dy_3d = torch.tensor(dy_active, device=device, dtype=torch.float32).view(1, -1, 1)
    dz_3d = torch.tensor(dz_active, device=device, dtype=torch.float32).view(1, 1, -1)
    
    mindx = np.min(dx_grid)
    
    # cfl1: sound speed
    cfl1_x = cs_field / dx_3d
    cfl1_y = cs_field / dy_3d
    cfl1_z = cs_field / dz_3d
    cfl1 = torch.maximum(torch.maximum(cfl1_x, cfl1_y), cfl1_z)
    print(f"  cfl1 max (sound):  {cfl1.max():.4f}")
    print(f"  cfl1 max location: X={cfl1_x.argmax()//dy_3d.shape[-1]//dz_3d.shape[-1]}, Y={(cfl1_x.argmax()//dz_3d.shape[-1])%dz_3d.shape[-1]}, Z={cfl1_x.argmax()%dz_3d.shape[-1]}")
    print(f"    cfl1_x max: {cfl1_x.max():.4f}, cfl1_y max: {cfl1_y.max():.4f}, cfl1_z max: {cfl1_z.max():.4f}")
    
    # cfl2: X velocity
    if vx_med_a is not None:
        if not torch.is_tensor(vx_med_a):
            vx_med_a = torch.tensor(vx_med_a, device=device, dtype=torch.float32)
        vx_residual = vx_a - vx_med_a.view(1, vx_med_a.shape[0], vx_med_a.shape[1])
        vx_shifted = torch.roll(vx_residual, -1, dims=0)
        vx_max = torch.maximum(torch.abs(vx_residual), torch.abs(vx_shifted))
        cfl2 = vx_max / dx_3d
    else:
        vx_shifted = torch.roll(vx_a, -1, dims=0)
        vx_max = torch.maximum(torch.abs(vx_a), torch.abs(vx_shifted))
        cfl2 = vx_max / dx_3d
    print(f"  cfl2 max (vx):     {cfl2.max():.4f}")
    
    # cfl3: Y velocity
    vy_shifted = torch.roll(vy_a, -1, dims=1)
    vy_max = torch.maximum(torch.abs(vy_a), torch.abs(vy_shifted))
    cfl3 = vy_max / dy_3d
    print(f"  cfl3 max (vy):     {cfl3.max():.4f}")
    
    # cfl4: Z velocity
    vz_shifted = torch.roll(vz_a, -1, dims=2)
    vz_max = torch.maximum(torch.abs(vz_a), torch.abs(vz_shifted))
    cfl4 = vz_max / dz_3d
    print(f"  cfl4 max (vz):     {cfl4.max():.4f}")
    
    # cfl5: velocity differences
    vx_full_shifted = torch.roll(vx_a, -1, dims=0)
    dvx = torch.abs(vx_full_shifted - vx_a) / dx_3d
    dvy = torch.abs(vy_shifted - vy_a) / dy_3d
    dvz = torch.abs(vz_shifted - vz_a) / dz_3d
    cfl5 = torch.maximum(torch.maximum(dvx, dvy), dvz) * 4.0 * CVNR
    print(f"  cfl5 max (vel diff): {cfl5.max():.4f}")
    print(f"    dvx max: {dvx.max():.6f}, dvy max: {dvy.max():.6f}, dvz max: {dvz.max():.6f}")
    
    # cfl7: viscosity
    cfl7 = torch.zeros_like(cfl1)
    
    cfl_sum_sq = cfl1**2 + cfl2**2 + cfl3**2 + cfl4**2 + cfl5**2 + cfl7**2
    dt_per_cell = cfl_factor / torch.sqrt(cfl_sum_sq + 1e-30)
    dt = torch.min(dt_per_cell).item()
    
    # Find the limiting cell
    min_loc = torch.argmin(dt_per_cell).item()
    cx = min_loc // (dz_3d.shape[-2] * dz_3d.shape[-1])
    cy = (min_loc // dz_3d.shape[-1]) % dz_3d.shape[-2]
    cz = min_loc % dz_3d.shape[-1]
    print(f"  Min dt cell: ({cx}, {cy}, {cz})")
    print(f"    At min cell: cfl1={cfl1.flatten()[min_loc]:.6f}, cfl2={cfl2.flatten()[min_loc]:.6f}, cfl3={cfl3.flatten()[min_loc]:.6f}, cfl4={cfl4.flatten()[min_loc]:.6f}, cfl5={cfl5.flatten()[min_loc]:.6f}")
    
    # Dominant term at limiting cell
    terms = {'cfl1': cfl1.flatten()[min_loc].item(), 'cfl2': cfl2.flatten()[min_loc].item(),
             'cfl3': cfl3.flatten()[min_loc].item(), 'cfl4': cfl4.flatten()[min_loc].item(),
             'cfl5': cfl5.flatten()[min_loc].item()}
    dominant = max(terms, key=terms.get)
    print(f"  Dominant term at limiting cell: {dominant} = {terms[dominant]:.6f}")
    
    return dt


print("=" * 60)
print("BREAKDOWN: FRESH RUN")
print("=" * 60)

from examples.p3diso import get_p3diso_config, HDF5Simulation, init_p3diso_conditions, apply_boundary_config
from fargo3d.core.grid import CoordinateSystem

config = get_p3diso_config()
config['PLANETS'] = []

sim = HDF5Simulation(
    config=config, setup_name='p3diso',
    use_gpu=torch.cuda.is_available(), resume_from=None,
    output_dir='outputs/p3diso_diag'
)
sim.coordinate_system = CoordinateSystem.SPHERICAL
apply_boundary_config(sim)
sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic=False)
sim.init_conditions()

fluid = sim.fluids[0]
vx_med = compute_vmed(fluid.vx.data, sim.grid)
dt1 = compute_cfl_breakdown(fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
                              fluid.energy.data if fluid.energy is not None else None,
                              sim.grid, vx_med, sim.params)
print(f"\n  OVERALL dt (fresh): {dt1:.10f}")


print("\n" + "=" * 60)
print("BREAKDOWN: RESUME (from HDF5)")
print("=" * 60)

sim2 = HDF5Simulation(
    config=config, setup_name='p3diso',
    use_gpu=torch.cuda.is_available(), resume_from=None,
    output_dir='outputs/p3diso_diag2'
)
sim2.coordinate_system = CoordinateSystem.SPHERICAL

# Manually load H5 state
h5_path = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso\output00000.h5"
with h5py.File(h5_path, 'r') as f:
    fluid2 = sim2.fluids[0]
    for dname, field in [('density', fluid2.density), ('vx', fluid2.vx),
                          ('vy', fluid2.vy), ('vz', fluid2.vz)]:
        arr = np.array(f['gas'][dname])
        nghx, nghy, nghz = field.nghx, field.nghy, field.nghz
        if torch.is_tensor(field.data):
            full_arr = torch.zeros_like(field.data)
            full_arr[nghx:nghx+arr.shape[0], nghy:nghy+arr.shape[1], nghz:nghz+arr.shape[2]] = \
                torch.from_numpy(arr).to(field.data.device)
        else:
            full_arr = np.zeros_like(field.data)
            full_arr[nghx:nghx+arr.shape[0], nghy:nghy+arr.shape[1], nghz:nghz+arr.shape[2]] = arr
        
        # Fill ghosts (copy from nearest active)
        if nghx > 0:
            full_arr[:nghx, :, :] = full_arr[nghx:nghx+1, :, :]
            full_arr[nghx+arr.shape[0]:, :, :] = full_arr[nghx+arr.shape[0]-1:nghx+arr.shape[0], :, :]
        if nghy > 0:
            full_arr[:, :nghy, :] = full_arr[:, nghy:nghy+1, :]
            full_arr[:, nghy+arr.shape[1]:, :] = full_arr[:, nghy+arr.shape[1]-1:nghy+arr.shape[1], :]
        if nghz > 0:
            full_arr[:, :, :nghz] = full_arr[:, :, nghz:nghz+1]
            full_arr[:, :, nghz+arr.shape[2]:] = full_arr[:, :, nghz+arr.shape[2]-1:nghz+arr.shape[2]]
        
        field.data[:] = full_arr

# Also handle energy
if sim2.fluids[0].energy is not None and 'energy' in f['gas']:
    arr = np.array(f['gas']['energy'])
    fld = sim2.fluids[0].energy
    nghx, nghy, nghz = fld.nghx, fld.nghy, fld.nghz
    if torch.is_tensor(fld.data):
        full_arr = torch.zeros_like(fld.data)
        full_arr[nghx:nghx+arr.shape[0], nghy:nghy+arr.shape[1], nghz:nghz+arr.shape[2]] = \
            torch.from_numpy(arr).to(fld.data.device)
    else:
        full_arr = np.zeros_like(fld.data)
        full_arr[nghx:nghx+arr.shape[0], nghy:nghy+arr.shape[1], nghz:nghz+arr.shape[2]] = arr
    if nghx > 0:
        full_arr[:nghx, :, :] = full_arr[nghx:nghx+1, :, :]
        full_arr[nghx+arr.shape[0]:, :, :] = full_arr[nghx+arr.shape[0]-1:nghx+arr.shape[0], :, :]
    if nghy > 0:
        full_arr[:, :nghy, :] = full_arr[:, nghy:nghy+1, :]
        full_arr[:, nghy+arr.shape[1]:, :] = full_arr[:, nghy+arr.shape[1]-1:nghy+arr.shape[1], :]
    if nghz > 0:
        full_arr[:, :, :nghz] = full_arr[:, :, nghz:nghz+1]
        full_arr[:, :, nghz+arr.shape[2]:] = full_arr[:, :, nghz+arr.shape[2]-1:nghz+arr.shape[2]]
    fld.data[:] = full_arr

sim2._prepare_initial_boundaries_and_damping()

fluid2 = sim2.fluids[0]
vx_med2 = compute_vmed(fluid2.vx.data, sim2.grid)
dt2 = compute_cfl_breakdown(fluid2.density.data, fluid2.vx.data, fluid2.vy.data, fluid2.vz.data,
                              fluid2.energy.data if fluid2.energy is not None else None,
                              sim2.grid, vx_med2, sim2.params)
print(f"\n  OVERALL dt (resume): {dt2:.10f}")

print(f"\n  Ratio: {dt1/dt2:.1f}x")

# Direct comparison of energy field
print("\n" + "=" * 60)
print("ENERGY FIELD COMPARISON")
print("=" * 60)
e1 = fluid.energy.data
e2 = fluid2.energy.data
if e1 is not None and e2 is not None:
    e1_np = e1.cpu().numpy() if torch.is_tensor(e1) else e1
    e2_np = e2.cpu().numpy() if torch.is_tensor(e2) else e2
    diff = np.abs(e1_np - e2_np)
    print(f"  E_fresh  range: [{e1_np.min():.6e}, {e1_np.max():.6e}], mean={e1_np.mean():.6e}")
    print(f"  E_resume range: [{e2_np.min():.6e}, {e2_np.max():.6e}], mean={e2_np.mean():.6e}")
    print(f"  Max |diff|: {diff.max():.6e}, mean diff: {diff.mean():.6e}")
    
    nghx, nghy, nghz = fluid.density.nghx, fluid.density.nghy, fluid.density.nghz
    e1_active = e1_np[nghx:nghx+fluid.density.nx, nghy:nghy+fluid.density.ny, nghz:nghz+fluid.density.nz]
    e2_active = e2_np[nghx:nghx+fluid2.density.nx, nghy:nghy+fluid2.density.ny, nghz:nghz+fluid2.density.nz]
    diff_active = np.abs(e1_active - e2_active)
    print(f"  Active cell max |diff|: {diff_active.max():.6e}")
