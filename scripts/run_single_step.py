"""Run simulation for 1 step and compare intermediate values cell-by-cell."""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
from fargo3d.fargo.algorithm import fargo_step
from fargo3d.hydro.sources import (
    substep1_x, substep1_y, substep1_z,
)
from fargo3d.hydro.transport_new import Transport
from fargo3d.hydro.pressure import compute_pressure_iso
from fargo3d.hydro.momenta import new_velocity_x, new_velocity_y, new_velocity_z, compute_all_momenta
from fargo3d.hydro.cfl import compute_cfl
from fargo3d.boundary.ghosts import fill_ghost_cells
from fargo3d.boundary.conditions import apply_boundary_conditions
from examples.p3diso import init_p3diso_conditions, HDF5Simulation, get_p3diso_config, get_boundary_config, apply_boundary_config
from fargo3d import Parameters


def run_single_step_comparison():
    # Create simulation to get proper initialization
    config = get_p3diso_config()
    config['NTOT'] = 1
    config['NINTERM'] = 1
    
    sim = HDF5Simulation(
        config=config,
        setup_name='p3diso',
        use_gpu=torch.cuda.is_available(),
        output_dir=config.get('OUTPUTDIR', 'outputs/p3diso'),
    )
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    apply_boundary_config(sim)
    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic=False)
    
    # Initialize
    sim.init_conditions()
    sim._prepare_initial_boundaries_and_damping()
    
    grid = sim.grid
    fluid = sim.fluids[0]
    dt = 0.314159265359
    
    print("=" * 70)
    print("INITIAL STATE COMPARISON")
    print("=" * 70)
    
    # Read FARGO3D initial state
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    def read_fargo3d_field(output_dir, output_num, field_name):
        filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
        if not os.path.exists(filename):
            return None
        data = np.fromfile(filename, dtype=np.float64)
        nx, ny, nz = 100, 80, 20
        return data.reshape(nx, ny, nz, order='F')
    
    def read_domain_text(output_dir):
        domain_y = []
        with open(os.path.join(output_dir, "domain_y.dat"), 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    domain_y.append(float(line))
        domain_z = []
        with open(os.path.join(output_dir, "domain_z.dat"), 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    domain_z.append(float(line))
        return np.array(domain_y), np.array(domain_z)
    
    c_dens0 = read_fargo3d_field(fargo3d_dir, 0, "dens")
    c_vx0 = read_fargo3d_field(fargo3d_dir, 0, "vx")
    c_vy0 = read_fargo3d_field(fargo3d_dir, 0, "vy")
    c_vz0 = read_fargo3d_field(fargo3d_dir, 0, "vz")
    c_energy0 = read_fargo3d_field(fargo3d_dir, 0, "energy")
    
    domain_y, domain_z = read_domain_text(fargo3d_dir)
    
    # Extract Python active cells
    nghx = fluid.density.nghx
    nghy = fluid.density.nghy
    nghz = fluid.density.nghz
    
    py_dens0 = fluid.density.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    py_vx0 = fluid.vx.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    py_vy0 = fluid.vy.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    py_vz0 = fluid.vz.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    py_energy0 = fluid.energy.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    
    print("\nInitial field comparison (active cells):")
    for name, py, c in [('density', py_dens0, c_dens0), ('vx', py_vx0, c_vx0), ('vy', py_vy0, c_vy0), ('vz', py_vz0, c_vz0), ('energy', py_energy0, c_energy0)]:
        if py is not None and c is not None:
            abs_diff = np.abs(py - c)
            print(f"  {name}: py_mean={np.mean(py):.6e}, c_mean={np.mean(c):.6e}, max_diff={np.max(abs_diff):.6e}")
    
    # Compute pressure
    pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
    fluid.pressure = pressure
    
    # Compute potential
    device = fluid.density.data.device
    dtype = fluid.density.data.dtype
    r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
    potential = -1.0 / r
    fluid.potential = type('obj', (object,), {'data': potential})()
    
    print("\n" + "=" * 70)
    print("STEP 1: SOURCE TERMS")
    print("=" * 70)
    
    # Run source terms
    G = 1.0
    MSTAR = 1.0
    omega_frame = 1.0
    
    substep1_x(
        fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
        fluid.vx_temp.data, grid, dt, omega_frame, pressure, potential
    )
    substep1_y(
        fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
        fluid.vy_temp.data, grid, dt, G, MSTAR, omega_frame, pressure, potential
    )
    substep1_z(
        fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
        fluid.vz_temp.data, grid, dt, pressure, potential, omega_frame
    )
    
    # Extract Python vy_temp, vz_temp after sources
    py_vy_temp = fluid.vy_temp.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    py_vz_temp = fluid.vz_temp.data[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz].cpu().numpy()
    
    print(f"\nPython vy_temp: mean={np.mean(py_vy_temp):.6e}, min={np.min(py_vy_temp):.6e}, max={np.max(py_vy_temp):.6e}")
    print(f"Python vz_temp: mean={np.mean(py_vz_temp):.6e}, min={np.min(py_vz_temp):.6e}, max={np.max(py_vz_temp):.6e}")
    
    # Compute expected FARGO3D vy_temp from source terms only
    # vy_temp = vy + geometric_term + potential_term + pressure_term
    # Let me compute this cell by cell for a few representative cells
    
    print("\n" + "=" * 70)
    print("CELL-BY-CELL SOURCE TERM COMPARISON")
    print("=" * 70)
    
    for j_test in [5, 20, 40, 60, 75]:
        k_test = 10
        i_test = 50
        
        # Python values
        py_vy_t = py_vy_temp[i_test, j_test, k_test]
        py_rho = py_dens0[i_test, j_test, k_test]
        py_vx = py_vx0[i_test, j_test, k_test]
        py_vy = py_vy0[i_test, j_test, k_test]
        
        # FARGO3D values
        c_vy = c_vy0[i_test, j_test, k_test]  # Should be 0
        c_rho = c_dens0[i_test, j_test, k_test]
        c_vx = c_vx0[i_test, j_test, k_test]
        c_energy = c_energy0[i_test, j_test, k_test]
        
        # Grid coordinates
        ymed = (domain_y[1:] + domain_y[:-1]) / 2
        zmed = (domain_z[1:] + domain_z[:-1]) / 2
        
        j_full = j_test + 3  # nghy = 3
        k_full = k_test + 3  # nghz = 3
        
        ymed_j = ymed[j_full]
        ymin_j = domain_y[j_full]
        ymin_jp1 = domain_y[j_full + 1]
        ymin_jm1 = domain_y[j_full - 1]
        zmed_k = zmed[k_full]
        sin_zmed = np.sin(zmed_k)
        
        dy_j = ymin_jp1 - ymin_j
        dy_jm1 = ymin_j - ymin_jm1
        dymed = ymed_j - ymed[j_full - 1]
        
        # Pressure term
        cs = c_energy  # Sound speed
        P_j = c_rho * cs**2
        P_jm1 = c_dens0[i_test, j_test - 1, k_test] * cs**2 if j_test > 0 else P_j
        dp = P_j - P_jm1
        
        # dt_over_rhom
        rho_j = c_rho
        rho_jm1 = c_dens0[i_test, j_test - 1, k_test] if j_test > 0 else c_rho
        dt_over_rhom = 2.0 * dt / (rho_j * dy_j + rho_jm1 * dy_jm1) * dymed
        pressure_grad = dt_over_rhom * dp / dymed  # = 2 * dt * dp / (rho_j * dy_j + rho_jm1 * dy_jm1)
        
        # Geometric term
        vx_j = c_vx
        vx_ip = c_vx0[(i_test + 1) % 100, j_test, k_test]
        vx_jm1 = c_vx0[i_test, j_test - 1, k_test] if j_test > 0 else c_vx
        vx_ipjm1 = c_vx0[(i_test + 1) % 100, j_test - 1, k_test] if j_test > 0 else c_vx
        
        vphi = 0.25 * (vx_j + vx_ip + vx_jm1 + vx_ipjm1) + ymin_j * sin_zmed * omega_frame
        vzz = 0  # All vz are 0 initially
        geometric = (vphi**2 + vzz**2) / ymin_j * dt
        
        # Potential term
        pot_j = -G * MSTAR / ymed_j
        pot_jm1 = -G * MSTAR / ymed[j_full - 1]
        potential_term = (pot_j - pot_jm1) * dt / dymed
        
        # Total vy_temp = vy - pressure_grad + geometric + potential_term
        # Wait, FARGO3D line 243: vy_temp[ll] -= (pot[ll]-pot[llym])*dt/(ymed(j)-ymed(j-1))
        # If pot[j] > pot[j-1] (less negative), then vy_temp -= positive * dt
        # pot is -GM/r, so pot[j] > pot[j-1] means r[j] < r[j-1], which is wrong
        # Actually pot[j] = -GM/r[j] and r increases outward
        # So pot[j] is more negative than pot[j-1] at smaller r
        # Wait, j-1 is inward (smaller r), j is outward (larger r)
        # pot[j] = -GM/r[j] (less negative, closer to 0)
        # pot[j-1] = -GM/r[j-1] (more negative)
        # pot[j] - pot[j-1] > 0
        # vy_temp -= (positive) * dt → negative, which is inward
        
        vy_temp_expected = c_vy - pressure_grad + geometric + potential_term
        
        print(f"\nj={j_test}, k={k_test}:")
        print(f"  Coordinates: ymed={ymed_j:.4f}, ymin={ymin_j:.4f}, sin(zmed)={sin_zmed:.4f}")
        print(f"  Python vy_temp: {py_vy_t:.6e}")
        print(f"  Expected vy_temp: {vy_temp_expected:.6e}")
        print(f"  Contributions:")
        print(f"    pressure_grad: {pressure_grad:.6e}")
        print(f"    geometric: {geometric:.6e}")
        print(f"    potential_term: {potential_term:.6e}")
        print(f"    net: {-pressure_grad + geometric + potential_term:.6e}")
        
        # Check balance
        balance = pressure_grad + potential_term
        print(f"  Balance (pressure + potential): {balance:.6e}")
        print(f"  Geometric: {geometric:.6e}")
        print(f"  Difference: {balance + geometric:.6e}")


if __name__ == "__main__":
    run_single_step_comparison()
