"""
Diagnostic script to trace source term computations step-by-step.
This isolates where vy/vz divergence begins by comparing intermediate values.
"""

import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
from fargo3d.hydro.sources import substep1_y, substep1_z


def read_fargo3d_field(output_dir, output_num, field_name):
    """Read FARGO3D binary output."""
    filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
    if not os.path.exists(filename):
        return None
    data = np.fromfile(filename, dtype=np.float64)
    nx, ny, nz = 100, 80, 20
    return data.reshape(nx, ny, nz, order='F')


def setup_grid_and_fluid():
    """Setup grid and fluid matching p3diso parameters."""
    # p3diso parameters from variables.par
    nx, ny, nz = 100, 80, 20
    omega_frame = 1.0
    aspect_ratio = 0.05
    sigma0 = 0.00063661977237
    sigma_slope = 1.0
    flaring_index = 0.5
    gamma = 1.66666667
    
    # Grid boundaries
    xmin = -np.pi
    xmax = np.pi
    ymin = 0.6
    ymax = 1.5
    zmin = 1.4207963267949
    zmax = 1.5707963267949
    
    grid = Grid(
        nx=nx, ny=ny, nz=nz,
        coordsys=CoordinateSystem.SPHERICAL,
        xmin_val=xmin, xmax=xmax,
        ymin_val=ymin, ymax=ymax,
        zmin_val=zmin, zmax=zmax,
        spacing_x="uniform",
        spacing_y="uniform",
        spacing_z="uniform",
        nghx=0,
        nghy=3,
        nghz=3,
    )
    
    # Create fluid with initial conditions matching p3diso
    fluid = Fluid(grid, "gas", GAS)
    
    # Initialize density (Sigma = Sigma0 * r^(-SIGMASLOPE))
    # In spherical, ymed is radial coordinate r
    r = grid.ymed[grid.nghy:grid.nghy+grid.ny]  # Active radial cells
    sigma = sigma0 * r**(-sigma_slope)
    
    # Scale by aspect ratio and flaring for 3D density
    # rho = Sigma / (H * 2*pi) where H = aspect_ratio * r * r^flaring_index
    H = aspect_ratio * r * r**flaring_index
    
    # Create 3D density field (include ghost cells)
    density = np.zeros((grid.nx + 2*grid.nghx, grid.ny + 2*grid.nghy, grid.nz + 2*grid.nghz))
    for k in range(grid.nz + 2*grid.nghz):
        z = grid.zmed[k]
        for j in range(grid.ny + 2*grid.nghy):
            r_j = grid.ymed[j]
            H_j = aspect_ratio * r_j * r_j**flaring_index
            sigma_j = sigma0 * r_j**(-sigma_slope)
            # Gaussian vertical profile
            z_offset = z - np.pi/2  # Midplane at pi/2
            density[:, j, k] = sigma_j / (np.sqrt(2*np.pi) * H_j) * np.exp(-z_offset**2 / (2*H_j**2))
    
    fluid.density = torch.tensor(density, dtype=torch.float32)
    
    # Initialize velocities
    vx = np.zeros_like(density)
    vy = np.zeros_like(density)
    vz = np.zeros_like(density)
    
    # vx = Keplerian velocity minus frame rotation
    # v_phi = sqrt(GM/r) - OMEGAFRAME * r
    # In p3diso: vx = -OMEGAFRAME * r (azimuthal velocity in rotating frame)
    G = 1.0
    M = 1.0
    for j in range(grid.ny + 2*grid.nghy):
        r_j = grid.ymed[j]
        # Keplerian: v_k = sqrt(GM/r)
        # In rotating frame: vx = -(v_k - omega_frame * r) * sin(theta)
        vx[:, j, :] = -omega_frame * r_j  # Simple approximation
    
    fluid.vx = torch.tensor(vx, dtype=torch.float32)
    fluid.vy = torch.tensor(vy, dtype=torch.float32)
    fluid.vz = torch.tensor(vz, dtype=torch.float32)
    
    # Initialize energy (isothermal: E = P/(gamma-1) = rho*cs^2/(gamma-1))
    # cs = aspect_ratio * r * r^flaring_index * omega_k
    # For isothermal: pressure = rho * cs^2
    cs2 = np.zeros_like(density)
    for j in range(grid.ny + 2*grid.nghy):
        r_j = grid.ymed[j]
        H_j = aspect_ratio * r_j * r_j**flaring_index
        omega_k = np.sqrt(G * M / r_j**3)
        cs2[:, j, :] = H_j**2 * omega_k**2
    
    pressure = density * cs2
    fluid.pressure = torch.tensor(pressure, dtype=torch.float32)
    
    return grid, fluid


def trace_source_terms_step0():
    """Trace source term computation at step 0."""
    print("=" * 70)
    print("TRACING SOURCE TERMS AT STEP 0")
    print("=" * 70)
    
    grid, fluid = setup_grid_and_fluid()
    
    # Read FARGO3D initial state
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    c_density = read_fargo3d_field(fargo3d_dir, 0, "dens")
    c_vx = read_fargo3d_field(fargo3d_dir, 0, "vx")
    c_vy = read_fargo3d_field(fargo3d_dir, 0, "vy")
    c_vz = read_fargo3d_field(fargo3d_dir, 0, "vz")
    
    print("\nInitial field comparison:")
    print(f"Python density shape: {fluid.density.shape}")
    print(f"FARGO3D density shape: {c_density.shape}")
    
    # Compare initial vy, vz (should be ~0)
    py_vy_active = fluid.vy[grid.nghx:grid.nghx+grid.nx, grid.nghy:grid.nghy+grid.ny, grid.nghz:grid.nghz+grid.nz].numpy()
    py_vz_active = fluid.vz[grid.nghx:grid.nghx+grid.nx, grid.nghy:grid.nghy+grid.ny, grid.nghz:grid.nghz+grid.nz].numpy()
    
    print(f"\nInitial vy comparison:")
    print(f"  Python vy (active): mean={np.mean(py_vy_active):.6e}, max={np.max(np.abs(py_vy_active)):.6e}")
    print(f"  FARGO3D vy: mean={np.mean(c_vy):.6e}, max={np.max(np.abs(c_vy)):.6e}")
    
    print(f"\nInitial vz comparison:")
    print(f"  Python vz (active): mean={np.mean(py_vz_active):.6e}, max={np.max(np.abs(py_vz_active)):.6e}")
    print(f"  FARGO3D vz: mean={np.mean(c_vz):.6e}, max={np.max(np.abs(c_vz)):.6e}")
    
    # Create temp velocity fields
    vy_temp = torch.zeros_like(fluid.vy)
    vz_temp = torch.zeros_like(fluid.vz)
    
    # Time step from variables.par
    dt = 0.314159265359
    
    # Call substep1_y with tracing
    print("\n" + "=" * 70)
    print("TRACING SUBSTEP1_Y (Y momentum source terms)")
    print("=" * 70)
    
    substep1_y(
        fluid.density, fluid.vx, fluid.vy, fluid.vz,
        vy_temp, grid, dt,
        omega_frame=grid.omega_frame if hasattr(grid, 'omega_frame') else 1.0,
        pressure=fluid.pressure,
    )
    
    vy_temp_active = vy_temp[grid.nghx:grid.nghx+grid.nx, grid.nghy:grid.nghy+grid.ny, grid.nghz:grid.nghz+grid.nz].numpy()
    
    print(f"\nAfter substep1_y:")
    print(f"  vy_temp (active): mean={np.mean(vy_temp_active):.6e}")
    print(f"  vy_temp (active): min={np.min(vy_temp_active):.6e}, max={np.max(vy_temp_active):.6e}")
    
    # Check specific interior cells
    print("\nSample cells (i=50, j=40, k=10):")
    i, j, k = 50, 40, 10
    print(f"  Python vy_temp: {vy_temp_active[i, j, k]:.6e}")
    
    # Calculate expected geometric term for this cell
    r = grid.ymed[grid.nghy + j]
    theta = grid.zmed[grid.nghz + k]
    omega_frame = 1.0
    
    # Geometric term: (vphi^2 + vzz^2) / r * dt
    # vphi = 0.25*(vx[i,j,k] + vx[i+1,j,k] + vx[i,j-1,k] + vx[i+1,j-1,k]) + r*sin(theta)*omega_frame
    vx_val = fluid.vx[i, grid.nghy+j, grid.nghz+k].item()
    vphi_approx = vx_val + r * np.sin(theta) * omega_frame
    geometric_term = vphi_approx**2 / r * dt
    
    print(f"  Expected geometric contribution (approx): {geometric_term:.6e}")
    print(f"  r={r:.4f}, theta={theta:.4f}, sin(theta)={np.sin(theta):.4f}")
    
    return grid, fluid, vy_temp, vz_temp


def trace_fargo3d_values():
    """Read FARGO3D outputs and analyze vy/vz evolution."""
    print("\n" + "=" * 70)
    print("FARGO3D OUTPUT ANALYSIS")
    print("=" * 70)
    
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    vy0 = read_fargo3d_field(fargo3d_dir, 0, "vy")
    vy1 = read_fargo3d_field(fargo3d_dir, 1, "vy")
    vz0 = read_fargo3d_field(fargo3d_dir, 0, "vz")
    vz1 = read_fargo3d_field(fargo3d_dir, 1, "vz")
    
    if vy0 is None or vy1 is None:
        print("Could not read FARGO3D outputs")
        return
    
    print("\nFARGO3D vy evolution from step 0 to 1:")
    print(f"  vy0: mean={np.mean(vy0):.6e}, max={np.max(np.abs(vy0)):.6e}")
    print(f"  vy1: mean={np.mean(vy1):.6e}, max={np.max(np.abs(vy1)):.6e}")
    
    vy_diff = vy1 - vy0
    print(f"  vy change: mean={np.mean(vy_diff):.6e}, max={np.max(np.abs(vy_diff)):.6e}")
    
    # Check specific cell
    i, j, k = 50, 40, 10
    print(f"\n  Cell (50, 40, 10):")
    print(f"    vy0 = {vy0[i,j,k]:.6e}")
    print(f"    vy1 = {vy1[i,j,k]:.6e}")
    print(f"    change = {vy_diff[i,j,k]:.6e}")
    
    # Read density and pressure for this cell
    dens0 = read_fargo3d_field(fargo3d_dir, 0, "dens")
    vx0 = read_fargo3d_field(fargo3d_dir, 0, "vx")
    
    if dens0 is not None:
        print(f"\n  Cell (50, 40, 10) initial state:")
        print(f"    density = {dens0[i,j,k]:.6e}")
        print(f"    vx = {vx0[i,j,k]:.6e}")
    
    # Compute expected geometric term
    r = 0.6 + (1.5-0.6)/80 * (j + 0.5)  # Approximate r at j=40
    theta_min = 1.4207963267949
    theta_max = 1.5707963267949
    theta = theta_min + (theta_max - theta_min)/20 * (k + 0.5)
    
    omega_frame = 1.0
    dt = 0.314159265359
    
    # vphi approximation
    vphi = vx0[i,j,k] + r * np.sin(theta) * omega_frame
    geometric = vphi**2 / r * dt
    
    print(f"\n  Expected geometric term (approx):")
    print(f"    r={r:.4f}, theta={theta:.4f}")
    print(f"    vx={vx0[i,j,k]:.6e}")
    print(f"    vphi = vx + r*sin(theta)*OMEGAFRAME = {vphi:.6e}")
    print(f"    geometric = vphi^2/r*dt = {geometric:.6e}")


if __name__ == "__main__":
    trace_source_terms_step0()
    trace_fargo3d_values()