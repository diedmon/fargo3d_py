"""
Simple disk simulation example for FARGO3D Python.

This example demonstrates how to set up and run a basic protoplanetary
disk simulation using the FARGO3D Python package.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from fargo3d import Simulation, Parameters, Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS


def create_simple_disk_param_file(filename: str):
    """Create a simple parameter file for a disk simulation."""
    content = """# Simple disk simulation parameters
# Grid
NX 128
NY 64
NZ 1

# Domain
XMIN 0.0
XMAX 6.283185307179586
YMIN 0.4
YMAX 2.5
ZMIN -0.5
ZMAX 0.5

# Time
NTOT 100
NINTERM 10
DT 0.1

# Physics
ASPECTRATIO 0.05
SIGMA0 1.0
SIGMASLOPE -0.5
CS 1.0

# Frame
OMEGAFRAME 0.0

# Output
OUTPUTDIR output/simple_disk
WRITEVTK YES

# CFL
CFL 0.5
"""
    with open(filename, 'w') as f:
        f.write(content)


def simple_disk_simulation():
    """Run a simple disk simulation."""
    print("=" * 60)
    print("FARGO3D Python - Simple Disk Simulation")
    print("=" * 60)
    
    # Create parameter file
    param_file = "simple_disk.par"
    create_simple_disk_param_file(param_file)
    
    # Create simulation
    sim = Simulation(param_file=param_file, setup_name="simple_disk")
    
    # Initialize conditions
    print("\nInitializing disk...")
    init_disk_conditions(sim)
    
    # Run simulation
    print("\nRunning simulation...")
    sim.run()
    
    print("\nSimulation complete!")
    print(f"Output written to: {sim.output_dir}")


def init_disk_conditions(sim: Simulation):
    """
    Initialize disk conditions.
    
    Sets up a simple Keplerian disk with:
    - Power-law surface density
    - Keplerian velocity
    - Isothermal equation of state
    """
    grid = sim.grid
    fluid = sim.fluids[0]  # Gas fluid
    
    # Get parameters
    sigma0 = sim.params.get("SIGMA0", 1.0)
    sigma_slope = sim.params.get("SIGMASLOPE", -0.5)
    aspect_ratio = sim.params.get("ASPECTRATIO", 0.05)
    omega_frame = sim.params.get("OMEGAFRAME", 0.0)
    
    print(f"  Sigma0: {sigma0}")
    print(f"  Sigma slope: {sigma_slope}")
    print(f"  Aspect ratio: {aspect_ratio}")
    print(f"  Omega frame: {omega_frame}")
    
    # Initialize density
    # Sigma(r) = sigma0 * r^sigma_slope
    for j in range(grid.ny):
        r = grid.ymed[j]
        sigma = sigma0 * r ** sigma_slope
        
        # 2D case (nz = 1)
        for i in range(grid.nx):
            fluid.density.data[i, j, :] = sigma
    
    # Initialize velocity (Keplerian)
    # v_phi = r * omega_K - r * omega_frame
    # omega_K = r^(-3/2) in code units
    for j in range(grid.ny):
        r = grid.ymed[j]
        omega_k = r ** (-1.5)  # Keplerian frequency
        v_phi = r * omega_k - r * omega_frame
        
        for i in range(grid.nx):
            fluid.vx.data[i, j, :] = v_phi
    
    # Initialize radial and vertical velocity to zero
    fluid.vy.fill(0.0)
    fluid.vz.fill(0.0)
    
    print("  Disk initialized successfully!")


def test_fargo_algorithm():
    """Test the FARGO algorithm on a simple case."""
    print("\n" + "=" * 60)
    print("Testing FARGO Algorithm")
    print("=" * 60)
    
    from fargo3d.fargo import compute_vmed, advect_shift
    from fargo3d.core.grid import Grid, CoordinateSystem
    
    # Create a simple grid
    grid = Grid(
        nx=64,
        ny=32,
        nz=1,
        coordsys=CoordinateSystem.CYLINDRICAL,
        xmax=2.0 * np.pi,
        ymax=2.0,
    )
    
    print(f"Grid: {grid}")
    
    # Create a test field
    field = np.zeros((grid.nx, grid.ny, grid.nz))
    
    # Initialize with a Gaussian blob
    for i in range(grid.nx):
        for j in range(grid.ny):
            phi = grid.xmed[i]
            r = grid.ymed[j]
            
            # Gaussian blob at phi=pi, r=1
            blob = np.exp(-((phi - np.pi)**2 + (r - 1.0)**2) / 0.1)
            field[i, j, 0] = blob
    
    print("Initial field sum:", np.sum(field))
    
    # Compute azimuthal average
    vx_med = compute_vmed(field, grid)
    print("Azimuthal average shape:", vx_med.shape)
    
    # Create shift array
    nshift = np.zeros((grid.ny, grid.nz), dtype=np.int32)
    for j in range(grid.ny):
        nshift[j, 0] = 1  # Shift by 1 cell
    
    # Perform shift
    advect_shift(field, nshift, grid)
    print("After shift sum:", np.sum(field))
    
    print("FARGO algorithm test complete!")


def test_cfl():
    """Test CFL condition computation."""
    print("\n" + "=" * 60)
    print("Testing CFL Condition")
    print("=" * 60)
    
    from fargo3d.hydro import compute_cfl
    from fargo3d.core.grid import Grid, CoordinateSystem
    
    # Create grid
    grid = Grid(
        nx=32,
        ny=16,
        nz=1,
        coordsys=CoordinateSystem.CYLINDRICAL,
        xmax=2.0 * np.pi,
        ymax=2.0,
    )
    
    # Create test fields
    density = np.ones((grid.nx, grid.ny, grid.nz))
    vx = np.ones((grid.nx, grid.ny, grid.nz)) * 1.0
    vy = np.zeros((grid.nx, grid.ny, grid.nz))
    vz = np.zeros((grid.nx, grid.ny, grid.nz))
    
    # Compute CFL
    dt = compute_cfl(density, vx, vy, vz, grid, cs=0.1, cfl_factor=0.5)
    
    print(f"CFL time step: {dt}")
    print("CFL test complete!")


if __name__ == "__main__":
    # Run tests
    test_cfl()
    test_fargo_algorithm()
    
    # Run simple simulation
    simple_disk_simulation()