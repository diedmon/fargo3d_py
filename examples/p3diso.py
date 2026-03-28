"""
P3DISO example for FARGO3D Python.

This example replicates the p3diso setup from the original FARGO3D code.
It simulates a 3D locally isothermal protoplanetary disk with a planet
in spherical coordinates.

The p3diso setup is a spherical locally isothermal setup that may be used
to simulate a "half-disk" (using symmetric boundary conditions at the equator).

Original FARGO3D setup: setups/p3diso/
"""

import sys
import os
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fargo3d import Simulation, Parameters, Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS


# Physical constants (in code units)
G = 1.0          # Gravitational constant
MSTAR = 1.0      # Central star mass
R0 = 1.0         # Reference radius


def create_p3diso_param_file(filename: str):
    """
    Create a parameter file for the p3diso simulation.
    
    These parameters are copied from the original FARGO3D p3diso.par file.
    """
    content = """# P3DISO simulation parameters
# Copied from FARGO3D setups/p3diso/p3diso.par

Setup                   p3diso

### Disk parameters

AspectRatio             0.05                    # Thickness over Radius in the disc
Sigma0                  6.3661977237e-4         # Surface Density at r=1
Nu                      1.0e-5                  # Uniform kinematic viscosity
SigmaSlope              1.0                     # Slope of surface density profile
FlaringIndex            0.5                     # Flaring index for disk thickness

### Planet parameters

PlanetConfig            planets/SuperEarth.cfg
ThicknessSmoothing      0.1                     # Smoothing parameter in disk thickness

### Numerical method parameters

Disk                    YES
OmegaFrame              1.0                     # Frame rotation rate
Frame                   F                       # Frame type (F=Fixed)
IndirectTerm            No                      # Include indirect term

### Mesh parameters (Spherical coordinates)
# X = Azimuth (phi), Y = Radius (r), Z = Colatitude (theta)

Nx                      100                     # Azimuthal number of zones
Ny                      80                      # Radial number of zones
Nz                      20                      # Number of zones in colatitude
Ymin                    0.6                     # Inner boundary radius
Ymax                    1.5                     # Outer boundary radius
Zmin                    1.4207963267948966      # Lower colatitude boundary (pi/2 - 0.15)
Zmax                    1.5707963267948966      # Upper colatitude boundary (pi/2)
Xmin                    -3.141592653589793      # Azimuthal minimum (-pi)
Xmax                    3.141592653589793       # Azimuthal maximum (pi)

### Output control parameters

Ntot                    10001                   # Total number of time steps
Ninterm                 1                       # Time steps between outputs
DT                      0.314159265359          # Time step length (2PI = 1 orbit)
OutputDir               outputs/p3diso

### Fields to output
Field                   gasdens
PlotLine                field[-1,:,:]
"""
    with open(filename, 'w') as f:
        f.write(content)


def create_planet_config(filename: str):
    """
    Create a planet configuration file for SuperEarth.
    
    Copied from FARGO3D planets/SuperEarth.cfg
    """
    content = """###########################################################
#
#   Planetary system initial configuration
#
# Note: Accretion is the inverse of the accretion
#       time scale (1.0 for Kley's standard set-up)
#       Set to 0 to turn accretion off
###########################################################

# Planet Name   Distance        Mass     Accretion   Feels Disk      Feels Others
SuperEarth      1.0             0.00001  0.0         NO              NO
"""
    with open(filename, 'w') as f:
        f.write(content)


def init_p3diso_conditions(sim: Simulation):
    """
    Initialize the p3diso disk conditions.

    This initialization follows the condinit.c from the original FARGO3D p3diso setup.
    It sets up a locally isothermal disk in spherical coordinates with:
    - Power-law surface density profile
    - Flared disk structure (with FlaringIndex)
    - Keplerian rotation with pressure support correction
    - Gaussian vertical structure
    """
    grid = sim.grid
    fluid = sim.fluids[0]  # Gas fluid
    params = sim.params
    use_gpu = sim.use_gpu

    # Check if using GPU
    if use_gpu:
        import torch
        xp = torch
        device = fluid.density.data.device
    else:
        xp = np
        device = None

    # Get parameters from the parameter file
    aspect_ratio = params.get("ASPECTRATIO", 0.05)
    sigma0 = params.get("SIGMA0", 6.3661977237e-4)
    sigma_slope = params.get("SIGMASLOPE", 1.0)
    flaring_index = params.get("FLARINGINDEX", 0.5)
    omega_frame = params.get("OMEGAFRACTION", 1.0)

    print(f"  Aspect ratio: {aspect_ratio}")
    print(f"  Sigma0: {sigma0}")
    print(f"  Sigma slope: {sigma_slope}")
    print(f"  Flaring index: {flaring_index}")
    print(f"  Omega frame: {omega_frame}")
    print(f"  Using GPU: {use_gpu}")

    # Get grid dimensions
    nx = grid.nx
    ny = grid.ny
    nz = grid.nz

    # Create coordinate arrays
    if use_gpu:
        ymed = torch.tensor(grid.ymed, device=device, dtype=torch.float64)
        zmed = torch.tensor(grid.zmed, device=device, dtype=torch.float64)
    else:
        ymed = grid.ymed
        zmed = grid.zmed

    # Pre-compute constants
    xi = sigma_slope + 1.0 + flaring_index
    beta = 1.0 - 2.0 * flaring_index

    # Vectorized initialization
    # Create meshgrids for vectorized operations
    if use_gpu:
        j_indices = torch.arange(ny, device=device, dtype=torch.long)
        k_indices = torch.arange(nz, device=device, dtype=torch.long)
        j_grid, k_grid = torch.meshgrid(j_indices, k_indices, indexing='ij')

        r = ymed[j_grid]  # Radius at each (j, k)
        theta = zmed[k_grid]  # Colatitude at each (j, k)
        sin_theta = torch.sin(theta)

        # Scale height at each radius (flared disk)
        h = aspect_ratio * torch.pow(r / R0, flaring_index)

        # Keplerian angular velocity
        omega_k = torch.sqrt(G * MSTAR / (r * r * r))

        # Azimuthal velocity (Keplerian with pressure support)
        v_phi = r * sin_theta * omega_k

        # Pressure support correction
        pressure_term = torch.pow(sin_theta, -2.0 * flaring_index) - (beta + xi) * h * h
        pressure_term = torch.clamp(pressure_term, min=0)
        v_phi = v_phi * torch.sqrt(pressure_term + 1e-30)

        # Subtract frame rotation
        v_phi = v_phi - omega_frame * r * sin_theta

        # Density profile
        if flaring_index != 0.0:
            rho_base = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
            rho = rho_base * torch.pow(r / R0, -xi)
            sin_theta_power = -xi - beta
            rho = rho * torch.pow(torch.clamp(sin_theta, min=1e-10), sin_theta_power)

            sin_theta_inv = torch.pow(torch.clamp(sin_theta, min=1e-10), -2.0 * flaring_index)
            exp_factor = (1.0 - sin_theta_inv) / (2.0 * flaring_index * h * h + 1e-30)
            exp_factor = torch.clamp(exp_factor, -700, 700)
            rho = rho * torch.exp(exp_factor)
        else:
            rho_base = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
            rho = rho_base * torch.pow(r / R0, -xi)
            rho = rho * torch.pow(torch.clamp(sin_theta, min=1e-10), -beta - xi + 1.0 / (h * h + 1e-30))

        # Floor density
        rho = torch.clamp(rho, min=1e-10)

        # Sound speed
        cs = h * torch.sqrt(G * MSTAR / r)

        # Now expand to 3D and assign
        for i in range(nx):
            fluid.density.data[i, :, :] = rho
            fluid.vx.data[i, :, :] = v_phi
            fluid.vy.data[i, :, :] = 0.0
            fluid.vz.data[i, :, :] = 0.0
            if fluid.energy is not None:
                fluid.energy.data[i, :, :] = cs * cs
    else:
        # CPU path with NumPy
        for k in range(nz):
            theta = zmed[k]  # Colatitude
            sin_theta = np.sin(theta)

            for j in range(ny):
                r = ymed[j]  # Radius

                # Skip invalid radii
                if r <= 0:
                    continue

                r3 = r * r * r
                omega_k = np.sqrt(G * MSTAR / r3)  # Keplerian angular velocity

                # Scale height at this radius (flared disk)
                h = aspect_ratio * np.power(r / R0, flaring_index)

                # Ensure h is valid
                if h <= 0 or np.isnan(h) or np.isinf(h):
                    continue

                for i in range(nx):
                    # Set radial and vertical velocities to zero
                    fluid.vy.data[i, j, k] = 0.0
                    fluid.vz.data[i, j, k] = 0.0

                    # Azimuthal velocity (Keplerian)
                    v_phi = r * sin_theta * omega_k

                    # Pressure support correction with safeguard
                    pressure_term = np.power(sin_theta, -2.0 * flaring_index) - (beta + xi) * h * h
                    if pressure_term > 0:
                        v_phi *= np.sqrt(pressure_term)

                    # Subtract frame rotation
                    v_phi -= omega_frame * r * sin_theta

                    fluid.vx.data[i, j, k] = v_phi

                    # Density profile
                    if flaring_index != 0.0:
                        rho_base = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
                        rho = rho_base * np.power(r / R0, -xi)
                        sin_theta_power = -xi - beta
                        if sin_theta > 0:
                            rho *= np.power(sin_theta, sin_theta_power)
                        sin_theta_inv = np.power(sin_theta, -2.0 * flaring_index)
                        if not np.isnan(sin_theta_inv) and not np.isinf(sin_theta_inv):
                            exp_factor = (1.0 - sin_theta_inv) / (2.0 * flaring_index * h * h)
                            exp_factor = np.clip(exp_factor, -700, 700)
                            rho *= np.exp(exp_factor)
                    else:
                        rho = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
                        rho *= np.power(r / R0, -xi)
                        if sin_theta > 0 and h > 0:
                            rho *= np.power(sin_theta, -beta - xi + 1.0 / (h * h))

                    # Ensure density is valid
                    if np.isnan(rho) or np.isinf(rho) or rho <= 0:
                        rho = 1e-10

                    fluid.density.data[i, j, k] = rho

                    # Isothermal equation of state
                    cs = h * np.sqrt(G * MSTAR / r)

                    if fluid.energy is not None:
                        fluid.energy.data[i, j, k] = cs * cs

    print("  P3DISO disk initialized successfully!")


def p3diso_simulation(resume_from: str = None):
    """
    Run the p3diso simulation.

    This is a 3D locally isothermal disk simulation in spherical coordinates
    with a SuperEarth planet.

    Args:
        resume_from: Path to output directory to resume from (e.g., "outputs/p3diso/output0005")
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Simulation")
    print("3D Locally Isothermal Disk with Planet")
    print("=" * 60)

    # Check for GPU availability
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        if use_gpu:
            print(f"\nGPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("\nNo GPU detected, using CPU")
    except ImportError:
        use_gpu = False
        print("\nPyTorch not available, using CPU")

    # Create parameter file
    param_file = "p3diso.par"
    create_p3diso_param_file(param_file)
    print(f"\nCreated parameter file: {param_file}")

    # Create planet configuration directory and file
    os.makedirs("planets", exist_ok=True)
    planet_config = "planets/SuperEarth.cfg"
    create_planet_config(planet_config)
    print(f"Created planet config: {planet_config}")

    # Create simulation with GPU support and optional resume
    print("\nInitializing simulation...")
    sim = Simulation(param_file=param_file, setup_name="p3diso", use_gpu=use_gpu, resume_from=resume_from)
    
    # Configure for spherical coordinates
    sim.coordinate_system = CoordinateSystem.SPHERICAL

    # Initialize conditions (skip if resuming from saved state)
    if resume_from is None:
        print("\nInitializing disk conditions...")
        init_p3diso_conditions(sim)
    else:
        print(f"\nResuming from: {resume_from}")
        print(f"  Starting at timestep: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f}")

    # Run simulation
    print("\nRunning simulation...")
    print(f"  Total steps: {sim.params.get('NTOT', 10001)}")
    print(f"  Output interval: {sim.params.get('NINTERM', 10)} steps")
    print(f"  Time step: {sim.params.get('DT', 0.314159265359)}")

    sim.run()
    
    print("\n" + "=" * 60)
    print("Simulation complete!")
    print(f"Output written to: {sim.output_dir}")
    print("=" * 60)


def p3diso_analysis():
    """
    Analyze the p3diso simulation results.
    
    Demonstrates how to read and visualize the output.
    """
    print("\n" + "=" * 60)
    print("P3DISO Analysis")
    print("=" * 60)
    
    output_dir = "outputs/p3diso"
    
    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        print("Run the simulation first.")
        return
    
    # List output files
    files = os.listdir(output_dir)
    density_files = [f for f in files if "gasdens" in f]
    
    print(f"Found {len(density_files)} density output files")
    
    if density_files:
        # Read the first output file
        first_file = os.path.join(output_dir, sorted(density_files)[0])
        print(f"Reading: {first_file}")
        
        # This would typically use a VTK reader or custom binary reader
        # For now, just show that the files exist
        print("Analysis complete!")


def p3diso_quick_test(resume_from: str = None):
    """
    Run a quick test version of p3diso with reduced resolution.

    Useful for testing the setup without running a full simulation.

    Args:
        resume_from: Path to output directory to resume from (e.g., "outputs/p3diso_test/output0005")
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Quick Test")
    print("Reduced resolution for testing")
    print("=" * 60)

    # Check for GPU availability
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        if use_gpu:
            print(f"\nGPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("\nNo GPU detected, using CPU")
    except ImportError:
        use_gpu = False
        print("\nPyTorch not available, using CPU")

    # Create a reduced parameter file
    content = """# P3DISO quick test parameters
Setup                   p3diso

### Disk parameters
AspectRatio             0.05
Sigma0                  6.3661977237e-4
Nu                      1.0e-5
SigmaSlope              1.0
FlaringIndex            0.5

### Planet parameters
PlanetConfig            planets/SuperEarth.cfg
ThicknessSmoothing      0.1

### Numerical method parameters
Disk                    YES
OmegaFrame              1.0
Frame                   F
IndirectTerm            No

### Mesh parameters (reduced for quick test)
Nx                      32
Ny                      24
Nz                      8
Ymin                    0.6
Ymax                    1.5
Zmin                    1.4207963267948966
Zmax                    1.5707963267948966
Xmin                    -3.141592653589793
Xmax                    3.141592653589793

### Output control parameters
Ntot                    100
Ninterm                 10
DT                      0.314159265359
OutputDir               outputs/p3diso_test

Field                   gasdens
"""
    param_file = "p3diso_test.par"
    with open(param_file, 'w') as f:
        f.write(content)

    # Create planet configuration directory and file
    os.makedirs("planets", exist_ok=True)
    planet_config = "planets/SuperEarth.cfg"
    if not os.path.exists(planet_config):
        create_planet_config(planet_config)

    # Create and run simulation with GPU support
    print("\nInitializing quick test simulation...")
    sim = Simulation(param_file=param_file, setup_name="p3diso_test", use_gpu=use_gpu, resume_from=resume_from)
    sim.coordinate_system = CoordinateSystem.SPHERICAL

    # Initialize conditions (skip if resuming from saved state)
    if resume_from is None:
        print("\nInitializing disk...")
        init_p3diso_conditions(sim)
    else:
        print(f"\nResuming from: {resume_from}")
        print(f"  Starting at timestep: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f}")

    print("\nRunning quick test...")
    sim.run()

    print("\nQuick test complete!")
    print(f"Output: {sim.output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="P3DISO simulation example")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick test with reduced resolution"
    )
    parser.add_argument(
        "--analysis",
        action="store_true",
        help="Run analysis on existing output"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from output directory (e.g., outputs/p3diso/output0005)"
    )

    args = parser.parse_args()

    if args.analysis:
        p3diso_analysis()
    elif args.test:
        p3diso_quick_test(args.resume)
    else:
        # Run full simulation
        p3diso_simulation(args.resume)
