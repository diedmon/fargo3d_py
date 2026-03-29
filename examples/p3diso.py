"""
P3DISO example for FARGO3D Python.

This example replicates the p3diso setup from the original FARGO3D code.
It simulates a 3D locally isothermal protoplanetary disk with a planet
in spherical coordinates.

The p3diso setup is a spherical locally isothermal setup that may be used
to simulate a "half-disk" (using symmetric boundary conditions at the equator).

Original FARGO3D setup: setups/p3diso/

Output format: Single HDF5 file containing all simulation data.
"""

import sys
import os
import numpy as np
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fargo3d import Simulation, Parameters, Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS

# Try to import h5py for HDF5 output
try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False
    print("Warning: h5py not available, HDF5 output will not work")


# Physical constants (in code units)
G = 1.0          # Gravitational constant
MSTAR = 1.0      # Central star mass
R0 = 1.0         # Reference radius


class HDF5Simulation(Simulation):
    """
    Simulation class that outputs each snapshot to a separate HDF5 file.

    Extends the base Simulation class to write each output snapshot to its own
    HDF5 file instead of multiple VTK files or a single combined HDF5 file.
    Each output is named output00000.h5, output00001.h5, etc.
    """

    def __init__(self, *args, output_dir: str = None, **kwargs):
        """
        Initialize HDF5 simulation.

        Args:
            output_dir: Output directory for HDF5 files (default: from params)
            *args, **kwargs: Passed to parent Simulation
        """
        super().__init__(*args, **kwargs)
        self.h5_output_dir = output_dir or self.output_dir

    def _write_h5_file(self, output_number: int):
        """
        Write a single output snapshot to an HDF5 file.

        Args:
            output_number: Output snapshot number
        """
        if not HAS_HDF5:
            raise ImportError("h5py is required for HDF5 output")

        # Create output directory
        os.makedirs(self.h5_output_dir, exist_ok=True)

        # Create HDF5 file for this snapshot
        h5_file = os.path.join(self.h5_output_dir, f"output{output_number:05d}.h5")

        with h5py.File(h5_file, 'w') as f:
            # Write metadata as attributes on root
            f.attrs['setup_name'] = self.setup_name
            f.attrs['created'] = datetime.now().isoformat()
            f.attrs['coordinate_system'] = self.grid.coordsys.value
            f.attrs['timestep'] = self.time_info.timestep
            f.attrs['physical_time'] = self.time_info.physical_time
            f.attrs['dt'] = self.time_info.dt

            # Write grid data
            grid_group = f.create_group('grid')
            grid_group.create_dataset('xmed', data=self.grid.xmed, compression='gzip')
            grid_group.create_dataset('ymed', data=self.grid.ymed, compression='gzip')
            grid_group.create_dataset('zmed', data=self.grid.zmed, compression='gzip')
            grid_group.create_dataset('xmin', data=self.grid.xmin, compression='gzip')
            grid_group.create_dataset('ymin', data=self.grid.ymin, compression='gzip')
            grid_group.create_dataset('zmin', data=self.grid.zmin, compression='gzip')
            # Max values are the last boundary values
            grid_group.create_dataset('xmax', data=np.array([self.grid.xmin[-1]]), compression='gzip')
            grid_group.create_dataset('ymax', data=np.array([self.grid.ymin[-1]]), compression='gzip')
            grid_group.create_dataset('zmax', data=np.array([self.grid.zmin[-1]]), compression='gzip')
            grid_group.create_dataset('dx', data=self.grid.dx, compression='gzip')
            grid_group.create_dataset('dy', data=self.grid.dy, compression='gzip')
            grid_group.create_dataset('dz', data=self.grid.dz, compression='gzip')
            grid_group.attrs['nx'] = self.grid.nx
            grid_group.attrs['ny'] = self.grid.ny
            grid_group.attrs['nz'] = self.grid.nz

            # Write simulation parameters
            params_group = f.create_group('parameters')
            for key, param_def in self.params.params.items():
                value = param_def.value
                if isinstance(value, str):
                    params_group.attrs[key] = value
                elif isinstance(value, bool):
                    params_group.attrs[key] = int(value)
                elif isinstance(value, (int, float)):
                    params_group.attrs[key] = value

            # Write each fluid's fields
            for fluid in self.fluids:
                fluid_group = f.create_group(fluid.name)

                # Write density
                fluid_group.create_dataset('density', data=fluid.density.numpy(), compression='gzip')

                # Write velocities
                fluid_group.create_dataset('vx', data=fluid.vx.numpy(), compression='gzip')
                fluid_group.create_dataset('vy', data=fluid.vy.numpy(), compression='gzip')
                fluid_group.create_dataset('vz', data=fluid.vz.numpy(), compression='gzip')

                # Write energy if present
                if fluid.energy is not None:
                    fluid_group.create_dataset('energy', data=fluid.energy.numpy(), compression='gzip')

                # Write fluid metadata
                fluid_group.attrs['name'] = fluid.name
                fluid_group.attrs['type'] = fluid.fluid_type

        return h5_file

    def write_outputs(self, output_number: int):
        """
        Write output snapshot to HDF5 file.

        Args:
            output_number: Output snapshot number
        """
        h5_file = self._write_h5_file(output_number)
        print(f"  Written: {h5_file}")

    def run(self):
        """
        Run simulation with HDF5 output.
        """
        # Write initial state (output 0)
        print(f"Writing initial output...")
        self.write_outputs(0)

        # Get simulation parameters
        ntot = self.params.get("NTOT", 100)
        ninterm = self.params.get("NINTERM", 10)
        dt = self.params.get("DT", 0.01)

        start_step = 1
        if self.resume_from is not None:
            self.load_state(self.resume_from)
            start_step = self.time_info.timestep + 1
            print(f"Resuming from {self.resume_from} at step {self.time_info.timestep}")

        print(f"Starting simulation: {self.setup_name}")
        print(f"Grid: nx={self.grid.nx}, ny={self.grid.ny}, nz={self.grid.nz}")
        print(f"Total steps: {ntot}")
        print(f"Output directory: {self.h5_output_dir}")

        for i in range(start_step, ntot + 1):
            self.time_info.timestep = i

            dtemp = 0.0
            while dtemp < dt:
                if not self.params.get("STANDARD", False):
                    for fluid in self.fluids:
                        fluid.vx_med.data = self._compute_vmed(fluid.vx.data)

                step_dt = self.compute_cfl()

                if dtemp + step_dt > dt:
                    step_dt = dt - dtemp

                self.sources(step_dt)
                self.transport(step_dt)

                dtemp += step_dt
                self.time_info.physical_time += step_dt
                self.time_info.dt = step_dt

            if i % ninterm == 0:
                output_num = i // ninterm
                print(f"Output {output_num} at t = {self.time_info.physical_time:.4f}")
                self.write_outputs(output_num)

        print("Simulation complete!")
        print(f"Output files in: {self.h5_output_dir}")

    def _compute_vmed(self, vx_data):
        """Compute azimuthal mean velocity."""
        from fargo3d.fargo.algorithm import compute_vmed
        return compute_vmed(vx_data, self.grid)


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

### Boundary conditions
# Y boundaries (radial): open (outflow) at inner and outer edges
InnerBoundary           open                    # Inner radial boundary (outflow)
OuterBoundary           open                    # Outer radial boundary (outflow)
# Z boundaries (colatitude): reflecting at equator for half-disk
ZminBoundary            reflecting              # Lower colatitude boundary
ZmaxBoundary            reflecting              # Upper colatitude boundary (equator)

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
    omega_frame = params.get("OMEGAFRAME", 1.0)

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
                fluid.energy.data[i, :, :] = cs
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
                        fluid.energy.data[i, j, k] = cs

    print("  P3DISO disk initialized successfully!")


def p3diso_simulation(resume_from: str = None, output_dir: str = None):
    """
    Run the p3diso simulation with HDF5 output.

    This is a 3D locally isothermal disk simulation in spherical coordinates
    with a SuperEarth planet. Each output snapshot is written to a separate
    HDF5 file (output00000.h5, output00001.h5, etc.).

    Args:
        resume_from: Path to output directory to resume from (e.g., "outputs/p3diso/output0005")
        output_dir: Output directory for HDF5 files (default: outputs/p3diso)
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Simulation")
    print("3D Locally Isothermal Disk with Planet")
    print("Output format: HDF5 files (one per snapshot)")
    print("=" * 60)

    # Check for h5py
    if not HAS_HDF5:
        print("\nERROR: h5py is required for HDF5 output")
        print("Install with: pip install h5py")
        return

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

    # Set default output directory
    if output_dir is None:
        output_dir = "outputs/p3diso"

    # Create HDF5 simulation with GPU support and optional resume
    print("\nInitializing simulation...")
    sim = HDF5Simulation(
        param_file=param_file,
        setup_name="p3diso",
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=output_dir
    )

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
    print(f"  Output directory: {output_dir}")

    sim.run()

    print("\n" + "=" * 60)
    print("Simulation complete!")
    print(f"HDF5 outputs in: {output_dir}")
    print("=" * 60)


def p3diso_analysis(output_dir: str = None):
    """
    Analyze the p3diso simulation results from HDF5 files.

    Demonstrates how to read and visualize the output.

    Args:
        output_dir: Output directory containing HDF5 files (default: outputs/p3diso)
    """
    print("\n" + "=" * 60)
    print("P3DISO Analysis (HDF5)")
    print("=" * 60)

    if not HAS_HDF5:
        print("ERROR: h5py is required for HDF5 analysis")
        print("Install with: pip install h5py")
        return

    # Set default output directory
    if output_dir is None:
        output_dir = "outputs/p3diso"

    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        print("Run the simulation first.")
        return

    # Find all HDF5 files
    h5_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.h5')])

    if not h5_files:
        print(f"No HDF5 files found in: {output_dir}")
        return

    print(f"Found {len(h5_files)} HDF5 files in: {output_dir}")

    # Read the first file for metadata
    first_file = os.path.join(output_dir, h5_files[0])
    print(f"\nReading: {first_file}")

    with h5py.File(first_file, 'r') as f:
        # Print metadata
        print("\n--- Metadata ---")
        print(f"Setup: {f.attrs.get('setup_name', 'N/A')}")
        print(f"Created: {f.attrs.get('created', 'N/A')}")
        print(f"Coordinate system: {f.attrs.get('coordinate_system', 'N/A')}")
        print(f"Timestep: {f.attrs.get('timestep', 'N/A')}")
        print(f"Physical time: {f.attrs.get('physical_time', 'N/A')}")

        # Print grid info
        print("\n--- Grid ---")
        grid = f['grid']
        print(f"Dimensions: nx={grid.attrs['nx']}, ny={grid.attrs['ny']}, nz={grid.attrs['nz']}")

        # Print parameters
        print("\n--- Parameters ---")
        params = f['parameters']
        for key in params.attrs.keys():
            print(f"  {key}: {params.attrs[key]}")

        # Print fluid info
        print("\n--- Fluids ---")
        for fluid_name in f.keys():
            if fluid_name in ('grid', 'parameters'):
                continue
            fluid_group = f[fluid_name]
            print(f"\nFluid: {fluid_name}")
            print(f"  Fields: {list(fluid_group.keys())}")

            # Read density and print statistics
            density = fluid_group['density'][()]
            print(f"  Density min: {np.min(density):.6e}")
            print(f"  Density max: {np.max(density):.6e}")
            print(f"  Density mean: {np.mean(density):.6e}")

    # Read the last file for final state
    if len(h5_files) > 1:
        last_file = os.path.join(output_dir, h5_files[-1])
        print(f"\nReading: {last_file}")

        with h5py.File(last_file, 'r') as f:
            print("\n--- Final State ---")
            print(f"Timestep: {f.attrs.get('timestep', 'N/A')}")
            print(f"Physical time: {f.attrs.get('physical_time', 'N/A')}")

            for fluid_name in f.keys():
                if fluid_name in ('grid', 'parameters'):
                    continue
                fluid_group = f[fluid_name]
                density = fluid_group['density'][()]
                print(f"\nFluid: {fluid_name}")
                print(f"  Density min: {np.min(density):.6e}")
                print(f"  Density max: {np.max(density):.6e}")
                print(f"  Density mean: {np.mean(density):.6e}")

    print("\nAnalysis complete!")
    print(f"Files analyzed: {len(h5_files)}")


def p3diso_quick_test(resume_from: str = None, output_dir: str = None):
    """
    Run a quick test version of p3diso with reduced resolution.

    Useful for testing the setup without running a full simulation.
    Each output snapshot is written to a separate HDF5 file.

    Args:
        resume_from: Path to output directory to resume from (e.g., "outputs/p3diso_test/output0005")
        output_dir: Output directory for HDF5 files (default: outputs/p3diso_test)
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Quick Test")
    print("Reduced resolution for testing")
    print("Output format: HDF5 files (one per snapshot)")
    print("=" * 60)

    # Check for h5py
    if not HAS_HDF5:
        print("\nERROR: h5py is required for HDF5 output")
        print("Install with: pip install h5py")
        return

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

### Boundary conditions
InnerBoundary           open
OuterBoundary           open
ZminBoundary            reflecting
ZmaxBoundary            reflecting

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

    # Set default output directory
    if output_dir is None:
        output_dir = "outputs/p3diso_test"

    # Create and run HDF5 simulation with GPU support
    print("\nInitializing quick test simulation...")
    sim = HDF5Simulation(
        param_file=param_file,
        setup_name="p3diso_test",
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=output_dir
    )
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
    print(f"Output directory: {output_dir}")
    sim.run()

    print("\nQuick test complete!")
    print(f"HDF5 outputs in: {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="P3DISO simulation example with HDF5 output")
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
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for HDF5 files (default: outputs/p3diso)"
    )

    args = parser.parse_args()

    if args.analysis:
        p3diso_analysis(args.output_dir)
    elif args.test:
        p3diso_quick_test(args.resume, args.output_dir)
    else:
        # Run full simulation
        p3diso_simulation(args.resume, args.output_dir)
