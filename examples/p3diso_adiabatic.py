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
from typing import Dict, Any, Optional, List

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


P3DISO_BOUNDARY_SPEC = {
    "Density": {
        "Ymin": "KEPLERIAN3DSPHDENSRAD",
        "Ymax": "KEPLERIAN3DSPHDENSRAD",
        "Zmin": "KEPLERIAN3DSPHDENSCOL",
        "Zmax": "SYMMETRIC",
    },
    "Vx": {
        "Ymin": "KEPLERIAN3DSPHVAZIMRAD",
        "Ymax": "KEPLERIAN3DSPHVAZIMRAD",
        "Zmin": "KEPLERIAN3DSPHVAZIMCOL",
        "Zmax": "SYMMETRIC",
    },
    "Vy": {
        "Ymin": "ANTISYMMETRIC",
        "Ymax": "ANTISYMMETRIC",
        "Zmin": "SYMMETRIC",
        "Zmax": "SYMMETRIC",
    },
    "Vz": {
        "Ymin": "SYMMETRIC",
        "Ymax": "SYMMETRIC",
        "Zmin": "ANTISYMMETRIC",
        "Zmax": "ANTISYMMETRIC",
    },
    "Energy": {
        "Ymin": "KEPLERIAN3DSPHENERGYRAD",
        "Ymax": "KEPLERIAN3DSPHENERGYRAD",
        "Zmin": "KEPLERIAN3DSPHENERGYCOL",
        "Zmax": "KEPLERIAN3DSPHENERGYCOL",
    },
}


def get_p3diso_config() -> Dict[str, Any]:
    """
    Get the p3diso simulation configuration as a dictionary.
    
    These parameters are copied from the original FARGO3D p3diso.par file.
    
    Returns:
        Dictionary of simulation parameters
    """
    config = {
        # Setup
        'SETUP': 'p3diso',
        
        # Disk parameters
        'ASPECTRATIO': 0.05,                    # Thickness over Radius in the disc
        'SIGMA0': 6.3661977237e-4,              # Surface Density at r=1
        'NU': 1.0e-5,                           # Uniform kinematic viscosity
        'SIGMASLOPE': 1.0,                      # Slope of surface density profile
        'FLARINGINDEX': 0.5,                    # Flaring index for disk thickness
        'SUBSTEP2': True,                       # Artificial viscosity (von Neumann-Richtmyer)
                                                # Set False to match FARGO3D compiled without -DVISCOSITY
        'ADIABATIC': True,                     # Use adiabatic equation of state
        'ISOTHERMAL': False,                   # Keep source terms on the adiabatic EOS path
        'GAMMA': 1.6666666667,                  # Adiabatic index (5/3 for monatomic gas)
        
        # Planet parameters - List of planet configurations
        # Each planet is a dictionary with: name, distance, mass, accretion, feels_disk, feels_others
        # You can add multiple planets to this list
        'PLANETS': [
            {
                'name': 'Jupiter',
                'distance': 1.0,       # Orbital distance (semi-major axis)
                'mass': 1e-3,          # Match p3diso.par's planets/SuperEarth.cfg
                'accretion': 0.0,      # Accretion rate (0 = no accretion)
                'feels_disk': False,   # Planet feels disk gravity
                'feels_others': False, # Planet feels other planets
                'eccentricity': 0.0,   # Orbital eccentricity
                'inclination': 0.0,    # Orbital inclination (radians)
            },
        ],
        'THICKNESSSMOOTHING': 0.1,              # Smoothing parameter in disk thickness
        'MASSTAPER': 6.283185307179586,         # Ramp the planet over 1 orbit for adiabatic stability
        
        # Numerical method parameters
        'DISK': True,
        'OMEGAFRAME': 1.0,                      # Frame rotation rate
        'FRAME': 'F',                           # Frame type (F=Fixed)
        'INDIRECTTERM': False,                  # Include indirect term
        'HALFDISK': True,                       # Match -DHALFDISK from p3diso.opt
        
        # Stockholm damping.
        # These values are inherited by FARGO3D from std/stdpar.par because
        # p3diso.par does not override them, and p3diso.opt enables STOCKHOLM.
        'STOCKHOLM': True,
        'DAMPINGZONE': 1.15,
        'TAUDAMP': 0.3,
        'KILLINGBCCOLATITUDE': -0.2,
        'FLOOR': True,
        'DENSITYFLOOR': 1.0e-9,                # Keep adiabatic low-density pockets from stalling the CFL loop
        
        # Mesh parameters (Spherical coordinates)
        # X = Azimuth (phi), Y = Radius (r), Z = Colatitude (theta)
        'COORDINATESYSTEM': 'spherical',
        'NX': 100,                              # Azimuthal number of zones
        'NY': 80,                               # Radial number of zones
        'NZ': 20,                               # Number of zones in colatitude
        'YMIN': 0.6,                            # Inner boundary radius
        'YMAX': 1.5,                            # Outer boundary radius
        'ZMIN': 1.4207963267948966,             # Lower colatitude boundary (pi/2 - 0.15)
        'ZMAX': 1.5707963267948966,             # Upper colatitude boundary (pi/2)
        'XMIN': -3.141592653589793,             # Azimuthal minimum (-pi)
        'XMAX': 3.141592653589793,              # Azimuthal maximum (pi)
        
        # Output control parameters
        'NTOT': 1001,                          # Total number of time steps
        'NINTERM': 1,                          # Time steps between outputs
        'DT': 0.314159265359,                   # Time step length (2PI = 1 orbit)
        # Use a tighter setup-local CFL to reduce the remaining phase drift in
        # the Python port's inner-step sequence relative to the FARGO3D run.
        'CFL': 0.44,
        'OUTPUTDIR': 'outputs/p3diso_ad',
    }
    return config


def get_p3diso_test_config() -> Dict[str, Any]:
    """
    Get the p3diso quick test configuration as a dictionary.
    
    Reduced resolution for quick testing.
    
    Returns:
        Dictionary of simulation parameters
    """
    config = get_p3diso_config()
    
    # Override with reduced resolution
    config.update({
        'SETUP': 'p3diso_test',
        'NX': 32,
        'NY': 24,
        'NZ': 8,
        'NTOT': 100,
        'NINTERM': 10,
        'OUTPUTDIR': 'outputs/p3diso_test',
    })
    return config


def get_planet_config(name: str = 'SuperEarth') -> Dict[str, Any]:
    """
    Get a single planet configuration as a dictionary.
    
    Args:
        name: Planet name (default: 'SuperEarth')
    
    Returns:
        Dictionary with planet parameters
    """
    # Predefined planet templates
    planet_templates = {
        'SuperEarth': {
            'name': 'SuperEarth',
            'distance': 1.0,       # Orbital distance (semi-major axis)
            'mass': 1e-5,          # Planet mass (in code units, ~3.3 Earth masses)
            'accretion': 0.0,      # Accretion rate
            'feels_disk': False,   # Planet feels disk gravity
            'feels_others': False, # Planet feels other planets
            'eccentricity': 0.0,   # Orbital eccentricity
            'inclination': 0.0,    # Orbital inclination (radians)
        },
        'Jupiter': {
            'name': 'Jupiter',
            'distance': 5.2,       # Orbital distance (AU-like)
            'mass': 1e-3,          # Jupiter mass (~1000 Earth masses)
            'accretion': 0.0,
            'feels_disk': True,
            'feels_others': True,
            'eccentricity': 0.0,
            'inclination': 0.0,
        },
        'Earth': {
            'name': 'Earth',
            'distance': 1.0,
            'mass': 3e-6,          # Earth mass
            'accretion': 0.0,
            'feels_disk': False,
            'feels_others': False,
            'eccentricity': 0.0,
            'inclination': 0.0,
        },
        'Neptune': {
            'name': 'Neptune',
            'distance': 30.0,
            'mass': 5e-5,          # Neptune mass
            'accretion': 0.0,
            'feels_disk': False,
            'feels_others': False,
            'eccentricity': 0.0,
            'inclination': 0.0,
        },
    }
    
    return planet_templates.get(name, planet_templates['SuperEarth']).copy()


def get_planets_config(planet_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Get configuration for multiple planets.
    
    Args:
        planet_names: List of planet names to include (default: ['SuperEarth'])
    
    Returns:
        List of planet configuration dictionaries
    """
    if planet_names is None:
        planet_names = ['SuperEarth']
    
    return [get_planet_config(name) for name in planet_names]


def create_planet_config(
    name: str,
    distance: float,
    mass: float,
    accretion: float = 0.0,
    feels_disk: bool = False,
    feels_others: bool = False,
    eccentricity: float = 0.0,
    inclination: float = 0.0,
) -> Dict[str, Any]:
    """
    Create a custom planet configuration.
    
    Args:
        name: Planet name
        distance: Orbital distance (semi-major axis)
        mass: Planet mass (in code units)
        accretion: Accretion rate (0 = no accretion)
        feels_disk: Whether planet feels disk gravity
        feels_others: Whether planet feels other planets
        eccentricity: Orbital eccentricity
        inclination: Orbital inclination (radians)
    
    Returns:
        Dictionary with planet configuration
    """
    return {
        'name': name,
        'distance': distance,
        'mass': mass,
        'accretion': accretion,
        'feels_disk': feels_disk,
        'feels_others': feels_others,
        'eccentricity': eccentricity,
        'inclination': inclination,
    }


def get_example_multi_planet_config() -> List[Dict[str, Any]]:
    """
    Get an example multi-planet configuration.
    
    Returns a configuration with multiple planets for testing.
    
    Returns:
        List of planet configuration dictionaries
    """
    return [
        # Inner super-Earth
        create_planet_config(
            name='InnerPlanet',
            distance=0.7,
            mass=5e-6,  # ~1.5 Earth masses
            feels_disk=False,
            feels_others=True,
        ),
        # Outer Jupiter-like planet
        create_planet_config(
            name='OuterPlanet',
            distance=1.5,
            mass=1e-3,  # Jupiter mass
            feels_disk=True,
            feels_others=True,
        ),
    ]


class HDF5Simulation(Simulation):
    """
    Simulation class that outputs each snapshot to a separate HDF5 file.

    Extends the base Simulation class to write each output snapshot to its own
    HDF5 file instead of multiple VTK files or a single combined HDF5 file.
    Each output is named output00000.h5, output00001.h5, etc.
    """

    def __init__(self, *args, output_dir: str = None, config: Dict[str, Any] = None, **kwargs):
        """
        Initialize HDF5 simulation.

        Args:
            output_dir: Output directory for HDF5 files (default: from params)
            config: Configuration dictionary (alternative to param_file)
            *args, **kwargs: Passed to parent Simulation
        """
        # Store config for later use
        self._raw_config = config
        
        # If config is provided, create Parameters from it
        if config is not None and 'params' not in kwargs:
            params = Parameters()
            for key, value in config.items():
                # Skip the PLANETS list - it's handled separately
                if key != 'PLANETS':
                    params.set(key, value)
            kwargs['params'] = params
        
        super().__init__(*args, **kwargs)
        self.h5_output_dir = output_dir or self.output_dir
        
        # Store planet configurations from config
        if config is not None and 'PLANETS' in config:
            self._planets_config = config['PLANETS']
        else:
            # Default to single SuperEarth
            self._planets_config = [get_planet_config('SuperEarth')]

        # Mirror FARGO3D's active PlanetConfig setup while still allowing the
        # examples to define planets inline instead of through a .cfg file.
        self._planet_config = list(self._planets_config)
        if self._planets_config:
            planetconfig = str(self.params.get('PLANETCONFIG', 'INLINE'))
            if planetconfig.upper() == 'NONE':
                planetconfig = 'INLINE'
            self.params.set('PLANETCONFIG', planetconfig)
        
        # Set NPLANETS parameter
        self.params.set('NPLANETS', len(self._planets_config))
    
    def get_planets_config(self) -> List[Dict[str, Any]]:
        """
        Get the list of planet configurations.
        
        Returns:
            List of planet configuration dictionaries
        """
        return self._planets_config
    
    def get_planet_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get a planet configuration by name.
        
        Args:
            name: Planet name
        
        Returns:
            Planet configuration dictionary or None if not found
        """
        for planet in self._planets_config:
            if planet.get('name') == name:
                return planet
        return None
    
    def print_planets_info(self):
        """Print information about all planets."""
        print(f"\nPlanets ({len(self._planets_config)} total):")
        for i, planet in enumerate(self._planets_config):
            print(f"  {i+1}. {planet.get('name', 'Unknown')}:")
            print(f"      Distance: {planet.get('distance', 0):.3f}")
            print(f"      Mass: {planet.get('mass', 0):.2e}")
            print(f"      Eccentricity: {planet.get('eccentricity', 0):.4f}")
            print(f"      Feels Disk: {planet.get('feels_disk', False)}")
            print(f"      Feels Others: {planet.get('feels_others', False)}")

    def _initialize_planet_output_files(self):
        """Match FARGO3D EmptyPlanetSystemFiles() for fresh runs."""
        if getattr(self, "_planet_files_initialized", False):
            return
        if self.resume_from is not None or self.planetary_system is None:
            self._planet_files_initialized = True
            return

        os.makedirs(self.h5_output_dir, exist_ok=True)
        for i in range(self.planetary_system.n_planets):
            with open(os.path.join(self.h5_output_dir, f"planet{i}.dat"), "w"):
                pass
        self._planet_files_initialized = True

    def _write_planet_sidecar_outputs(self, output_number: int, big: bool = False):
        """
        Match FARGO3D's WritePlanetSystemFile(TimeStep, big) sidecar outputs.
        """
        if self.planetary_system is None or self.planetary_system.n_planets == 0:
            return
        if not self.fluids:
            return

        from fargo3d.planets.forces import compute_disk_planet_forces
        from fargo3d.output.writer import write_planet_file, write_torque_file

        self._initialize_planet_output_files()

        # For p3diso there is a single gas fluid, which matches the reference
        # Total_Density used by ComputeForce().
        fluid = self.fluids[0]
        compute_disk_planet_forces(
            fluid,
            self.grid,
            self.planetary_system,
            exclude_hill=True,
            params=self.params,
            density_field=getattr(self, "_planet_force_density", None),
        )

        omega_frame = getattr(self, "omega_frame", self.params.get("OMEGAFRAME", 0.0))
        for i, planet in enumerate(self.planetary_system.planets):
            torque_inner = planet.x * planet.fy_inner - planet.y * planet.fx_inner
            torque_outer = planet.x * planet.fy_outer - planet.y * planet.fx_outer
            torque_ex_inner = planet.x * planet.fy_ex_inner - planet.y * planet.fx_ex_inner
            torque_ex_outer = planet.x * planet.fy_ex_outer - planet.y * planet.fx_ex_outer
            work_inner = planet.vx * planet.fx_inner + planet.vy * planet.fy_inner
            work_outer = planet.vx * planet.fx_outer + planet.vy * planet.fy_outer
            work_ex_inner = planet.vx * planet.fx_ex_inner + planet.vy * planet.fy_ex_inner
            work_ex_outer = planet.vx * planet.fx_ex_outer + planet.vy * planet.fy_ex_outer

            write_torque_file(
                self.h5_output_dir,
                i,
                output_number,
                torque_inner,
                torque_outer,
                torque_ex_inner,
                torque_ex_outer,
                work_inner,
                work_outer,
                work_ex_inner,
                work_ex_outer,
                self.time_info.physical_time,
            )
            write_planet_file(
                self.h5_output_dir,
                i,
                output_number,
                planet.x,
                planet.y,
                planet.z,
                planet.vx,
                planet.vy,
                planet.vz,
                planet.mass,
                self.time_info.physical_time,
                omega_frame,
                big=big,
            )

    def _write_orbit_sidecar_outputs(self):
        """Match FARGO3D's SolveOrbits() orbitN.dat output."""
        if self.planetary_system is None or self.planetary_system.n_planets == 0:
            return

        from fargo3d.output.writer import write_orbit_file

        star_mass = self.params.get("MSTAR", MSTAR)
        for i in range(self.planetary_system.n_planets):
            elements = self.planetary_system.get_orbital_elements(i, star_mass=star_mass)
            write_orbit_file(
                self.h5_output_dir,
                i,
                self.time_info.physical_time,
                elements.e,
                elements.a,
                elements.M,
                elements.ta,
                elements.per,
                self.planetary_system.x_axis_rotation_angle,
                elements.i,
                elements.an,
                elements.perihelion_phi,
            )

    def _post_outer_step(self, step_index: int, ninterm: int):
        """
        Match FARGO3D's end-of-step WritePlanetSystemFile(TimeStep, YES)
        followed by SolveOrbits().
        """
        if step_index <= 0 or ninterm <= 0:
            return
        output_bucket = (step_index - 1) // ninterm
        self._write_planet_sidecar_outputs(output_bucket, big=True)
        self._write_orbit_sidecar_outputs()

    def _write_h5_file(self, output_number: int):
        """
        Write a single output snapshot to an HDF5 file.

        This function writes ONLY ACTIVE CELLS (no ghost cells) to the HDF5 file.
        This aligns with FARGO3D's standard output behavior and ensures
        proper visualization.

        Args:
            output_number: Output snapshot number
        """
        if not HAS_HDF5:
            raise ImportError("h5py is required for HDF5 output")

        # Create output directory
        os.makedirs(self.h5_output_dir, exist_ok=True)

        # Create HDF5 file for this snapshot
        h5_file = os.path.join(self.h5_output_dir, f"output{output_number:05d}.h5")

        # Get ghost cell counts
        nghx = self.grid.nghx
        nghy = self.grid.nghy
        nghz = self.grid.nghz

        with h5py.File(h5_file, 'w') as f:
            # Write metadata as attributes on root
            f.attrs['setup_name'] = self.setup_name
            f.attrs['created'] = datetime.now().isoformat()
            f.attrs['coordinate_system'] = self.grid.coordsys.value
            f.attrs['timestep'] = self.time_info.timestep
            f.attrs['physical_time'] = self.time_info.physical_time
            f.attrs['dt'] = self.time_info.dt

            # Write grid data - ACTIVE CELLS ONLY
            grid_group = f.create_group('grid')
            
            # Active cell coordinates
            xmed_active = self.grid.xmed[nghx:nghx + self.grid.nx]
            ymed_active = self.grid.ymed[nghy:nghy + self.grid.ny]
            zmed_active = self.grid.zmed[nghz:nghz + self.grid.nz]
            
            grid_group.create_dataset('xmed', data=xmed_active, compression='gzip')
            grid_group.create_dataset('ymed', data=ymed_active, compression='gzip')
            grid_group.create_dataset('zmed', data=zmed_active, compression='gzip')
            
            # Boundary arrays
            xmin_active = self.grid.xmin[nghx:nghx + self.grid.nx + 1]
            ymin_active = self.grid.ymin[nghy:nghy + self.grid.ny + 1]
            zmin_active = self.grid.zmin[nghz:nghz + self.grid.nz + 1]
            
            grid_group.create_dataset('xmin', data=xmin_active, compression='gzip')
            grid_group.create_dataset('ymin', data=ymin_active, compression='gzip')
            grid_group.create_dataset('zmin', data=zmin_active, compression='gzip')
            
            # Cell sizes
            dx_active = self.grid.dx[nghx:nghx + self.grid.nx]
            dy_active = self.grid.dy[nghy:nghy + self.grid.ny]
            dz_active = self.grid.dz[nghz:nghz + self.grid.nz]
            
            grid_group.create_dataset('dx', data=dx_active, compression='gzip')
            grid_group.create_dataset('dy', data=dy_active, compression='gzip')
            grid_group.create_dataset('dz', data=dz_active, compression='gzip')
            grid_group.attrs['nx'] = self.grid.nx
            grid_group.attrs['ny'] = self.grid.ny
            grid_group.attrs['nz'] = self.grid.nz

            # Write simulation parameters
            params_group = f.create_group('parameters')
            for key, value in self.params.params.items():
                if isinstance(value.value, str):
                    params_group.attrs[key] = value.value
                elif isinstance(value.value, bool):
                    params_group.attrs[key] = int(value.value)
                elif isinstance(value.value, (int, float)):
                    params_group.attrs[key] = value.value

            # Write each fluid's fields - ACTIVE CELLS ONLY
            for fluid in self.fluids:
                fluid_group = f.create_group(fluid.name)

                field_nghx = fluid.density.nghx
                field_nghy = fluid.density.nghy
                field_nghz = fluid.density.nghz

                # Write density (active cells only)
                density_active = fluid.density.numpy()[
                    field_nghx:field_nghx + self.grid.nx,
                    field_nghy:field_nghy + self.grid.ny,
                    field_nghz:field_nghz + self.grid.nz
                ]
                fluid_group.create_dataset('density', data=density_active, compression='gzip')

                # Write velocities (active cells only)
                vx_active = fluid.vx.numpy()[
                    field_nghx:field_nghx + self.grid.nx,
                    field_nghy:field_nghy + self.grid.ny,
                    field_nghz:field_nghz + self.grid.nz
                ]
                vy_active = fluid.vy.numpy()[
                    field_nghx:field_nghx + self.grid.nx,
                    field_nghy:field_nghy + self.grid.ny,
                    field_nghz:field_nghz + self.grid.nz
                ]
                vz_active = fluid.vz.numpy()[
                    field_nghx:field_nghx + self.grid.nx,
                    field_nghy:field_nghy + self.grid.ny,
                    field_nghz:field_nghz + self.grid.nz
                ]
                fluid_group.create_dataset('vx', data=vx_active, compression='gzip')
                fluid_group.create_dataset('vy', data=vy_active, compression='gzip')
                fluid_group.create_dataset('vz', data=vz_active, compression='gzip')

                # Write energy if present
                if fluid.energy is not None:
                    energy_active = fluid.energy.numpy()[
                        field_nghx:field_nghx + self.grid.nx,
                        field_nghy:field_nghy + self.grid.ny,
                        field_nghz:field_nghz + self.grid.nz
                    ]
                    fluid_group.create_dataset('energy', data=energy_active, compression='gzip')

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
        self._write_planet_sidecar_outputs(output_number, big=False)
        h5_file = self._write_h5_file(output_number)
        print(f"  Written: {h5_file}")


def init_p3diso_conditions(sim: Simulation, adiabatic: bool = False):
    """
    Initialize the p3diso disk conditions.

    This initialization follows the condinit.c from the original FARGO3D p3diso setup.
    It sets up a disk in spherical coordinates with:
    - Power-law surface density profile
    - Flared disk structure (with FlaringIndex)
    - Keplerian rotation with pressure support correction
    - Gaussian vertical structure

    Args:
        sim: Simulation object
        adiabatic: If True, use adiabatic equation of state. If False, use locally isothermal.
    """
    grid = sim.grid
    fluid = sim.fluids[0]  # Gas fluid
    params = sim.params
    use_gpu = sim.use_gpu

    # Get adiabatic index (gamma = 5/3 for monatomic gas by default)
    gamma = params.get("GAMMA", 5.0/3.0)

    # Check if adiabatic mode is enabled from params
    adiabatic_param = params.get("ADIABATIC", False)
    if adiabatic_param:
        adiabatic = True

    if adiabatic:
        print(f"  Using ADIABATIC equation of state (gamma = {gamma:.4f})")
    else:
        print(f"  Using LOCALLY ISOTHERMAL equation of state")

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

    # Get grid dimensions - including ghost cells for initialization
    nx = grid.nx
    ny = grid.ny
    nz = grid.nz
    
    # Total dimensions including ghost cells
    nghx = fluid.density.nghx
    nghy = fluid.density.nghy
    nghz = fluid.density.nghz
    
    # Get ghost cell coordinates
    ymed_active = grid.ymed[nghy:nghy + ny]
    zmed_active = grid.zmed[nghz:nghz + nz]
    
    # Build FULL coordinate arrays for all cells (including ghosts on both sides)
    dy = ymed_active[1] - ymed_active[0] if len(ymed_active) > 1 else 0.1
    dz = zmed_active[1] - zmed_active[0] if len(zmed_active) > 1 else 0.1
    
    # Ghost cells on left (already in grid.ymed/zmed)
    y_ghost_left = grid.ymed[:nghy]
    z_ghost_left = grid.zmed[:nghz]
    
    # Ghost cells on right (extrapolate from active cells)
    y_ghost_right = ymed_active[-1] + dy * np.arange(1, nghy + 1)
    z_ghost_right = zmed_active[-1] + dz * np.arange(1, nghz + 1)
    
    # Full coordinate arrays
    ymed_full = np.concatenate([y_ghost_left, ymed_active, y_ghost_right])
    zmed_full = np.concatenate([z_ghost_left, zmed_active, z_ghost_right])

    # Initialize energy field
    for fluid in sim.fluids:
        fluid.init_energy_field()

    # Pre-compute constants
    xi = sigma_slope + 1.0 + flaring_index
    beta = 1.0 - 2.0 * flaring_index

    # Total dimensions including ghost cells on both sides
    nx_tot = nx + 2 * nghx
    ny_tot = ny + 2 * nghy
    nz_tot = nz + 2 * nghz
    
    if use_gpu:
        # GPU implementation
        y_3d = torch.tensor(ymed_full, device=device, dtype=torch.float64).view(1, -1, 1)
        z_3d = torch.tensor(zmed_full, device=device, dtype=torch.float64).view(1, 1, -1)
        
        # Broadcast to [1, ny_tot, nz_tot]
        r = y_3d.expand(1, ny_tot, nz_tot)
        theta = z_3d.expand(1, ny_tot, nz_tot)
        sin_theta = torch.sin(theta)
        
        # Scale height
        h = aspect_ratio * torch.pow(r / R0, flaring_index)
        
        # Keplerian angular velocity
        omega_k = torch.sqrt(G * MSTAR / (r * r * r + 1e-30))
        
        # Azimuthal velocity
        v_phi = r * omega_k
        
        # Pressure support correction
        pressure_term = torch.pow(torch.clamp(sin_theta, min=1e-10), -2.0 * flaring_index) - (beta + xi) * h * h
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
        rho = torch.clamp(rho, min=1e-11)
        
        # Sound speed
        cs = h * torch.sqrt(G * MSTAR / (r + 1e-30))
        
        # Energy
        if adiabatic:
            energy_value = cs * cs * rho / (gamma - 1.0)
        else:
            energy_value = cs
        
        # Assign to ALL cells including ghosts
        fluid.density.data[:] = rho.expand(nx_tot, ny_tot, nz_tot)
        fluid.vx.data[:] = v_phi.expand(nx_tot, ny_tot, nz_tot)
        fluid.vy.data[:] = 0.0
        fluid.vz.data[:] = 0.0
        if fluid.energy is not None:
            fluid.energy.data[:] = energy_value.expand(nx_tot, ny_tot, nz_tot)
    else:
        # CPU implementation
        for k in range(nz_tot):
            theta = zmed_full[k]
            sin_theta = np.sin(theta)
            
            for j in range(ny_tot):
                r = ymed_full[j]
                
                if r <= 0:
                    continue
                
                r3 = r * r * r
                omega_k = np.sqrt(G * MSTAR / (r3 + 1e-30))
                
                # Scale height
                h = aspect_ratio * np.power(r / R0, flaring_index)
                
                # Azimuthal velocity
                v_phi = r * omega_k
                
                # Pressure support correction
                if sin_theta > 0:
                    pressure_term = np.power(sin_theta, -2.0 * flaring_index) - (beta + xi) * h * h
                    if pressure_term > 0:
                        v_phi *= np.sqrt(pressure_term)
                
                # Subtract frame rotation
                v_phi -= omega_frame * r * sin_theta
                
                # Density profile
                if flaring_index != 0.0:
                    rho_base = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
                    rho = rho_base * np.power(r / R0, -xi)
                    sin_theta_power = -xi - beta
                    if sin_theta > 0:
                        rho *= np.power(sin_theta, sin_theta_power)
                    sin_theta_inv = np.power(sin_theta, -2.0 * flaring_index) if sin_theta > 0 else 0
                    if not np.isnan(sin_theta_inv) and not np.isinf(sin_theta_inv):
                        exp_factor = (1.0 - sin_theta_inv) / (2.0 * flaring_index * h * h)
                        exp_factor = np.clip(exp_factor, -700, 700)
                        rho *= np.exp(exp_factor)
                else:
                    rho = sigma0 / np.sqrt(2.0 * np.pi) / (R0 * aspect_ratio)
                    rho *= np.power(r / R0, -xi)
                    if sin_theta > 0 and h > 0:
                        rho *= np.power(sin_theta, -beta - xi + 1.0 / (h * h))
                
                # Floor density
                if np.isnan(rho) or np.isinf(rho) or rho <= 0:
                    rho = 1e-11
                
                # Sound speed
                cs = h * np.sqrt(G * MSTAR / r)
                
                # Assign to ALL cells in X direction
                for i in range(nx_tot):
                    fluid.density.data[i, j, k] = rho
                    fluid.vx.data[i, j, k] = v_phi
                    fluid.vy.data[i, j, k] = 0.0
                    fluid.vz.data[i, j, k] = 0.0
                    
                    if fluid.energy is not None:
                        if adiabatic:
                            fluid.energy.data[i, j, k] = cs * cs * rho / (gamma - 1.0)
                        else:
                            fluid.energy.data[i, j, k] = cs

    # Copy velocities to temp fields after initialization
    for fluid in sim.fluids:
        fluid.copy_velocities_to_temp()

    print("  P3DISO disk initialized successfully!")


def get_boundary_config() -> Dict[str, Dict[str, str]]:
    """
    Get the field-specific p3diso boundary conditions as a dictionary.

    This must match the reference FARGO3D setup file:
    `fargo3d/setups/p3diso/p3diso.bound`
    
    Returns:
        Dictionary mapping fields to their boundary conditions
    """
    return {
        field_name: dict(boundaries)
        for field_name, boundaries in P3DISO_BOUNDARY_SPEC.items()
    }


def apply_boundary_config(sim: Simulation):
    """
    Apply boundary conditions from dictionary to simulation.
    
    Args:
        sim: Simulation object
    """
    bound_config = get_boundary_config()

    # Map field names to parameter keys
    field_mapping = {
        'Density': 'DENS',
        'Vx': 'VX',
        'Vy': 'VY',
        'Vz': 'VZ',
        'Energy': 'ENERGY',
    }
    boundary_mapping = {
        'Ymin': 'INNER_BC',
        'Ymax': 'OUTER_BC',
        'Zmin': 'ZMIN_BC',
        'Zmax': 'ZMAX_BC',
    }
    
    for field_name, boundaries in bound_config.items():
        if field_name in field_mapping:
            field_key = field_mapping[field_name]
            for bound_name, bound_type in boundaries.items():
                if bound_name in boundary_mapping:
                    param_key = f"{field_key}_{boundary_mapping[bound_name]}"
                    sim.params.set(param_key, bound_type)
    
    print("  Boundary conditions applied from configuration")


def p3diso_simulation(
    resume_from: str = None, 
    output_dir: str = None, 
    adiabatic: bool = False,
    config: Dict[str, Any] = None,
):
    """
    Run the p3diso simulation with HDF5 output.

    This is a 3D disk simulation in spherical coordinates
    with a SuperEarth planet. Each output snapshot is written to a separate
    HDF5 file (output00000.h5, output00001.h5, etc.).

    Args:
        resume_from: Path to output directory to resume from
        output_dir: Output directory for HDF5 files (default: from config)
        adiabatic: If True, use adiabatic equation of state
        config: Configuration dictionary (default: get_p3diso_config())
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Simulation")
    eos_type = "Adiabatic" if adiabatic else "Locally Isothermal"
    print(f"3D {eos_type} Disk with Planet")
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

    # Get configuration
    if config is None:
        config = get_p3diso_config()
    
    # Override output directory if specified
    if output_dir is not None:
        config['OUTPUTDIR'] = output_dir

    # Create HDF5 simulation with configuration
    print("\nInitializing simulation...")
    sim = HDF5Simulation(
        config=config,
        setup_name=config.get('SETUP', 'p3diso'),
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=config.get('OUTPUTDIR', 'outputs/p3diso')
    )

    # Configure for spherical coordinates
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    
    # Apply boundary conditions from dictionary
    apply_boundary_config(sim)

    # FARGO3D calls the setup-specific CondInit() from the main loop setup
    # path exactly once. Mirror that by installing the p3diso initializer as
    # the simulation's init_conditions hook instead of running it eagerly here.
    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic)

    if resume_from is not None:
        print(f"\nResuming from: {resume_from}")
        print(f"  Starting at timestep: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f}")

    # Run simulation
    print("\nRunning simulation...")
    print(f"  Total steps: {sim.params.get('NTOT', 10001)}")
    print(f"  Output interval: {sim.params.get('NINTERM', 10)} steps")
    print(f"  Time step: {sim.params.get('DT', 0.314159265359)}")
    print(f"  Output directory: {config.get('OUTPUTDIR', 'outputs/p3diso')}")

    sim.run()

    print("\n" + "=" * 60)
    print("Simulation complete!")
    print(f"HDF5 outputs in: {config.get('OUTPUTDIR', 'outputs/p3diso')}")
    print("=" * 60)


def p3diso_analysis(output_dir: str = None):
    """
    Analyze the p3diso simulation results from HDF5 files.

    Args:
        output_dir: Output directory containing HDF5 files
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

    print("\nAnalysis complete!")


def p3diso_quick_test(
    resume_from: str = None, 
    output_dir: str = None, 
    adiabatic: bool = False,
    config: Dict[str, Any] = None,
):
    """
    Run a quick test version of p3diso with reduced resolution.

    Args:
        resume_from: Path to output directory to resume from
        output_dir: Output directory for HDF5 files
        adiabatic: If True, use adiabatic equation of state
        config: Configuration dictionary (default: get_p3diso_test_config())
    """
    print("=" * 60)
    print("FARGO3D Python - P3DISO Quick Test")
    eos_type = "Adiabatic" if adiabatic else "Locally Isothermal"
    print(f"3D {eos_type} Disk - Reduced resolution for testing")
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

    # Get test configuration
    if config is None:
        config = get_p3diso_test_config()
    
    # Override output directory if specified
    if output_dir is not None:
        config['OUTPUTDIR'] = output_dir

    # Create and run HDF5 simulation
    print("\nInitializing quick test simulation...")
    sim = HDF5Simulation(
        config=config,
        setup_name=config.get('SETUP', 'p3diso_test'),
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=config.get('OUTPUTDIR', 'outputs/p3diso_test')
    )
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    
    # Apply boundary conditions
    apply_boundary_config(sim)

    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic)

    if resume_from is not None:
        print(f"\nResuming from: {resume_from}")
        print(f"  Starting at timestep: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f}")

    print("\nRunning quick test...")
    print(f"Output directory: {config.get('OUTPUTDIR', 'outputs/p3diso_test')}")
    sim.run()

    print("\nQuick test complete!")
    print(f"HDF5 outputs in: {config.get('OUTPUTDIR', 'outputs/p3diso_test')}")


def p3diso_multi_planet_test(
    resume_from: str = None, 
    output_dir: str = None, 
    adiabatic: bool = False,
    planets: List[Dict[str, Any]] = None,
):
    """
    Run a multi-planet test simulation.
    
    Args:
        resume_from: Path to output directory to resume from
        output_dir: Output directory for HDF5 files
        adiabatic: If True, use adiabatic equation of state
        planets: List of planet configurations (default: example 2-planet system)
    """
    print("=" * 60)
    print("FARGO3D Python - Multi-Planet Test")
    eos_type = "Adiabatic" if adiabatic else "Locally Isothermal"
    print(f"3D {eos_type} Disk with Multiple Planets")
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

    # Get test configuration
    config = get_p3diso_test_config()
    
    # Set up planets
    if planets is None:
        planets = get_example_multi_planet_config()
    
    config['PLANETS'] = planets
    config['SETUP'] = 'p3diso_multiplanet'
    
    # Override output directory if specified
    if output_dir is not None:
        config['OUTPUTDIR'] = output_dir
    else:
        config['OUTPUTDIR'] = 'outputs/p3diso_multiplanet'

    # Create and run HDF5 simulation
    print("\nInitializing multi-planet simulation...")
    sim = HDF5Simulation(
        config=config,
        setup_name=config.get('SETUP', 'p3diso_multiplanet'),
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=config.get('OUTPUTDIR', 'outputs/p3diso_multiplanet')
    )
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    
    # Print planet info
    sim.print_planets_info()
    
    # Apply boundary conditions
    apply_boundary_config(sim)

    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic)

    if resume_from is not None:
        print(f"\nResuming from: {resume_from}")
        print(f"  Starting at timestep: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f}")

    print("\nRunning multi-planet simulation...")
    print(f"Output directory: {config.get('OUTPUTDIR', 'outputs/p3diso_multiplanet')}")
    sim.run()

    print("\nMulti-planet simulation complete!")
    print(f"HDF5 outputs in: {config.get('OUTPUTDIR', 'outputs/p3diso_multiplanet')}")


def create_two_planet_system(
    inner_distance: float = 0.7,
    inner_mass: float = 5e-6,
    outer_distance: float = 1.5,
    outer_mass: float = 1e-3,
) -> List[Dict[str, Any]]:
    """
    Create a simple two-planet system configuration.
    
    Args:
        inner_distance: Distance of inner planet
        inner_mass: Mass of inner planet
        outer_distance: Distance of outer planet
        outer_mass: Mass of outer planet
    
    Returns:
        List of two planet configuration dictionaries
    """
    return [
        create_planet_config(
            name='InnerPlanet',
            distance=inner_distance,
            mass=inner_mass,
            feels_disk=False,
            feels_others=True,
        ),
        create_planet_config(
            name='OuterPlanet',
            distance=outer_distance,
            mass=outer_mass,
            feels_disk=True,
            feels_others=True,
        ),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="P3DISO simulation example with HDF5 output")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick test with reduced resolution"
    )
    parser.add_argument(
        "--multi-planet",
        action="store_true",
        help="Run a multi-planet test"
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
        help="Resume from HDF5 file (e.g., outputs/p3diso/output00008.h5)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for HDF5 files (default: outputs/p3diso)"
    )
    parser.add_argument(
        "--adiabatic",
        action="store_true",
        help="Use adiabatic equation of state instead of locally isothermal"
    )
    parser.add_argument(
        "--nplanets",
        type=int,
        default=2,
        help="Number of planets for multi-planet test (default: 2)"
    )

    args = parser.parse_args()

    if args.analysis:
        p3diso_analysis(args.output_dir)
    elif args.multi_planet:
        p3diso_multi_planet_test(args.resume, args.output_dir, args.adiabatic)
    elif args.test:
        p3diso_quick_test(args.resume, args.output_dir, args.adiabatic)
    else:
        # Run full simulation
        p3diso_simulation(args.resume, args.output_dir, args.adiabatic)
