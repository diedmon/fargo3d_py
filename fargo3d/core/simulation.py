"""
Simulation module for FARGO3D Python.

Translated from: main.c, algogas.c

This module defines the Simulation class which handles:
- Main simulation loop
- Time stepping and CFL condition
- Coordination of all simulation components
"""

import os
import time
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .grid import Grid, CoordinateSystem
from .field import Field, Field2D, allocate_fields
from .fluid import Fluid, create_fluids, GAS, DUST
from .parameters import Parameters

# Import physics modules
from ..hydro.cfl import compute_cfl, cfl_fluids_min
from ..hydro.pressure import compute_pressure_iso, compute_pressure_adi
from ..hydro.sources import Sources
from ..hydro.transport import Transport
from ..fargo.algorithm import fargo_step, compute_vmed
from ..boundary.ghosts import fill_ghost_cells
from ..boundary.conditions import apply_boundary_conditions

# Optional imports for advanced features
try:
    from ..viscosity import ViscosityTensor, apply_viscosity
    HAS_VISCOSITY = True
except ImportError:
    HAS_VISCOSITY = False

try:
    from ..floor import apply_floor, FloorHandler
    HAS_FLOOR = True
except ImportError:
    HAS_FLOOR = False

try:
    from ..stockholm import StockholmDamping
    HAS_STOCKHOLM = True
except ImportError:
    HAS_STOCKHOLM = False

try:
    from ..mhd.solver import MHDSolver
    from ..mhd.nonideal import NonIdealMHD
    HAS_MHD = True
except ImportError:
    HAS_MHD = False

try:
    from ..planets.system import PlanetarySystem
    from ..planets.potential import compute_total_potential
    from ..planets.forces import apply_gravitational_force
    HAS_PLANETS = True
except ImportError:
    HAS_PLANETS = False

try:
    from ..dust.diffusion import DustDiffusion
    HAS_DUST = True
except ImportError:
    HAS_DUST = False


@dataclass
class TimeInfo:
    """Time tracking information."""
    physical_time: float = 0.0
    timestep: int = 0
    dt: float = 0.0
    step_time: float = 0.0


class Simulation:
    """
    Main simulation class for FARGO3D.
    
    Translated from main.c and algogas.c.
    
    This class coordinates all aspects of a FARGO3D simulation:
    - Grid setup
    - Field allocation
    - Fluid management
    - Time stepping
    - Output writing
    
    Attributes:
        grid: Grid object
        fluids: List of Fluid objects
        params: Parameters object
        time_info: Time tracking information
        output_dir: Output directory
    """
    
    def __init__(
        self,
        param_file: Optional[str] = None,
        params: Optional[Parameters] = None,
        setup_name: str = "default",
        use_gpu: bool = False,
        resume_from: Optional[str] = None,
    ):
        """
        Initialize a simulation.

        Args:
            param_file: Path to parameter file
            params: Pre-existing Parameters object
            setup_name: Name of the setup
            use_gpu: Whether to use GPU
            resume_from: Path to output directory to resume from (e.g., "output/output0005")
        """
        self.setup_name = setup_name
        self.use_gpu = use_gpu
        self.resume_from = resume_from
        
        # Initialize parameters
        if params is not None:
            self.params = params
        elif param_file is not None:
            self.params = Parameters(param_file)
        else:
            self.params = Parameters()
        
        # Time tracking
        self.time_info = TimeInfo()
        
        # Initialize grid
        self.grid: Optional[Grid] = None
        
        # Initialize fluids
        self.fluids: List[Fluid] = []
        
        # Initialize fields
        self.fields: Dict[str, Field] = {}
        
        # Planetary system
        self.planetary_system: Optional[Any] = None
        
        # Output directory
        self.output_dir = self.params.get("OUTPUTDIR", "output")
        
        # Monitoring
        self.monitor_integral = False
        
        # Flags
        self.restart = False
        self.restart_full = False
        self.corotating = False
        self.log_grid = False
        
        # Initialize from parameters
        self._init_from_params()
    
    @property
    def coordinate_system(self):
        """Get the coordinate system."""
        return self.grid.coordsys if hasattr(self, 'grid') else None
    
    @coordinate_system.setter
    def coordinate_system(self, value):
        """Set the coordinate system."""
        if hasattr(self, 'grid'):
            self.grid.coordsys = value
        else:
            self._pending_coordsys = value
    
    def _init_from_params(self):
        """Initialize simulation from parameters."""
        # Get grid dimensions
        nx = self.params.get("NX", 64)
        ny = self.params.get("NY", 64)
        nz = self.params.get("NZ", 64)
        
        # Get coordinate system
        coord_str = self.params.get("COORDINATESYSTEM", "cylindrical").lower()
        if coord_str == "cartesian":
            coordsys = CoordinateSystem.CARTESIAN
        elif coord_str == "spherical":
            coordsys = CoordinateSystem.SPHERICAL
        else:
            coordsys = CoordinateSystem.CYLINDRICAL
        
        # Get grid boundaries
        xmin_val = self.params.get("XMIN", None)
        xmax = self.params.get("XMAX", 2.0 * np.pi)
        ymin_val = self.params.get("YMIN", None)
        ymax = self.params.get("YMAX", 2.0)
        zmin_val = self.params.get("ZMIN", None)
        zmax = self.params.get("ZMAX", 0.5)

        # Get spacing
        spacing = self.params.get("SPACING", "N")
        log_grid = spacing == "L" or self.params.get("LOGGRID", False)

        # Create grid - pass min/max values for all coordinates
        self.grid = Grid(
            nx=nx,
            ny=ny,
            nz=nz,
            coordsys=coordsys,
            xmin_val=xmin_val,
            ymin_val=ymin_val,
            zmin_val=zmin_val,
            xmax=xmax,
            ymax=ymax,
            zmax=zmax,
            log_grid=log_grid,
        )
        
        # Get number of fluids
        nfluids = self.params.get("NFLUIDS", 1)
        
        # Create fluids
        fluid_types = [GAS]  # First fluid is always gas
        for i in range(1, nfluids):
            fluid_types.append(DUST)
        
        fluid_names = ["gas"]
        for i in range(1, nfluids):
            fluid_names.append(f"dust{i}")
        
        self.fluids = create_fluids(
            nfluids=nfluids,
            fluid_types=fluid_types,
            fluid_names=fluid_names,
            nx=nx,
            ny=ny,
            nz=nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Get time parameters
        self.time_info.timestep = 0
        self.time_info.physical_time = 0.0
        
        # Get frame parameters
        self.omega_frame = self.params.get("OMEGAFRAME", 0.0)
        self.corotating = self.params.get("COROTATING", False)
    
    def init_conditions(self):
        """
        Initialize conditions for the simulation.
        
        Translated from condinit.c.
        
        This method should be overridden by specific setups.
        """
        # Default initialization: uniform disk
        for fluid in self.fluids:
            # Set uniform density
            sigma0 = self.params.get("SIGMA0", 1.0)
            fluid.density.fill(sigma0)
            
            # Set Keplerian velocity (for cylindrical/spherical)
            if self.grid.coordsys != CoordinateSystem.CARTESIAN:
                # v_phi = r * omega_K
                for j in range(self.grid.ny):
                    r = self.grid.ymed[j]
                    omega_k = 1.0 / (r ** 1.5)  # Keplerian frequency
                    v_phi = r * omega_k
                    
                    # Subtract frame velocity
                    v_phi -= r * self.omega_frame
                    
                    # Set vx (azimuthal velocity)
                    fluid.vx.data[:, j, :] = v_phi
            
            # Set zero radial and vertical velocity
            fluid.vy.fill(0.0)
            fluid.vz.fill(0.0)
            
            # Set energy for adiabatic simulations
            if self.params.get("ADIABATIC", False):
                fluid.init_energy_field()
                gamma = self.params.get("GAMMA", 1.4)
                cs = self.params.get("CS", 1.0)
                # E = P/(gamma-1) = rho * cs^2 / (gamma-1)
                energy = sigma0 * cs * cs / (gamma - 1)
                fluid.energy.fill(energy)
    
    def run(self):
        """
        Run the main simulation loop.

        Translated from main.c.
        """
        # Get simulation parameters
        ntot = self.params.get("NTOT", 100)
        ninterm = self.params.get("NINTERM", 10)
        dt = self.params.get("DT", 0.01)

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Check if resuming from a saved state
        start_step = 1
        if self.resume_from is not None:
            self.load_state(self.resume_from)
            start_step = self.time_info.timestep + 1
            print(f"Resuming from {self.resume_from} at step {self.time_info.timestep}")
        else:
            # Write initial output (state at timestep 0)
            self.write_outputs(0)

        # Main loop
        print(f"Starting simulation: {self.setup_name}")
        print(f"Grid: nx={self.grid.nx}, ny={self.grid.ny}, nz={self.grid.nz}")
        print(f"Total steps: {ntot}")
        print(f"DT (output interval): {dt}")
        
        # Debug: Check if we have valid fluids
        print(f"Number of fluids: {len(self.fluids)}")
        if len(self.fluids) > 0:
            print(f"Density range: {self.fluids[0].density.data.min():.2e} to {self.fluids[0].density.data.max():.2e}")
            print(f"VX range: {self.fluids[0].vx.data.min():.4f} to {self.fluids[0].vx.data.max():.4f}")

        for i in range(start_step, ntot + 1):
            # Time step loop
            self.time_info.timestep = i

            # Inner time stepping loop (CFL-controlled)
            dtemp = 0.0
            inner_iterations = 0  # Safety counter
            while dtemp < dt:
                # FARGO: Compute vx_med BEFORE CFL (like in original FARGO3D main.c)
                # This ensures the azimuthal mean velocity is fresh for accurate CFL
                # Original FARGO3D: ComputeVmed(Vx) is called at top of DT loop, before cfl()
                if not self.params.get("STANDARD", False):
                    for fluid in self.fluids:
                        fluid.vx_med.data = compute_vmed(fluid.vx.data, self.grid)

                # Compute CFL time step (now uses fresh vx_med for residual velocity)
                step_dt = self.compute_cfl()
                
                # CRITICAL: Ensure minimum dt to avoid division by zero
                # FARGO3D doesn't have this issue because C doesn't have float precision
                MIN_DT = 1e-12
                step_dt = max(step_dt, MIN_DT)

                # Adjust final step
                if dtemp + step_dt > dt:
                    step_dt = dt - dtemp
                    # Ensure step_dt is still positive after adjustment
                    step_dt = max(step_dt, MIN_DT)

                # Sources step
                self.sources(step_dt)

                # Transport step
                self.transport(step_dt)

                # Apply density floor (FARGO3D floor.c uses 1e-11)
                DENSITY_FLOOR = 1e-11
                for fluid in self.fluids:
                    if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
                        # FARGO3D: if (dens[ll]<1.0e-11) dens[ll] = 1.0e-11;
                        fluid.density.data.clamp_(min=DENSITY_FLOOR)
                    else:
                        fluid.density.data = np.maximum(fluid.density.data, DENSITY_FLOOR)

                # Update time
                dtemp += step_dt
                self.time_info.physical_time += step_dt
                self.time_info.dt = step_dt
                
                # Safety: limit inner iterations to prevent infinite loops
                inner_iterations += 1
                if inner_iterations > 10000:
                    print(f"WARNING: CFL loop exceeded 10000 iterations at step {i}, forcing advance")
                    print(f"  dtemp={dtemp:.6f}, dt={dt:.6f}, step_dt={step_dt:.6e}")
                    break
            
            # Progress output every 10 steps
            if i % 10 == 0:
                print(f"  Step {i}/{ntot}, t={self.time_info.physical_time:.4f}")
                
                # Safety: limit inner iterations to prevent infinite loops
                inner_iterations += 1
                if inner_iterations > 10000:
                    print(f"WARNING: CFL loop exceeded 10000 iterations, forcing advance")
                    break
            
            # Write outputs at intervals
            if i % ninterm == 0:
                # Check for NaN before writing
                for fluid in self.fluids:
                    if HAS_TORCH:
                        if torch.any(torch.isnan(fluid.density.data)):
                            print(f"WARNING: NaN detected in density before output {i // ninterm}")
                        if torch.any(torch.isnan(fluid.vx.data)):
                            print(f"WARNING: NaN detected in vx before output {i // ninterm}")
                self.write_outputs(i // ninterm)
                print(f"Output {i // ninterm} at t = {self.time_info.physical_time:.4f}")
        
        print("Simulation complete!")
    
    def compute_cfl(self) -> float:
        """
        Compute CFL time step.

        Translated from cfl.c.

        The CFL condition is computed per-cell: dt_i = dx_i / (|v_i| + cs)
        Then we take the minimum across all cells.

        Returns:
            Time step satisfying CFL condition
        """
        cfl_factor = self.params.get("CFL", 0.5)
        isothermal = not self.params.get("ADIABATIC", False)
        gamma = self.params.get("GAMMA", 1.4)
        cs = self.params.get("CS", 1.0)
        viscosity = self.params.get("NU", 0.0)
        use_fargo = not self.params.get("STANDARD", False)

        # Use the correct CFL computation from cfl.py
        return cfl_fluids_min(
            fluids=self.fluids,
            grid=self.grid,
            cfl_factor=cfl_factor,
            cs=cs,
            gamma=gamma,
            isothermal=isothermal,
            use_fargo=use_fargo,
            viscosity=viscosity,
        )
    
    def sources(self, dt: float):
        """
        Compute source terms.

        Translated from algogas.c - Sources function.

        Args:
            dt: Time step
        """
        # Create Sources handler if not exists
        if not hasattr(self, '_sources_handler'):
            self._sources_handler = Sources(self.grid, self.params)

        for fluid in self.fluids:
            # Call the Sources handler
            self._sources_handler(fluid, dt)

    def transport(self, dt: float):
        """
        Compute transport (advection).

        Translated from algogas.c - Transport function.

        FARGO3D transport order (from transport.c):
        1. Z transport (with total velocity)
        2. Y transport (with total velocity)
        3. X transport (with FARGO residual velocity for FARGO mode)

        Args:
            dt: Time step
        """
        # Create Transport handler if not exists
        if not hasattr(self, '_transport_handler'):
            self._transport_handler = Transport(self.grid, self.params)

        # Get isothermal flag - FARGO3D only transports energy for ADIABATIC simulations
        isothermal = not self.params.get("ADIABATIC", False)

        for fluid in self.fluids:
            # At this point, Sources has already updated vx, vy, vz, vx_temp, vy_temp, vz_temp
            # Both vx and vx_temp contain the same values (total velocity after Sources)
            # FARGO3D uses the velocity fields directly for Z/Y transport

            # Z and Y transport use vx, vy, vz (total velocity for FARGO)
            # FARGO3D transport.c: Z and Y happen BEFORE ComputeResidual
            self._transport_handler(fluid, dt, isothermal=isothermal)

            # FARGO: X transport with residual velocity
            # FARGO3D transport.c: ComputeResidual happens just before X advection
            if not self.params.get("STANDARD", False):
                # Compute FARGO residual from vx (post-transport velocity)
                # This sets: vx = residual, vx_temp = fractional residual
                fargo_step(fluid, self.grid, dt, self.omega_frame, isothermal=isothermal)

                # X transport with fractional residual velocity (vx_temp)
                self._transport_handler.transport_x_only(fluid, dt, isothermal=isothermal)

                # Shift after X advection: shifts density and momenta, reconstructs total velocity
                from ..fargo.algorithm import fargo_shift
                fargo_shift(fluid, self.grid, omega_frame=self.omega_frame, isothermal=isothermal)

        # Fill ghost cells
        for fluid in self.fluids:
            fill_ghost_cells(fluid, self.grid)

        # Apply boundary conditions after transport
        for fluid in self.fluids:
            apply_boundary_conditions(fluid, self.grid, self.params, self.time_info.physical_time)
    
    def write_outputs(self, output_number: int):
        """
        Write output files.

        Translated from output.c.

        Args:
            output_number: Output number
        """
        # Create output subdirectory
        output_path = os.path.join(self.output_dir, f"output{output_number:04d}")
        os.makedirs(output_path, exist_ok=True)

        # Write each fluid's fields
        for fluid in self.fluids:
            # Write density
            self._write_field(fluid.density, output_path, f"{fluid.name}_density")

            # Write velocities
            self._write_field(fluid.vx, output_path, f"{fluid.name}_vx")
            self._write_field(fluid.vy, output_path, f"{fluid.name}_vy")
            self._write_field(fluid.vz, output_path, f"{fluid.name}_vz")

            # Write energy (if present)
            if fluid.energy is not None:
                self._write_field(fluid.energy, output_path, f"{fluid.name}_energy")

        # Save full state for resumption
        self.write_state(output_path)
    
    def _write_field(self, field: Field, path: str, name: str):
        """
        Write a single field to file.
        
        Args:
            field: Field object
            path: Output path
            name: Field name
        """
        import numpy as np
        
        # Get numpy array
        data = field.numpy()
        
        # Write as VTK (simple format)
        vtk_file = os.path.join(path, f"{name}.vtk")
        with open(vtk_file, 'w') as f:
            f.write("# vtk DataFile Version 3.0\n")
            f.write(f"FARGO3D Python - {name}\n")
            f.write("ASCII\n")
            f.write("DATASET STRUCTURED_POINTS\n")
            f.write(f"DIMENSIONS {field.nx} {field.ny} {field.nz}\n")
            f.write(f"ORIGIN 0 0 0\n")
            f.write(f"SPACING 1 1 1\n")
            f.write(f"POINT_DATA {field.nx * field.ny * field.nz}\n")
            f.write(f"SCALARS {name} double 1\n")
            f.write("LOOKUP_TABLE default\n")
            
            # Write data
            for k in range(field.nz):
                for j in range(field.ny):
                    for i in range(field.nx):
                        f.write(f"{data[i, j, k]:.6e}\n")
    
    def write_state(self, output_path: str):
        """
        Write full simulation state for resumption.

        Saves time info, grid, and all fluid fields to allow resuming.

        Args:
            output_path: Directory path to save state
        """
        import json
        import numpy as np

        os.makedirs(output_path, exist_ok=True)

        # Save time info
        state_info = {
            "timestep": self.time_info.timestep,
            "physical_time": self.time_info.physical_time,
            "dt": self.time_info.dt,
            "setup_name": self.setup_name,
            "nfluids": len(self.fluids),
        }
        with open(os.path.join(output_path, "state.json"), 'w') as f:
            json.dump(state_info, f, indent=2)

        # Save grid data
        np.savez(
            os.path.join(output_path, "grid.npz"),
            xmed=self.grid.xmed,
            ymed=self.grid.ymed,
            zmed=self.grid.zmed,
            xmin=self.grid.xmin,
            ymin=self.grid.ymin,
            zmin=self.grid.zmin,
            dx=self.grid.dx,
            dy=self.grid.dy,
            dz=self.grid.dz,
        )

        # Save all fluid fields
        for fluid in self.fluids:
            fluid_path = os.path.join(output_path, fluid.name)
            os.makedirs(fluid_path, exist_ok=True)

            np.save(os.path.join(fluid_path, "density.npy"), fluid.density.numpy())
            np.save(os.path.join(fluid_path, "vx.npy"), fluid.vx.numpy())
            np.save(os.path.join(fluid_path, "vy.npy"), fluid.vy.numpy())
            np.save(os.path.join(fluid_path, "vz.npy"), fluid.vz.numpy())

            if fluid.energy is not None:
                np.save(os.path.join(fluid_path, "energy.npy"), fluid.energy.numpy())

    def load_state(self, output_path: str):
        """
        Load simulation state from output directory.

        Args:
            output_path: Directory path containing saved state
        """
        import json
        import numpy as np

        # Load time info
        state_file = os.path.join(output_path, "state.json")
        if os.path.exists(state_file):
            with open(state_file, 'r') as f:
                state_info = json.load(f)
            self.time_info.timestep = state_info["timestep"]
            self.time_info.physical_time = state_info["physical_time"]
            self.time_info.dt = state_info.get("dt", 0.0)
        else:
            # Try to infer timestep from directory name (e.g., output0005)
            import re
            match = re.search(r'output(\d+)', output_path)
            if match:
                self.time_info.timestep = int(match.group(1))
                self.time_info.physical_time = 0.0
            else:
                raise ValueError(f"Cannot determine timestep from {output_path}")

        # Load fluid fields
        for fluid in self.fluids:
            fluid_path = os.path.join(output_path, fluid.name)

            if os.path.exists(fluid_path):
                def load_to_field(field, filepath):
                    """Load numpy array into field, converting to torch if needed."""
                    arr = np.load(filepath)
                    if fluid.use_gpu:
                        field.data[:] = torch.from_numpy(arr).to(field.data.device)
                    else:
                        field.data[:] = arr

                load_to_field(fluid.density, os.path.join(fluid_path, "density.npy"))
                load_to_field(fluid.vx, os.path.join(fluid_path, "vx.npy"))
                load_to_field(fluid.vy, os.path.join(fluid_path, "vy.npy"))
                load_to_field(fluid.vz, os.path.join(fluid_path, "vz.npy"))

                energy_file = os.path.join(fluid_path, "energy.npy")
                if os.path.exists(energy_file) and fluid.energy is not None:
                    load_to_field(fluid.energy, energy_file)
            else:
                # Fallback: try loading from VTK files
                self._load_field_from_vtk(fluid.density, output_path, f"{fluid.name}_density")
                self._load_field_from_vtk(fluid.vx, output_path, f"{fluid.name}_vx")
                self._load_field_from_vtk(fluid.vy, output_path, f"{fluid.name}_vy")
                self._load_field_from_vtk(fluid.vz, output_path, f"{fluid.name}_vz")
                if fluid.energy is not None:
                    self._load_field_from_vtk(fluid.energy, output_path, f"{fluid.name}_energy")

    def _load_field_from_vtk(self, field: Field, path: str, name: str):
        """
        Load a single field from VTK file.

        Args:
            field: Field object to load into
            path: Directory path
            name: Field name
        """
        import numpy as np

        vtk_file = os.path.join(path, f"{name}.vtk")
        if not os.path.exists(vtk_file):
            raise FileNotFoundError(f"Cannot find {vtk_file}")

        with open(vtk_file, 'r') as f:
            lines = f.readlines()

        # Find the data section
        data_start = None
        for i, line in enumerate(lines):
            if "LOOKUP_TABLE" in line:
                data_start = i + 1
                break

        if data_start is None:
            raise ValueError(f"Invalid VTK file format: {vtk_file}")

        # Read data values
        values = []
        for line in lines[data_start:]:
            line = line.strip()
            if line:
                values.append(float(line))

        # Reshape to field dimensions
        data = np.array(values).reshape((field.nx, field.ny, field.nz))
        field.data[:] = data

    def __repr__(self) -> str:
        return f"Simulation(setup='{self.setup_name}', grid={self.grid}, nfluids={len(self.fluids)})"