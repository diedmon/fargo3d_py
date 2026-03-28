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

from .grid import Grid, CoordinateSystem
from .field import Field, Field2D, allocate_fields
from .fluid import Fluid, create_fluids, GAS, DUST
from .parameters import Parameters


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
    ):
        """
        Initialize a simulation.
        
        Args:
            param_file: Path to parameter file
            params: Pre-existing Parameters object
            setup_name: Name of the setup
            use_gpu: Whether to use GPU
        """
        self.setup_name = setup_name
        self.use_gpu = use_gpu
        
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
        xmin = self.params.get("XMIN", 0.0)
        xmax = self.params.get("XMAX", 2.0 * 3.14159265359)
        ymin = self.params.get("YMIN", 0.1)
        ymax = self.params.get("YMAX", 2.0)
        zmin = self.params.get("ZMIN", -0.5)
        zmax = self.params.get("ZMAX", 0.5)
        
        # Get spacing
        spacing = self.params.get("SPACING", "N")
        log_grid = spacing == "L" or self.params.get("LOGGRID", False)
        
        # Create grid
        self.grid = Grid(
            nx=nx,
            ny=ny,
            nz=nz,
            coordsys=coordsys,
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
        
        # Write initial output
        self.write_outputs(0)
        
        # Main loop
        print(f"Starting simulation: {self.setup_name}")
        print(f"Grid: nx={self.grid.nx}, ny={self.grid.ny}, nz={self.grid.nz}")
        print(f"Total steps: {ntot}")
        
        for i in range(1, ntot + 1):
            # Time step loop
            self.time_info.timestep = i
            
            # Inner time stepping loop (CFL-controlled)
            dtemp = 0.0
            while dtemp < dt:
                # Compute CFL time step
                step_dt = self.compute_cfl()
                
                # Adjust final step
                if dtemp + step_dt > dt:
                    step_dt = dt - dtemp
                
                # Sources step
                self.sources(step_dt)
                
                # Transport step
                self.transport(step_dt)
                
                # Update time
                dtemp += step_dt
                self.time_info.physical_time += step_dt
                self.time_info.dt = step_dt
            
            # Write outputs at intervals
            if i % ninterm == 0:
                self.write_outputs(i // ninterm)
                print(f"Output {i // ninterm} at t = {self.time_info.physical_time:.4f}")
        
        print("Simulation complete!")
    
    def compute_cfl(self) -> float:
        """
        Compute CFL time step.
        
        Translated from cfl.c.
        
        Returns:
            Time step satisfying CFL condition
        """
        cfl_factor = self.params.get("CFL", 0.5)
        
        min_dt = float('inf')
        
        for fluid in self.fluids:
            # Get maximum velocities
            vx_max = fluid.vx.data.max() if not self.use_gpu else fluid.vx.data.max().item()
            vy_max = fluid.vy.data.max() if not self.use_gpu else fluid.vy.data.max().item()
            vz_max = fluid.vz.data.max() if not self.use_gpu else fluid.vz.data.max().item()
            
            # Get sound speed
            if self.params.get("ADIABATIC", False) and fluid.energy is not None:
                gamma = self.params.get("GAMMA", 1.4)
                # cs = sqrt(gamma * P / rho)
                cs = 1.0  # Simplified
            else:
                cs = self.params.get("CS", 1.0)
            
            # Get minimum cell sizes
            dx_min = self.grid.get_min_dx()
            dy_min = self.grid.dy.min() if hasattr(self.grid.dy, 'min') else self.grid.dy
            dz_min = self.grid.dz.min() if hasattr(self.grid.dz, 'min') else self.grid.dz
            
            # Compute time step from each direction
            if vx_max + cs > 0:
                dt_x = dx_min / (vx_max + cs)
                min_dt = min(min_dt, dt_x)
            
            if vy_max + cs > 0:
                dt_y = dy_min / (vy_max + cs)
                min_dt = min(min_dt, dt_y)
            
            if vz_max + cs > 0:
                dt_z = dz_min / (vz_max + cs)
                min_dt = min(min_dt, dt_z)
        
        # Apply CFL safety factor
        return cfl_factor * min_dt
    
    def sources(self, dt: float):
        """
        Compute source terms.
        
        Translated from algogas.c - Sources function.
        
        Args:
            dt: Time step
        """
        for fluid in self.fluids:
            # Compute pressure (for adiabatic)
            if self.params.get("ADIABATIC", False) and fluid.energy is not None:
                self.compute_pressure(fluid)
            
            # Compute gravitational potential (if planets)
            if self.planetary_system is not None:
                self.compute_potential(fluid, dt)
            
            # Substep 1: momentum source terms
            self.substep1(fluid, dt)
            
            # Substep 2: velocity update
            self.substep2(fluid, dt)
            
            # Substep 3: energy update (adiabatic)
            if self.params.get("ADIABATIC", False) and fluid.energy is not None:
                self.substep3(fluid, dt)
    
    def transport(self, dt: float):
        """
        Compute transport (advection).
        
        Translated from algogas.c - Transport function.
        
        Args:
            dt: Time step
        """
        for fluid in self.fluids:
            # FARGO algorithm (if enabled)
            if not self.params.get("STANDARD", False):
                self.fargo_step(fluid, dt)
            
            # Van Leer advection
            self.van_leer_advection(fluid, dt)
    
    def substep1(self, fluid: Fluid, dt: float):
        """
        Substep 1: Compute momentum source terms.
        
        Translated from substep1_x.c, substep1_y.c, substep1_z.c.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - actual implementation depends on coordinate system
        pass
    
    def substep2(self, fluid: Fluid, dt: float):
        """
        Substep 2: Update velocities.
        
        Translated from substep2_a.c, substep2_b.c.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - actual implementation depends on coordinate system
        pass
    
    def substep3(self, fluid: Fluid, dt: float):
        """
        Substep 3: Update energy.
        
        Translated from substep3.c.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - actual implementation depends on coordinate system
        pass
    
    def fargo_step(self, fluid: Fluid, dt: float):
        """
        FARGO algorithm step.
        
        Translated from advect_shift.c, compute_vmed.c.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - will be implemented in fargo module
        pass
    
    def van_leer_advection(self, fluid: Fluid, dt: float):
        """
        Van Leer advection scheme.
        
        Translated from vanleer_x_a.c, vanleer_x_b.c, etc.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - will be implemented in advection module
        pass
    
    def compute_pressure(self, fluid: Fluid):
        """
        Compute pressure field.
        
        Translated from CompPresAd.c, CompPresIso.c.
        
        Args:
            fluid: Fluid object
        """
        # Placeholder - will be implemented in hydro module
        pass
    
    def compute_potential(self, fluid: Fluid, dt: float):
        """
        Compute gravitational potential.
        
        Translated from potential.c.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Placeholder - will be implemented in planets module
        pass
    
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
    
    def __repr__(self) -> str:
        return f"Simulation(setup='{self.setup_name}', grid={self.grid}, nfluids={len(self.fluids)})"