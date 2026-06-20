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
from ..hydro.transport_new import Transport
from ..hydro.momenta import compute_all_momenta, new_velocity_x, new_velocity_y, new_velocity_z
from ..fargo.algorithm import fargo_step, compute_vmed
from ..boundary.ghosts import fill_ghost_cells, fill_ghost_cells_x, fill_ghost_cells_y, fill_ghost_cells_z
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
    from ..planets.system import (
        PlanetarySystem,
        create_planetary_system,
        create_planetary_system_from_config,
    )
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

        # Keep backend information in the parameter set so translated modules
        # that mirror FARGO3D's optional GPU paths can allocate on the right
        # backend without having to infer it later.
        if hasattr(self.params, "set"):
            self.params.set("USE_GPU", use_gpu)
            self.params.set("DEVICE", "cuda" if use_gpu else "cpu")
        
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

    def _get_inline_planet_config(self) -> Optional[Any]:
        config = getattr(self, "_planet_config", None)
        if isinstance(config, dict):
            return config
        if isinstance(config, list) and all(isinstance(item, dict) for item in config):
            return config
        return None

    def _resolve_planet_config_path(self, config_name: str) -> Optional[str]:
        if not config_name or config_name.upper() == "NONE":
            return None

        candidates = [
            config_name,
            os.path.join(os.getcwd(), config_name),
            os.path.join(os.getcwd(), f"{config_name}.cfg"),
        ]

        workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        candidates.extend([
            os.path.join(workspace_root, "fargo3d", "planets", config_name),
            os.path.join(workspace_root, "fargo3d", "planets", f"{config_name}.cfg"),
        ])

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def _initialize_planetary_system(self):
        if not HAS_PLANETS or self.planetary_system is not None:
            return

        inline_config = self._get_inline_planet_config()
        if inline_config is not None:
            self.planetary_system = create_planetary_system_from_config(
                inline_config,
                gravitational_constant=self.params.get("G", 1.0),
                star_mass=self.params.get("MSTAR", 1.0),
                eccentricity=self.params.get("ECCENTRICITY", 0.0),
                inclination=self.params.get("INCLINATION", 0.0),
            )
            return

        planet_config = str(self.params.get("PLANETCONFIG", "NONE"))
        if planet_config.upper() == "NONE":
            return

        config_path = self._resolve_planet_config_path(planet_config)
        if config_path is not None:
            self.planetary_system = create_planetary_system(config_path)

    def _ensure_potential_field(self) -> Field:
        potential = self.fields.get("potential")
        if potential is None:
            potential = Field(
                name="potential",
                nx=self.grid.nx,
                ny=self.grid.ny,
                nz=self.grid.nz,
                grid=self.grid,
                use_gpu=self.use_gpu,
            )
            self.fields["potential"] = potential

        for fluid in self.fluids:
            fluid.potential = potential
        return potential

    def _update_planetary_potential(self):
        if self.planetary_system is None or self.planetary_system.n_planets == 0:
            return

        potential = self._ensure_potential_field()
        compute_total_potential(
            potential.data,
            self.planetary_system,
            self.grid,
            params=self.params,
            physical_time=self.time_info.physical_time,
        )

    def _advance_planetary_system(self, dt: float):
        if self.planetary_system is None or self.planetary_system.n_planets == 0:
            return

        gravitational_constant = self.params.get("G", 1.0)
        star_mass = self.params.get("MSTAR", 1.0)
        indirect_term = bool(self.params.get("INDIRECTTERM", False))
        subcycling = 5
        sub_dt = dt / float(subcycling)

        # Match FARGO3D potential.c: advance the system with RK5 subcycling
        # inside the hydro substep after the potential is refreshed.
        # p3diso planets do not feel the disk, so AdvanceSystemFromDisk(dt)
        # would be a no-op for this setup.
        #
        # CRITICAL: FARGO3D advances the orbit with subcycling (5 substeps),
        # then rotates the planet's azimuthal phase by OMEGAFRAME*dt ONCE.
        # Python must do the same - rotate AFTER subcycling, not inside it.
        for _ in range(subcycling):
            self.planetary_system.advance_rk5(
                sub_dt,
                gravitational_constant=gravitational_constant,
                star_mass=star_mass,
                indirect_term=indirect_term,
            )

        # Rotate the planet's azimuthal position by OMEGAFRAME*dt (once per full step)
        self.planetary_system.rotate(self.omega_frame * dt)
    
    @property
    def coordinate_system(self):
        """Get the coordinate system."""
        return self.grid.coordsys if hasattr(self, 'grid') else None
    
    @coordinate_system.setter
    def coordinate_system(self, value):
        """Set the coordinate system."""
        if hasattr(self, 'grid'):
            self.grid.coordsys = value
            # Rebuild geometry-dependent arrays when the coordinate system
            # changes after grid construction.
            self.grid._init_sizes()
            self.grid._init_volumes()
            for attr in list(vars(self.grid)):
                if attr.startswith('_geom_cache_'):
                    delattr(self.grid, attr)
        else:
            self._pending_coordsys = value
    
    def _init_from_params(self):
        """Initialize simulation from parameters."""
        # Load boundary conditions from .bound file
        from ..boundary.conditions import load_boundary_config
        updated_params = load_boundary_config(self.params.params)
        # Use the set method to properly add boundary conditions
        for key, value in updated_params.items():
            if not hasattr(self.params, 'get') or self.params.get(key, None) is None:
                self.params.set(key, value)
        
        # Get grid dimensions
        nx = self.params.get("NX", 64)
        ny = self.params.get("NY", 64)
        nz = self.params.get("NZ", 64)
        
        # Get coordinate system
        pending_coordsys = getattr(self, "_pending_coordsys", None)
        if pending_coordsys is not None:
            coordsys = pending_coordsys
        else:
            coord_str = str(self.params.get("COORDINATESYSTEM", "cylindrical")).lower()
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
        spacing = self.params.get("SPACING", "Lin")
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
        if self.params.get("OMEGAFRAME0", None) is None:
            self.params.set("OMEGAFRAME0", self.omega_frame)
    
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

        self._initialize_planetary_system()

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Check if resuming from a saved state
        start_step = 1
        if self.resume_from is not None:
            self.load_state(self.resume_from)
            self._prepare_initial_boundaries_and_damping()
            start_step = self.time_info.timestep + 1
            print(f"Resuming from {self.resume_from} at step {self.time_info.timestep}")
        else:
            # Initialize conditions if not resuming
            # This sets up the initial density, velocity, and energy fields
            self.init_conditions()
            self._prepare_initial_boundaries_and_damping()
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

                self._cache_planet_force_density()

# Sources step
                self.sources(step_dt)
                
                # DEBUG: Check state after sources
                
                if i <= 2 and dtemp == 0.0:
                    vx_min = self.fluids[0].vx.data.min().item() if HAS_TORCH and isinstance(self.fluids[0].vx.data, torch.Tensor) else np.min(self.fluids[0].vx.data)
                    vx_max = self.fluids[0].vx.data.max().item() if HAS_TORCH and isinstance(self.fluids[0].vx.data, torch.Tensor) else np.max(self.fluids[0].vx.data)
                    dens_min = self.fluids[0].density.data.min().item() if HAS_TORCH and isinstance(self.fluids[0].density.data, torch.Tensor) else np.min(self.fluids[0].density.data)
                    print(f"  After sources: vx=[{vx_min:.3f}, {vx_max:.3f}], dens_min={dens_min:.3e}")
                
                if step_dt<1e-8:
                    raise RuntimeError(f"Time step too small at step {i}: dt={step_dt:.2e}, dtemp={dtemp:.2e}. Simulation may be unstable.")
                
                # Transport step
                self.transport(step_dt)

                # Stockholm damping: FARGO3D applies this inside the substep
                # loop (after every transport call), not once per outer step.
                # Without per-substep damping the inner boundary cells blow up
                # exponentially (~8% per substep) because ghost-cell flux is
                # not damped between transport calls.
                if self.params.get('STOCKHOLM', False) or self.params.get('DAMPINGZONE', 0) > 0:
                    self._apply_stockholm_damping(step_dt)

                # Match FARGO3D main.c: Floor() only runs when compiled with
                # -DFLOOR, so density should not be clamped unconditionally.
                if self.params.get("FLOOR", False):
                    density_floor = self.params.get("DENSITYFLOOR", 1.0e-11)
                    for fluid in self.fluids:
                        if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
                            fluid.density.data.clamp_(min=density_floor)
                        else:
                            fluid.density.data = np.maximum(fluid.density.data, density_floor)
                        # For adiabatic runs, also floor the energy so pressure stays
                        # positive when density hits its floor.  The floor is set so
                        # the specific internal energy never drops below the initial
                        # value at the inner boundary (cs² / (γ-1)).
                        if fluid.energy is not None and self.params.get("ADIABATIC", False):
                            gamma = self.params.get("GAMMA", 1.4)
                            h_p   = self.params.get("ASPECTRATIO", 0.1)
                            r_min = self.params.get("YMIN", 0.05)
                            cs2_inner = h_p * h_p / r_min   # GM=1, q=0 (flat h)
                            e_floor = density_floor * cs2_inner / (gamma - 1.0)
                            if HAS_TORCH and isinstance(fluid.energy.data, torch.Tensor):
                                fluid.energy.data.clamp_(min=e_floor)
                            else:
                                fluid.energy.data = np.maximum(fluid.energy.data, e_floor)

                # Note: FARGO3D does NOT clamp velocities. Velocity fields are
                # left unbounded — only density is floored at 1e-11. If NaN
                # appear, the root cause is a numerical bug, not a clamping
                # issue. Artificial velocity floors create O(1/Δx) gradients
                # that collapse the CFL condition, as observed previously.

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

            self._post_outer_step(i, ninterm)
            
            # Write outputs at intervals
            if i % ninterm == 0:
                # Check for NaN before writing
                for fluid in self.fluids:
                    if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
                        if torch.any(torch.isnan(fluid.density.data)):
                            print(f"WARNING: NaN detected in density before output {i // ninterm}")
                        if torch.any(torch.isnan(fluid.vx.data)):
                            print(f"WARNING: NaN detected in vx before output {i // ninterm}")
                    else:
                        if np.any(np.isnan(fluid.density.data)):
                            print(f"WARNING: NaN detected in density before output {i // ninterm}")
                        if np.any(np.isnan(fluid.vx.data)):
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

        FARGO3D flow (from algogas.c lines 116-118):
        1. Sources updates vx_temp, vy_temp, vz_temp
        2. copy_velocities(VTEMP2V) - copies temp to main fields
        3. FillGhosts(PrimitiveVariables()) - fills ghost cells
        4. copy_velocities(V2VTEMP) - copies main to temp (both same now)

        Args:
            dt: Time step
        """
        # Create Sources handler if not exists
        if not hasattr(self, '_sources_handler'):
            self._sources_handler = Sources(self.grid, self.params)

        if self.planetary_system is not None:
            # Match FARGO3D potential.c: refresh Pot from the current planetary
            # state, then advance/rotate the system inside this hydro substep.
            self._update_planetary_potential()
            self._advance_planetary_system(dt)

        for fluid in self.fluids:
            # Call the Sources handler (updates vx_temp, vy_temp, vz_temp)
            self._sources_handler(fluid, dt)
            
            # CRITICAL: FARGO3D algogas.c lines 116-118
            # After Sources, copy updated velocities from temp to main fields
            # Then apply the setup-specific primitive boundaries via FillGhosts().
            # Then copy back to temp (so both vx and vx_temp are the same)
            fluid.copy_velocities_from_temp()  # VTEMP2V
            
            # FARGO3D's FillGhosts(PrimitiveVariables()) applies the actual setup
            # boundaries here, not a generic open/outflow copy in Y/Z.
            if self.grid.nghx > 0:
                fill_ghost_cells_x(fluid, self.grid)
            apply_boundary_conditions(fluid, self.grid, self.params, self.time_info.physical_time)
            
            # Copy back to temp fields (V2VTEMP)
            fluid.copy_velocities_to_temp()

    def transport(self, dt: float):
        """
        Compute transport (advection).

        Translated from algogas.c - Transport function.

        FARGO3D transport order (from transport.c):
        1. Compute momenta from velocities
        2. Z transport (with total velocity)
        3. Y transport (with total velocity)
        4. X transport (with FARGO residual velocity for FARGO mode)
        5. Reconstruct velocities from momenta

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
            
            # Step 1: Z and Y transport (computes momenta internally)
            # This calls compute_all_momenta, transports density and momenta
            self._transport_handler(fluid, dt, isothermal=isothermal)

            # Step 2: FARGO X transport with residual velocity
            if not self.params.get("STANDARD", False):
                # Compute FARGO residual from vx (post-transport velocity)
                # This sets: vx = residual, vx_temp = fractional residual
                fargo_step(fluid, self.grid, dt, self.omega_frame, isothermal=isothermal)

                # X transport with fractional residual velocity (vx_temp)
                self._transport_handler.transport_x_only(fluid, dt, isothermal=isothermal)

                # Shift after X advection and reconstruct velocities
                # fargo_shift does ALL reconstruction for FARGO mode
                from ..fargo.algorithm import fargo_shift
                fargo_shift(fluid, self.grid, omega_frame=self.omega_frame, isothermal=isothermal)
            else:
                # Step 3: For STANDARD mode, reconstruct velocities from transported momenta
                # This uses volume-weighted averages to get stable velocities
                new_velocity_x(fluid, self.grid, self.omega_frame)
                new_velocity_y(fluid, self.grid, self.omega_frame)
                new_velocity_z(fluid, self.grid, self.omega_frame)

        # FARGO3D main.c applies Stockholm damping before the end-of-step
        # FillGhosts(PrimitiveVariables()) call.
        if self.params.get('STOCKHOLM', False) or self.params.get('DAMPINGZONE', 0) > 0:
            self._apply_stockholm_damping(dt)

        # Match FARGO3D FillGhosts(PrimitiveVariables()):
        # boundaries() handles Y/Z primitive ghosts, while Fill_GhostsX() handles
        # periodic X wrapping. Avoid generic Y/Z open-copy fills here because
        # they do not exist in the C path and can overwrite setup-specific ghosts.
        for fluid in self.fluids:
            if self.grid.nghx > 0:
                fill_ghost_cells_x(fluid, self.grid)

        for fluid in self.fluids:
            apply_boundary_conditions(fluid, self.grid, self.params, self.time_info.physical_time)

    def _prepare_initial_boundaries_and_damping(self):
        """Match FARGO3D's pre-loop FillGhosts() and init_stockholm() order."""
        for fluid in self.fluids:
            if self.grid.nghx > 0:
                fill_ghost_cells_x(fluid, self.grid)
            apply_boundary_conditions(fluid, self.grid, self.params, self.time_info.physical_time)
            fluid.copy_velocities_to_temp()

        if self.params.get('STOCKHOLM', False) or self.params.get('DAMPINGZONE', 0) > 0:
            if not hasattr(self, '_stockholm'):
                from ..stockholm import StockholmDamping
                self._stockholm = StockholmDamping(self.grid, self.params)
            for fluid in self.fluids:
                self._stockholm.initialize(fluid)

    def _apply_stockholm_damping(self, dt: float):
        """
        Apply Stockholm damping to maintain equilibrium near boundaries.
        
        This is called after transport to prevent wave reflections and
        maintain the initial disk structure near the boundaries.
        
        Args:
            dt: Time step
        """
        if not hasattr(self, '_stockholm'):
            from ..stockholm import StockholmDamping
            self._stockholm = StockholmDamping(self.grid, self.params)

        # Apply damping to all fluids
        for fluid in self.fluids:
            self._stockholm.apply(fluid, dt)
    
    def _compute_total_angular_momentum(self):
        """Compute total angular momentum in the domain."""
        fluid = self.fluids[0]
        rho = fluid.density.data
        vx = fluid.vx.data
        
        nx, ny, nz = rho.shape
        nghy = fluid.density.nghy
        nghz = fluid.density.nghz
        
        ymed = self.grid.ymed
        zmed = self.grid.zmed
        
        omega_frame = self.omega_frame
        
        total_L = 0.0
        if HAS_TORCH and isinstance(rho, torch.Tensor):
            for j in range(nghy, nghy + self.grid.ny):
                r = ymed[j]
                for k in range(nghz, nghz + self.grid.nz):
                    theta = zmed[k]
                    rcyl = r * np.sin(theta)
                    
                    for i in range(nx):
                        L_cell = (vx[i, j, k].item() + omega_frame * rcyl) * rcyl * rho[i, j, k].item()
                        total_L += L_cell
        else:
            for j in range(nghy, nghy + self.grid.ny):
                r = ymed[j]
                for k in range(nghz, nghz + self.grid.nz):
                    theta = zmed[k]
                    rcyl = r * np.sin(theta)
                    
                    for i in range(nx):
                        L_cell = (vx[i, j, k] + omega_frame * rcyl) * rcyl * rho[i, j, k]
                        total_L += L_cell
        
        return total_L

    def _post_outer_step(self, step_index: int, ninterm: int):
        """
        Setup-specific end-of-step output hook.

        FARGO3D uses this stage for sidecar files such as bigplanet*.dat after
        the outer hydro step completes. The base simulation does nothing.
        """
        return None

    def _cache_planet_force_density(self):
        """
        Cache FARGO3D's Total_Density state for planet force sidecar outputs.

        In the C code, ComputeForce() reads the global Total_Density field,
        which is refreshed at the start of each inner hydro substep and then
        reused later when tqwk/bigplanet files are written. For parity we keep
        a snapshot of that pre-source density state instead of recomputing from
        the already-updated fluid density at output time.
        """
        if self.planetary_system is None or self.planetary_system.n_planets == 0:
            self._planet_force_density = None
            return
        if not self.fluids:
            self._planet_force_density = None
            return

        density = self.fluids[0].density.data
        if HAS_TORCH and isinstance(density, torch.Tensor):
            total_density = density.clone()
            for fluid in self.fluids[1:]:
                total_density = total_density + fluid.density.data
        else:
            total_density = np.array(density, copy=True)
            for fluid in self.fluids[1:]:
                total_density = total_density + fluid.density.data

        self._planet_force_density = total_density
    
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
        Load simulation state from output directory or HDF5 file.

        Args:
            output_path: Directory path containing saved state, or path to HDF5 file
        """
        import json
        import numpy as np

        # Check if this is an HDF5 file
        if output_path.endswith('.h5') or output_path.endswith('.hdf5'):
            self._load_state_from_hdf5(output_path)
            return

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

    def _load_state_from_hdf5(self, hdf5_path: str):
        """
        Load simulation state from HDF5 file.

        Handles both old format (full arrays with ghost cells) and new format
        (active cells only). Automatically detects format and expands if needed.

        Args:
            hdf5_path: Path to HDF5 file containing saved state
        """
        try:
            import h5py
        except ImportError:
            raise ImportError("h5py is required for HDF5 state loading")

        if not os.path.exists(hdf5_path):
            raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

        with h5py.File(hdf5_path, 'r') as f:
            # Load time info from attributes
            self.time_info.timestep = int(f.attrs.get('timestep', 0))
            self.time_info.physical_time = float(f.attrs.get('physical_time', 0.0))
            self.time_info.dt = float(f.attrs.get('dt', 0.0))

            print(f"  Loaded timestep: {self.time_info.timestep}")
            print(f"  Physical time: {self.time_info.physical_time:.6f}")
            print(f"  dt: {self.time_info.dt:.6e}")

            # Restore grid geometry from the saved state.
            # The CFD grid may differ subtly from fresh parameter-derived grids,
            # causing incorrect CFL (wrong cell sizes). Always load grid from file.
            if 'grid' in f:
                grid_group = f['grid']
                for key_attr in ('nx', 'ny', 'nz'):
                    if key_attr in grid_group.attrs:
                        print(f"  Grid {key_attr}: {grid_group.attrs[key_attr]}")

                # Restore cell boundary arrays (these define the mesh)
                for key in ('xmed', 'ymed', 'zmed', 'xmin', 'ymin', 'zmin', 'dx', 'dy', 'dz'):
                    if key in grid_group:
                        arr = np.array(grid_group[key])
                        existing = getattr(self.grid, key, None)
                        if existing is not None:
                            if len(existing) == len(arr):
                                np.copyto(existing, arr)
                                print(f"  Restored grid.{key} (length {len(arr)})")
                            else:
                                print(
                                    f"  Warning: grid.{key} length mismatch "
                                    f"(file={len(arr)}, current={len(existing)}), skipping"
                                )
                        else:
                            print(f"  Note: grid has no attribute '{key}', storing as fallback")
                            setattr(self.grid, key, arr)
                else:
                    # 'for' completed without break; check if any grid data was found
                    pass

            # Load fluid fields
            for fluid in self.fluids:
                if fluid.name not in f:
                    print(f"  Warning: Fluid '{fluid.name}' not found in HDF5 file")
                    continue

                fluid_group = f[fluid.name]

                def load_to_field(field, dataset_name):
                    """Load numpy array from HDF5 into field, handling active cells."""
                    if dataset_name not in fluid_group:
                        print(f"  Warning: Dataset '{dataset_name}' not found for fluid '{fluid.name}'")
                        return

                    arr = np.array(fluid_group[dataset_name])
                    if field.data is None:
                        return
                    
                    # Get ghost cell counts from the field
                    nghx = field.nghx
                    nghy = field.nghy
                    nghz = field.nghz
                    
                    # Check if the array is smaller than the field (active cells only)
                    # Field shape: [nx + 2*nghx, ny + 2*nghy, nz + 2*nghz]
                    # Active array shape: [nx, ny, nz]
                    field_shape = field.data.shape
                    arr_shape = arr.shape
                    
                    if arr_shape == field_shape:
                        # Old format: full arrays with ghost cells
                        if HAS_TORCH and fluid.use_gpu:
                            field.data[:] = torch.from_numpy(arr).to(field.data.device)
                        else:
                            field.data[:] = arr
                    elif arr_shape[0] <= field_shape[0] and arr_shape[1] <= field_shape[1] and arr_shape[2] <= field_shape[2]:
                        # New format: active cells only - need to expand
                        # Create a zero array with full field size
                        if HAS_TORCH and fluid.use_gpu:
                            full_arr = torch.zeros_like(field.data)
                            # Place active cells in the center: [nghx:nghx+nx, nghy:nghy+ny, nghz:nghz+nz]
                            full_arr[nghx:nghx + arr_shape[0],
                                    nghy:nghy + arr_shape[1],
                                    nghz:nghz + arr_shape[2]] = torch.from_numpy(arr).to(field.data.device)
                            field.data[:] = full_arr
                        else:
                            full_arr = np.zeros_like(field.data)
                            full_arr[nghx:nghx + arr_shape[0],
                                    nghy:nghy + arr_shape[1],
                                    nghz:nghz + arr_shape[2]] = arr
                            field.data[:] = full_arr
                        
                        # Fill ghost cells using open boundary (copy from nearest active cell)
                        # X ghosts
                        if nghx > 0:
                            field.data[:nghx, :, :] = field.data[nghx:nghx+1, :, :]
                            field.data[nghx + arr_shape[0]:, :, :] = field.data[nghx + arr_shape[0] - 1:nghx + arr_shape[0], :, :]
                        # Y ghosts
                        if nghy > 0:
                            field.data[:, :nghy, :] = field.data[:, nghy:nghy+1, :]
                            field.data[:, nghy + arr_shape[1]:, :] = field.data[:, nghy + arr_shape[1] - 1:nghy + arr_shape[1], :]
                        # Z ghosts
                        if nghz > 0:
                            field.data[:, :, :nghz] = field.data[:, :, nghz:nghz+1]
                            field.data[:, :, nghz + arr_shape[2]:] = field.data[:, :, nghz + arr_shape[2] - 1:nghz + arr_shape[2]]
                    else:
                        raise ValueError(f"Array shape {arr_shape} is larger than field shape {field_shape}")
                    
                    print(f"  Loaded {fluid.name}.{dataset_name}: shape={arr.shape}, range=[{arr.min():.6e}, {arr.max():.6e}]")

                load_to_field(fluid.density, 'density')
                load_to_field(fluid.vx, 'vx')
                load_to_field(fluid.vy, 'vy')
                load_to_field(fluid.vz, 'vz')

                # Load energy if present in the HDF5 file.
                # The energy field may not have been allocated yet (e.g., for
                # locally isothermal simulations where it is not required at the
                # field level during CFL).  Allocate it here so the data can be
                # loaded correctly.
                if 'energy' in fluid_group:
                    if fluid.energy is None:
                        fluid.energy = Field(
                            name=f"{fluid.name}_energy",
                            nx=grid_group.attrs['nx'],
                            ny=grid_group.attrs['ny'],
                            nz=grid_group.attrs['nz'],
                            grid=self.grid,
                            use_gpu=fluid.use_gpu,
                        )
                    load_to_field(fluid.energy, 'energy')

        print(f"  Successfully loaded state from {hdf5_path}")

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
