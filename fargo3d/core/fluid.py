"""
Fluid module for FARGO3D Python.

Translated from: structs.h (Fluid structure), global.h (Fluids array)

This module defines the Fluid class which handles:
- Multi-fluid properties (gas, dust)
- Field references for each fluid
- Fluid-specific parameters
"""

from typing import Optional, List
import numpy as np
from .field import Field, Field2D


# Fluid type constants
GAS = 1
DUST = 2


class Fluid:
    """
    Fluid class for FARGO3D simulations.
    
    Translated from struct fluid in structs.h.
    
    A Fluid represents a fluid component (gas or dust) with its associated
    fields (density, velocity, energy) and properties.
    
    Attributes:
        name: Fluid name (e.g., 'gas', 'dust0', 'dust1')
        fluid_type: Fluid type (GAS or DUST)
        density: Density field
        vx: X velocity field
        vy: Y velocity field
        vz: Z velocity field
        energy: Energy field (for adiabatic simulations)
        vx_med: Azimuthal average of vx (2D field)
    """
    
    def __init__(
        self,
        name: str,
        fluid_type: int = GAS,
        nx: int = 1,
        ny: int = 1,
        nz: int = 1,
        grid: Optional['Grid'] = None,
        use_gpu: bool = False,
    ):
        """
        Initialize a fluid.
        
        Args:
            name: Fluid name
            fluid_type: Fluid type (GAS=1, DUST=2)
            nx: Number of cells in X direction
            ny: Number of cells in Y direction
            nz: Number of cells in Z direction
            grid: Reference to Grid object
            use_gpu: Whether to use GPU
        """
        self.name = name
        self.fluid_type = fluid_type
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.grid = grid
        self.use_gpu = use_gpu
        
        # Primary fields
        self.density: Optional[Field] = None
        self.vx: Optional[Field] = None
        self.vy: Optional[Field] = None
        self.vz: Optional[Field] = None
        self.energy: Optional[Field] = None
        
        # Temporary velocity fields (for intermediate steps)
        self.vx_temp: Optional[Field] = None
        self.vy_temp: Optional[Field] = None
        self.vz_temp: Optional[Field] = None
        
        # Half-step velocity fields (for predictor-corrector)
        self.vx_half: Optional[Field] = None
        self.vy_half: Optional[Field] = None
        self.vz_half: Optional[Field] = None
        
        # 2D fields for FARGO algorithm
        self.vx_med: Optional[Field2D] = None
        
        # Staggered momentum fields (FARGO3D Mm/Mp pairs)
        # These store momentum at cell interfaces
        # Mmx: momentum at left interface, Mpx: momentum at right interface (X direction)
        self.mmx: Optional[Field] = None  # X-momentum at cell i
        self.mpx: Optional[Field] = None  # X-momentum at cell i+1
        self.mmy: Optional[Field] = None  # Y-momentum at cell j
        self.mpy: Optional[Field] = None  # Y-momentum at cell j+1
        self.mmz: Optional[Field] = None  # Z-momentum at cell k
        self.mpz: Optional[Field] = None  # Z-momentum at cell k+1
        
        # Initialize fields
        self._init_fields()
    
    def _init_fields(self):
        """Initialize all fields for this fluid."""
        # Density field
        self.density = Field(
            name=f"{self.name}_density",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Velocity fields
        self.vx = Field(
            name=f"{self.name}_vx",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vy = Field(
            name=f"{self.name}_vy",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vz = Field(
            name=f"{self.name}_vz",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Temporary velocity fields
        self.vx_temp = Field(
            name=f"{self.name}_vx_temp",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vy_temp = Field(
            name=f"{self.name}_vy_temp",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vz_temp = Field(
            name=f"{self.name}_vz_temp",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Half-step velocity fields
        self.vx_half = Field(
            name=f"{self.name}_vx_half",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vy_half = Field(
            name=f"{self.name}_vy_half",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.vz_half = Field(
            name=f"{self.name}_vz_half",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # 2D field for azimuthal average (FARGO algorithm)
        # vx_med must include ghost cells to match compute_vmed output
        # After ghost cell fix, compute_vmed returns (ny + 2*nghy, nz + 2*nghz)
        if self.grid is not None:
            nghy = getattr(self.grid, 'nghy', 0)
            nghz = getattr(self.grid, 'nghz', 0)
            ny_tot = self.ny + 2 * nghy
            nz_tot = self.nz + 2 * nghz
        else:
            ny_tot = self.ny
            nz_tot = self.nz
        
        self.vx_med = Field2D(
            name=f"{self.name}_vx_med",
            ny=ny_tot,
            nz=nz_tot,
            use_gpu=self.use_gpu,
        )
        
        # Initialize staggered momentum fields
        # Mmx/Mpx: X-direction momentum (for X transport)
        self.mmx = Field(
            name=f"{self.name}_mmx",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.mpx = Field(
            name=f"{self.name}_mpx",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Mmy/Mpy: Y-direction momentum (for Y transport)
        self.mmy = Field(
            name=f"{self.name}_mmy",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.mpy = Field(
            name=f"{self.name}_mpy",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        
        # Mmz/Mpz: Z-direction momentum (for Z transport)
        self.mmz = Field(
            name=f"{self.name}_mmz",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        self.mpz = Field(
            name=f"{self.name}_mpz",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
    
    def init_energy_field(self):
        """Initialize energy field for adiabatic simulations."""
        if self.energy is None:
            self.energy = Field(
                name=f"{self.name}_energy",
                nx=self.nx,
                ny=self.ny,
                nz=self.nz,
                grid=self.grid,
                use_gpu=self.use_gpu,
            )
    
    def get_primitive_variables(self) -> List[Field]:
        """
        Get list of primitive variable fields.
        
        Returns:
            List of primitive variable fields (density, vx, vy, vz, energy)
        """
        variables = [self.density, self.vx, self.vy, self.vz]
        if self.energy is not None:
            variables.append(self.energy)
        return variables
    
    def copy_velocities_to_temp(self):
        """Copy velocities to temporary fields."""
        if self.use_gpu:
            self.vx_temp.data.copy_(self.vx.data)
            self.vy_temp.data.copy_(self.vy.data)
            self.vz_temp.data.copy_(self.vz.data)
        else:
            np.copyto(self.vx_temp.data, self.vx.data)
            np.copyto(self.vy_temp.data, self.vy.data)
            np.copyto(self.vz_temp.data, self.vz.data)
    
    def copy_velocities_from_temp(self):
        """Copy velocities from temporary fields."""
        if self.use_gpu:
            self.vx.data.copy_(self.vx_temp.data)
            self.vy.data.copy_(self.vy_temp.data)
            self.vz.data.copy_(self.vz_temp.data)
        else:
            np.copyto(self.vx.data, self.vx_temp.data)
            np.copyto(self.vy.data, self.vy_temp.data)
            np.copyto(self.vz.data, self.vz_temp.data)
    
    def copy_velocities_to_half(self):
        """Copy velocities to half-step fields."""
        if self.use_gpu:
            self.vx_half.data.copy_(self.vx.data)
            self.vy_half.data.copy_(self.vy.data)
            self.vz_half.data.copy_(self.vz.data)
        else:
            np.copyto(self.vx_half.data, self.vx.data)
            np.copyto(self.vy_half.data, self.vy.data)
            np.copyto(self.vz_half.data, self.vz.data)
    
    def is_gas(self) -> bool:
        """Check if this is a gas fluid."""
        return self.fluid_type == GAS
    
    def is_dust(self) -> bool:
        """Check if this is a dust fluid."""
        return self.fluid_type == DUST
    
    def __repr__(self) -> str:
        fluid_type_str = "GAS" if self.fluid_type == GAS else "DUST"
        return f"Fluid(name='{self.name}', type={fluid_type_str}, nx={self.nx}, ny={self.ny}, nz={self.nz})"


def create_fluids(
    nfluids: int,
    fluid_types: List[int],
    fluid_names: List[str],
    nx: int,
    ny: int,
    nz: int,
    grid: Optional['Grid'] = None,
    use_gpu: bool = False,
) -> List[Fluid]:
    """
    Create multiple fluids for multi-fluid simulations.
    
    Args:
        nfluids: Number of fluids to create
        fluid_types: List of fluid types (GAS or DUST)
        fluid_names: List of fluid names
        nx: Number of cells in X direction
        ny: Number of cells in Y direction
        nz: Number of cells in Z direction
        grid: Reference to Grid object
        use_gpu: Whether to use GPU
    
    Returns:
        List of Fluid objects
    """
    fluids = []
    for i in range(nfluids):
        fluid = Fluid(
            name=fluid_names[i] if i < len(fluid_names) else f"fluid_{i}",
            fluid_type=fluid_types[i] if i < len(fluid_types) else GAS,
            nx=nx,
            ny=ny,
            nz=nz,
            grid=grid,
            use_gpu=use_gpu,
        )
        fluids.append(fluid)
    return fluids
