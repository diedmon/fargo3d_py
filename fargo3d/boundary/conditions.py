"""
Boundary conditions implementation for FARGO3D Python.

Translated from: boundary.c, closed_bc.c, ShearingPeriodicBC.c

This module implements various boundary conditions for the simulation.
"""

import os
import numpy as np
from typing import Optional, Dict, TYPE_CHECKING
from enum import Enum
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.field import Field

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BoundaryType(Enum):
    """Types of boundary conditions."""
    PERIODIC = "periodic"
    OPEN = "open"
    REFLECTING = "reflecting"
    SHEARING = "shearing"
    FIXED = "fixed"
    DAMPING = "damping"
    # Keplerian 3D spherical boundaries (from FARGO3D std/boundaries.txt)
    KEPLERIAN3DSPHDENSRAD = "keplerian3dsphdensrad"  # Radial density boundary
    KEPLERIAN3DSPHDENSCOL = "keplerian3dsphdenscol"  # Colatitude density boundary
    KEPLERIAN3DSPHVAZIMRAD = "keplerian3dsphvazimrad"  # Radial azimuthal velocity boundary
    KEPLERIAN3DSPHVAZIMCOL = "keplerian3dsphvazimcol"  # Colatitude azimuthal velocity boundary
    KEPLERIAN3DSPHENERGYRAD = "keplerian3dsphenergyrad"  # Radial adiabatic energy boundary
    KEPLERIAN3DSPHENERGYCOL = "keplerian3dsphenergycol"  # Colatitude adiabatic energy boundary
    SYMMETRIC = "symmetric"
    ANTISYMMETRIC = "antisymmetric"


def parse_bound_file(filepath: str) -> Dict[str, Dict[str, str]]:
    """
    Parse a FARGO3D .bound file to extract boundary condition settings.
    
    Args:
        filepath: Path to the .bound file
        
    Returns:
        Dictionary mapping field names to boundary condition dictionaries.
        Example: {
            'Density': {'Ymin': 'KEPLERIAN3DSPHDENSRAD', 'Ymax': 'KEPLERIAN3DSPHDENSRAD', ...},
            'Vx': {'Ymin': 'KEPLERIAN3DSPHVAZIMRAD', ...},
            ...
        }
    """
    boundaries = {}
    current_field = None
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            # Check if this is a field name (ends with :)
            if line.endswith(':'):
                current_field = line[:-1].strip()
                boundaries[current_field] = {}
            elif current_field and ':' in line:
                # Parse boundary setting: "Ymin: KEPLERIAN3DSPHDENSRAD"
                parts = line.split(':', 1)
                if len(parts) == 2:
                    boundary_name = parts[0].strip()
                    boundary_type = parts[1].strip().lower()
                    boundaries[current_field][boundary_name] = boundary_type
    
    return boundaries


def load_boundary_config(params: dict, bound_file: Optional[str] = None) -> dict:
    """
    Load boundary configuration from a .bound file and return new params.
    
    This function loads the boundary conditions from a FARGO3D-style .bound file
    and returns a dictionary with the boundary condition settings.
    
    Args:
        params: Parameters dictionary (used to get SETUP name)
        bound_file: Path to .bound file. If None, looks for default locations.
        
    Returns:
        Dictionary with boundary condition settings (does not modify input params).
    """
    # Create a new dictionary for boundary conditions
    boundary_params = {}
    
    # Find the .bound file
    if bound_file is None:
        # Try default locations
        setup_value = params.get('SETUP', 'p3diso')
        # Handle both dict and Parameters object
        if hasattr(setup_value, 'value'):
            setup_name = setup_value.value
        else:
            setup_name = setup_value
        
        # Get the directory where this module is located
        module_dir = os.path.dirname(os.path.abspath(__file__))
        
        possible_paths = [
            f"{setup_name}.bound",
            f"planets/{setup_name}.bound",
            f"fargo3d/boundary/{setup_name}.bound",
            f"fargo3d_py/fargo3d/boundary/{setup_name}.bound",
            os.path.join(module_dir, f"{setup_name}.bound"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                bound_file = path
                break
    
    if bound_file and os.path.exists(bound_file):
        # Parse the bound file
        bound_config = parse_bound_file(bound_file)
        
        # Map field names to parameter keys
        field_mapping = {
            'Density': 'DENS',
            'Vx': 'VX',
            'Vy': 'VY',
            'Vz': 'VZ',
            'Energy': 'ENERGY',
        }
        
        # Map boundary names to parameter keys
        boundary_mapping = {
            'Ymin': 'INNER_BC',
            'Ymax': 'OUTER_BC',
            'Zmin': 'ZMIN_BC',
            'Zmax': 'ZMAX_BC',
        }
        
        # Update boundary_params with boundary conditions
        for field_name, boundaries in bound_config.items():
            if field_name in field_mapping:
                field_key = field_mapping[field_name]
                for bound_name, bound_type in boundaries.items():
                    if bound_name in boundary_mapping:
                        param_key = f"{field_key}_{boundary_mapping[bound_name]}"
                        boundary_params[param_key] = bound_type
        
        print(f"Loaded boundary conditions from {bound_file}")
    else:
        print("No .bound file found, using default boundary conditions")
    
    return boundary_params


def apply_boundary_conditions(fluid, grid: 'Grid', params, physical_time: float = 0.0):
    """
    Apply boundary conditions to a fluid.

    This function now supports FARGO3D's Keplerian boundary conditions
    which analytically extrapolate density and velocity profiles at boundaries
    to maintain the physical equilibrium structure of the disk.

    Args:
        fluid: Fluid object
        grid: Grid object
        params: Simulation parameters (dict or Parameters object with .get() method)
        physical_time: Current simulation time
    """
    # Get boundary types from params
    # These can be set from a .bound file or parameters
    inner_boundary = params.get('INNERBOUNDARY', 'open').lower()
    outer_boundary = params.get('OUTERBOUNDARY', 'open').lower()
    zmin_boundary = params.get('ZMINBOUNDARY', 'periodic').lower()
    zmax_boundary = params.get('ZMAXBOUNDARY', 'periodic').lower()
    
    # Also check for density-specific boundary types (from .bound file)
    dens_inner_bc = params.get('DENS_INNER_BC', inner_boundary).lower()
    dens_outer_bc = params.get('DENS_OUTER_BC', outer_boundary).lower()
    dens_zmin_bc = params.get('DENS_ZMIN_BC', zmin_boundary).lower()
    dens_zmax_bc = params.get('DENS_ZMAX_BC', zmax_boundary).lower()
    
    # Velocity boundary types
    vx_inner_bc = params.get('VX_INNER_BC', inner_boundary).lower()
    vx_outer_bc = params.get('VX_OUTER_BC', outer_boundary).lower()
    vx_zmin_bc = params.get('VX_ZMIN_BC', zmin_boundary).lower()
    vx_zmax_bc = params.get('VX_ZMAX_BC', zmax_boundary).lower()
    vy_inner_bc = params.get('VY_INNER_BC', inner_boundary).lower()
    vy_outer_bc = params.get('VY_OUTER_BC', outer_boundary).lower()
    vy_zmin_bc = params.get('VY_ZMIN_BC', zmin_boundary).lower()
    vy_zmax_bc = params.get('VY_ZMAX_BC', zmax_boundary).lower()
    vz_inner_bc = params.get('VZ_INNER_BC', inner_boundary).lower()
    vz_outer_bc = params.get('VZ_OUTER_BC', outer_boundary).lower()
    vz_zmin_bc = params.get('VZ_ZMIN_BC', zmin_boundary).lower()
    vz_zmax_bc = params.get('VZ_ZMAX_BC', zmax_boundary).lower()
    energy_inner_bc = params.get('ENERGY_INNER_BC', inner_boundary).lower()
    energy_outer_bc = params.get('ENERGY_OUTER_BC', outer_boundary).lower()
    energy_zmin_bc = params.get('ENERGY_ZMIN_BC', zmin_boundary).lower()
    energy_zmax_bc = params.get('ENERGY_ZMAX_BC', zmax_boundary).lower()
    
    nghy = params.get('NGHY', 3)
    nghz = params.get('NGHZ', 3)

    def _has_explicit_param(name: str) -> bool:
        if hasattr(params, "params") and isinstance(params.params, dict):
            return name in params.params
        if isinstance(params, dict):
            return name in params
        return False
    
    # ========================================
    # Apply DENSITY boundary conditions
    # ========================================
    
    # Apply Z (colatitude) boundaries FIRST
    # This ensures Z boundaries don't overwrite Y Keplerian boundaries
    if dens_zmin_bc == 'keplerian3dsphdenscol':
        apply_keplerian_3d_sph_dens_col(fluid.density.data, grid, params, lower=True, nghost=nghz)
    elif dens_zmin_bc == 'symmetric':
        apply_symmetric_z(fluid.density.data, grid, lower=True, nghost=nghz)
    elif dens_zmin_bc == 'reflecting':
        apply_reflecting_z(fluid.density.data, grid, lower=True, nghost=nghz)
    elif dens_zmin_bc == 'open':
        apply_open_z(fluid.density.data, grid, lower=True, nghost=nghz)
    
    if dens_zmax_bc == 'symmetric':
        # SYMMETRIC at equator (midplane) - ghost cells get same value as boundary active cell
        # Pattern: |a|a| for centered fields (FARGO3D standard)
        apply_symmetric_z(fluid.density.data, grid, lower=False, nghost=nghz)
    elif dens_zmax_bc == 'reflecting':
        apply_reflecting_z(fluid.density.data, grid, lower=False, nghost=nghz)
    elif dens_zmax_bc == 'keplerian3dsphdenscol':
        apply_open_z(fluid.density.data, grid, lower=False, nghost=nghz)
    elif dens_zmax_bc == 'open':
        apply_open_z(fluid.density.data, grid, lower=False, nghost=nghz)
    
    # Apply Y (radial) boundaries LAST
    # This ensures Keplerian boundaries take precedence
    if dens_inner_bc == 'keplerian3dsphdensrad':
        apply_keplerian_3d_sph_dens_rad(fluid.density.data, grid, params, inner=True, nghost=nghy)
    elif dens_inner_bc == 'open':
        apply_open_y(fluid.density.data, grid, inner=True, nghost=nghy)
    elif dens_inner_bc == 'reflecting':
        apply_reflecting_y(fluid.density.data, grid, inner=True, nghost=nghy)
    
    if dens_outer_bc == 'keplerian3dsphdensrad':
        apply_keplerian_3d_sph_dens_rad(fluid.density.data, grid, params, inner=False, nghost=nghy)
    elif dens_outer_bc == 'open':
        apply_open_y(fluid.density.data, grid, inner=False, nghost=nghy)
    elif dens_outer_bc == 'reflecting':
        apply_reflecting_y(fluid.density.data, grid, inner=False, nghost=nghy)
    
    # ========================================
    # Apply VX (azimuthal velocity) boundaries
    # ========================================

    # FARGO3D boundary.c always applies Z boundaries before Y boundaries.
    # Preserve that order for every primitive field so corner ghost cells are
    # populated from the same directional precedence as the C code.
    if vx_zmin_bc == 'keplerian3dsphvazimcol':
        apply_keplerian_3d_sph_vazim_col(fluid.vx.data, grid, params, lower=True, nghost=nghz)
    elif vx_zmin_bc == 'symmetric':
        apply_symmetric_z(fluid.vx.data, grid, lower=True, nghost=nghz)
    elif vx_zmin_bc == 'reflecting':
        apply_reflecting_z(fluid.vx.data, grid, lower=True, nghost=nghz)
    elif vx_zmin_bc == 'open':
        apply_open_z(fluid.vx.data, grid, lower=True, nghost=nghz)
    
    if vx_zmax_bc == 'keplerian3dsphvazimcol':
        apply_keplerian_3d_sph_vazim_col(fluid.vx.data, grid, params, lower=False, nghost=nghz)
    elif vx_zmax_bc == 'symmetric':
        apply_symmetric_z(fluid.vx.data, grid, lower=False, nghost=nghz)
    elif vx_zmax_bc == 'reflecting':
        apply_reflecting_z(fluid.vx.data, grid, lower=False, nghost=nghz)
    elif vx_zmax_bc == 'open':
        apply_open_z(fluid.vx.data, grid, lower=False, nghost=nghz)

    if vx_inner_bc == 'keplerian3dsphvazimrad':
        apply_keplerian_3d_sph_vazim_rad(fluid.vx.data, grid, params, inner=True, nghost=nghy)
    elif vx_inner_bc == 'open':
        apply_open_y(fluid.vx.data, grid, inner=True, nghost=nghy)
    elif vx_inner_bc == 'reflecting':
        apply_reflecting_y(fluid.vx.data, grid, inner=True, nghost=nghy)
    
    if vx_outer_bc == 'keplerian3dsphvazimrad':
        apply_keplerian_3d_sph_vazim_rad(fluid.vx.data, grid, params, inner=False, nghost=nghy)
    elif vx_outer_bc == 'open':
        apply_open_y(fluid.vx.data, grid, inner=False, nghost=nghy)
    elif vx_outer_bc == 'reflecting':
        apply_reflecting_y(fluid.vx.data, grid, inner=False, nghost=nghy)
    
    # ========================================
    # Apply VY (radial velocity) boundaries
    # ========================================

    # Z boundaries for VY (symmetric)
    if vy_zmin_bc == 'symmetric':
        apply_symmetric_z(fluid.vy.data, grid, lower=True, nghost=nghz)
    elif vy_zmin_bc == 'reflecting':
        apply_reflecting_z(fluid.vy.data, grid, lower=True, nghost=nghz)
    elif vy_zmin_bc == 'open':
        apply_open_z(fluid.vy.data, grid, lower=True, nghost=nghz)
    
    if vy_zmax_bc == 'symmetric':
        apply_symmetric_z(fluid.vy.data, grid, lower=False, nghost=nghz)
    elif vy_zmax_bc == 'reflecting':
        apply_reflecting_z(fluid.vy.data, grid, lower=False, nghost=nghz)
    elif vy_zmax_bc == 'open':
        apply_open_z(fluid.vy.data, grid, lower=False, nghost=nghz)

    # VY at Y boundaries: ANTISYMMETRIC on the staggered null face
    if vy_inner_bc == 'antisymmetric':
        apply_antisymmetric_y(fluid.vy.data, grid, inner=True, nghost=nghy)
    elif vy_inner_bc == 'open':
        apply_open_y(fluid.vy.data, grid, inner=True, nghost=nghy)
    elif vy_inner_bc == 'reflecting':
        apply_reflecting_y(fluid.vy.data, grid, inner=True, nghost=nghy)
    
    if vy_outer_bc == 'antisymmetric':
        apply_antisymmetric_y(fluid.vy.data, grid, inner=False, nghost=nghy)
    elif vy_outer_bc == 'open':
        apply_open_y(fluid.vy.data, grid, inner=False, nghost=nghy)
    elif vy_outer_bc == 'reflecting':
        apply_reflecting_y(fluid.vy.data, grid, inner=False, nghost=nghy)
    
    # ========================================
    # Apply VZ (vertical velocity) boundaries
    # ========================================

    # Z boundaries for VZ: ANTISYMMETRIC (zero at midplane)
    # Use proper antisymmetric boundary: |-a|0|a|
    if vz_zmin_bc == 'antisymmetric':
        apply_antisymmetric_z(fluid.vz.data, grid, lower=True, nghost=nghz)
    elif vz_zmin_bc == 'symmetric':
        apply_symmetric_z(fluid.vz.data, grid, lower=True, nghost=nghz)
    elif vz_zmin_bc == 'reflecting':
        apply_reflecting_z(fluid.vz.data, grid, lower=True, nghost=nghz)
    elif vz_zmin_bc == 'open':
        apply_open_z(fluid.vz.data, grid, lower=True, nghost=nghz)
    
    if vz_zmax_bc == 'antisymmetric':
        # At equator (ZMAX), VZ should be antisymmetric (zero at midplane)
        apply_antisymmetric_z(fluid.vz.data, grid, lower=False, nghost=nghz)
    elif vz_zmax_bc == 'symmetric':
        apply_symmetric_z(fluid.vz.data, grid, lower=False, nghost=nghz)
    elif vz_zmax_bc == 'reflecting':
        apply_reflecting_z(fluid.vz.data, grid, lower=False, nghost=nghz)
    elif vz_zmax_bc == 'open':
        apply_open_z(fluid.vz.data, grid, lower=False, nghost=nghz)

    # Y boundaries for VZ
    if vz_inner_bc == 'symmetric':
        apply_symmetric_y(fluid.vz.data, grid, inner=True, nghost=nghy)
    elif vz_inner_bc == 'open':
        apply_open_y(fluid.vz.data, grid, inner=True, nghost=nghy)
    elif vz_inner_bc == 'reflecting':
        apply_reflecting_y(fluid.vz.data, grid, inner=True, nghost=nghy)
    elif vz_inner_bc == 'antisymmetric':
        apply_antisymmetric_y(fluid.vz.data, grid, inner=True, nghost=nghy)

    if vz_outer_bc == 'symmetric':
        apply_symmetric_y(fluid.vz.data, grid, inner=False, nghost=nghy)
    elif vz_outer_bc == 'open':
        apply_open_y(fluid.vz.data, grid, inner=False, nghost=nghy)
    elif vz_outer_bc == 'reflecting':
        apply_reflecting_y(fluid.vz.data, grid, inner=False, nghost=nghy)
    elif vz_outer_bc == 'antisymmetric':
        apply_antisymmetric_y(fluid.vz.data, grid, inner=False, nghost=nghy)
    
    # ========================================
    # Apply ENERGY boundary conditions (if present)
    # ========================================
    explicit_energy_bc = any(
        _has_explicit_param(name)
        for name in (
            'ENERGY_INNER_BC',
            'ENERGY_OUTER_BC',
            'ENERGY_ZMIN_BC',
            'ENERGY_ZMAX_BC',
        )
    )

    # Match FARGO3D's generated setup boundary code: if Energy is not listed in
    # the setup .bound file, no boundary kernel is generated for it, so the
    # field is left untouched here.
    if fluid.energy is not None and explicit_energy_bc:
        if energy_zmin_bc == 'keplerian3dsphenergycol':
            apply_keplerian_3d_sph_energy_col(fluid.energy.data, fluid.density.data, grid, params, lower=True, nghost=nghz)
        elif energy_zmin_bc == 'symmetric':
            apply_symmetric_z(fluid.energy.data, grid, lower=True, nghost=nghz)
        elif energy_zmin_bc == 'reflecting':
            apply_reflecting_z(fluid.energy.data, grid, lower=True, nghost=nghz)
        else:
            apply_open_z(fluid.energy.data, grid, lower=True, nghost=nghz)
        
        if energy_zmax_bc == 'keplerian3dsphenergycol':
            apply_keplerian_3d_sph_energy_col(fluid.energy.data, fluid.density.data, grid, params, lower=False, nghost=nghz)
        elif energy_zmax_bc == 'symmetric':
            apply_symmetric_z(fluid.energy.data, grid, lower=False, nghost=nghz)
        elif energy_zmax_bc == 'reflecting':
            apply_reflecting_z(fluid.energy.data, grid, lower=False, nghost=nghz)
        else:
            apply_open_z(fluid.energy.data, grid, lower=False, nghost=nghz)

        if energy_inner_bc == 'keplerian3dsphenergyrad':
            apply_keplerian_3d_sph_energy_rad(fluid.energy.data, fluid.density.data, grid, params, inner=True, nghost=nghy)
        elif energy_inner_bc == 'open':
            apply_open_y(fluid.energy.data, grid, inner=True, nghost=nghy)
        elif energy_inner_bc == 'symmetric':
            apply_symmetric_y(fluid.energy.data, grid, inner=True, nghost=nghy)
        elif energy_inner_bc == 'reflecting':
            apply_reflecting_y(fluid.energy.data, grid, inner=True, nghost=nghy)

        if energy_outer_bc == 'keplerian3dsphenergyrad':
            apply_keplerian_3d_sph_energy_rad(fluid.energy.data, fluid.density.data, grid, params, inner=False, nghost=nghy)
        elif energy_outer_bc == 'open':
            apply_open_y(fluid.energy.data, grid, inner=False, nghost=nghy)
        elif energy_outer_bc == 'symmetric':
            apply_symmetric_y(fluid.energy.data, grid, inner=False, nghost=nghy)
        elif energy_outer_bc == 'reflecting':
            apply_reflecting_y(fluid.energy.data, grid, inner=False, nghost=nghy)


class BoundaryConditions:
    """
    Class for managing boundary conditions.
    
    Translated from boundary.c.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize boundary conditions.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Get Y boundary types from parameters (radial in spherical/cylindrical)
        self.inner_boundary = params.get('INNERBOUNDARY', 'open')
        self.outer_boundary = params.get('OUTERBOUNDARY', 'open')

        # Get Z boundary types from parameters (vertical/colatitude)
        self.zmin_boundary = params.get('ZMINBOUNDARY', 'periodic')
        self.zmax_boundary = params.get('ZMAXBOUNDARY', 'periodic')

        # Number of ghost cells
        self.nghy = params.get('NGHY', 3)
        self.nghz = params.get('NGHZ', 3)

        # Boundary indices
        self.bounl = 0  # Left boundary
        self.bounr = grid.ny - 1  # Right boundary
        self.bounu = 0  # Upper boundary
        self.bound = grid.nz - 1  # Lower boundary
    
    def apply(self, field: 'Field', direction: str = 'all'):
        """
        Apply boundary conditions to a field.
        
        Args:
            field: Field object
            direction: Direction to apply ('x', 'y', 'z', 'all')
        """
        if direction in ('x', 'all'):
            self._apply_x_boundary(field)
        
        if direction in ('y', 'all'):
            self._apply_y_boundary(field)
        
        if direction in ('z', 'all'):
            self._apply_z_boundary(field)
    
    def _apply_x_boundary(self, field: 'Field'):
        """Apply X boundary conditions (typically periodic)."""
        apply_periodic_x(field.data, self.grid)
    
    def _apply_y_boundary(self, field: 'Field'):
        """Apply Y boundary conditions."""
        if self.inner_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=True)
        elif self.inner_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=True)
        
        if self.outer_boundary == 'open':
            apply_open_y(field.data, self.grid, inner=False)
        elif self.outer_boundary == 'reflecting':
            apply_reflecting_y(field.data, self.grid, inner=False)
    
    def _apply_z_boundary(self, field: 'Field'):
        """Apply Z boundary conditions (vertical/colatitude)."""
        # ZMIN boundary
        if self.zmin_boundary == 'reflecting':
            apply_reflecting_z(field.data, self.grid, lower=True, nghost=self.nghz)
        elif self.zmin_boundary == 'open':
            apply_open_z(field.data, self.grid, lower=True, nghost=self.nghz)
        # ZMAX boundary
        if self.zmax_boundary == 'reflecting':
            apply_reflecting_z(field.data, self.grid, lower=False, nghost=self.nghz)
        elif self.zmax_boundary == 'open':
            apply_open_z(field.data, self.grid, lower=False, nghost=self.nghz)


def apply_periodic_x(field: np.ndarray, grid: 'Grid'):
    """
    Apply periodic boundary conditions in X direction.

    Translated from boundary.c.

    Args:
        field: 3D field array
        grid: Grid object
    """
    # Periodic in X is automatic for most operations
    # This function can be used for explicit enforcement
    pass


def apply_keplerian_3d_sph_dens_rad(
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply Keplerian 3D spherical density boundary in radial (Y) direction.
    Uses the full FARGO3D formula including vertical structure.
    FULLY VECTORIZED for GPU!
    """
    nx, ny, nz = density.shape
    nghy = getattr(grid, 'nghy', nghost)
    nghz = getattr(grid, 'nghz', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    
    # Get physical parameters
    sigma_slope = params.get('SIGMASLOPE', 0.0)
    flaring_index = params.get('FLARINGINDEX', 0.5)
    aspect_ratio = params.get('ASPECTRATIO', 0.05)
    r0 = params.get('R0', 1.0)
    if r0 == 'N/A' or r0 is None:
        r0 = 1.0
    sigma0 = params.get('SIGMA0', 6.3661977237e-4)
    
    # Build full coordinate arrays
    # After ghost cell fix: grid.ymed and grid.zmed already include ghost cells on both sides
    ymed_grid = grid.ymed
    zmed_grid = grid.zmed
    
    # Check if ghost cells are already included (size > active cells)
    ymed_has_ghost = len(ymed_grid) > grid_ny
    zmed_has_ghost = len(zmed_grid) > getattr(grid, 'nz', nz - 2 * nghz)
    
    if ymed_has_ghost and zmed_has_ghost:
        # Ghost cells already included - use grid coordinates directly
        ymed_full = ymed_grid
        zmed_full = zmed_grid
    else:
        # Legacy mode: add ghost cells on right side only
        dy = ymed_grid[nghy+1] - ymed_grid[nghy] if len(ymed_grid) > nghy+1 else 0.1
        ymed_right = ymed_grid[-1] + dy * np.arange(1, nghy + 1)
        ymed_full = np.concatenate([ymed_grid, ymed_right])
        
        dz = zmed_grid[nghz+1] - zmed_grid[nghz] if len(zmed_grid) > nghz+1 else 0.1
        zmed_right = zmed_grid[-1] + dz * np.arange(1, nghz + 1)
        zmed_full = np.concatenate([zmed_grid, zmed_right])
    
    if len(ymed_full) < ny:
        ymed_full = np.concatenate([ymed_full, [ymed_full[-1]] * (ny - len(ymed_full))])
    if len(zmed_full) < nz:
        zmed_full = np.concatenate([zmed_full, [zmed_full[-1]] * (nz - len(zmed_full))])
    
    if HAS_TORCH and isinstance(density, torch.Tensor):
        # Match std/boundaries.txt exactly:
        # ds * (r_act/r_gh)^(SIGMASLOPE+FLARINGINDEX+1) * exp(...)
        device = density.device
        dtype = density.dtype
        
        # Convert coordinates to tensors on GPU
        ymed_t = torch.tensor(ymed_full, device=device, dtype=dtype)
        zmed_t = torch.tensor(zmed_full, device=device, dtype=dtype)
        cos2_theta = torch.cos(zmed_t) ** 2
        slope_power = sigma_slope + flaring_index + 1.0
        
        if inner:
            j_ghost = torch.arange(nghy, device=device, dtype=torch.long)
            j_act = 2 * nghy - 1 - j_ghost
            r_gh = ymed_t[j_ghost]
            r_act = ymed_t[j_act]
            rho_act = density.index_select(1, j_act)

            radial_factor = (r_act / r_gh) ** slope_power
            r_avg = 0.5 * (r_act + r_gh)
            radial_corr = (1.0 - r_gh / r_avg) * flaring_index * (r_avg / r0) ** (-2.0 * flaring_index - 1.0)
            exp_factor = -radial_corr.view(-1, 1) * cos2_theta.view(1, -1) / (aspect_ratio * aspect_ratio)
            exp_factor = torch.clamp(exp_factor, -700, 700)
            vertical_factor = torch.exp(exp_factor)

            rho_gh = rho_act * radial_factor.view(1, -1, 1) * vertical_factor.view(1, nghy, -1)
            rho_gh = torch.clamp(rho_gh, min=1e-11)

            density[:, :nghy, :] = rho_gh
            
        else:
            j_start = nghy + grid_ny
            j_ghost = torch.arange(j_start, ny, device=device, dtype=torch.long)
            j_act = 2 * j_start - 1 - j_ghost
            r_gh = ymed_t[j_ghost]
            r_act = ymed_t[j_act]
            rho_act = density.index_select(1, j_act)
            
            radial_factor = (r_act / r_gh) ** slope_power
            r_avg = 0.5 * (r_act + r_gh)
            radial_corr = (1.0 - r_gh / r_avg) * flaring_index * (r_avg / r0) ** (-2.0 * flaring_index - 1.0)
            exp_factor = -radial_corr.view(-1, 1) * cos2_theta.view(1, -1) / (aspect_ratio * aspect_ratio)
            exp_factor = torch.clamp(exp_factor, -700, 700)
            vertical_factor = torch.exp(exp_factor)
            
            rho_gh = rho_act * radial_factor.view(1, -1, 1) * vertical_factor.view(1, j_ghost.numel(), -1)
            rho_gh = torch.clamp(rho_gh, min=1e-11)
            
            density[:, j_start:ny, :] = rho_gh
    else:
        # CPU implementation matching std/boundaries.txt exactly.
        import math
        slope_power = sigma_slope + flaring_index + 1.0
        
        if inner:
            for j in range(nghy):
                jact = 2 * nghy - 1 - j
                r_act = ymed_full[jact]
                r_gh = ymed_full[j]
                if r_gh <= 0 or r_act <= 0:
                    continue
                radial_factor = (r_act / r_gh) ** slope_power
                r_avg = 0.5 * (r_act + r_gh)
                radial_corr = (1.0 - r_gh / r_avg) * flaring_index * (r_avg / r0) ** (-2.0 * flaring_index - 1.0)
                
                for i in range(nx):
                    for k in range(nz):
                        theta = zmed_full[k]
                        exp_factor = -(math.cos(theta) ** 2) / (aspect_ratio * aspect_ratio) * radial_corr
                        exp_factor = max(min(exp_factor, 700), -700)  # Clamp
                        rho_gh = density[i, jact, k] * radial_factor * math.exp(exp_factor)
                        
                        # Floor
                        rho_gh = max(rho_gh, 1e-11)
                        
                        density[i, j, k] = rho_gh
        else:
            for j in range(nghy + grid_ny, ny):
                jact = 2 * (nghy + grid_ny) - 1 - j
                r_act = ymed_full[jact] if jact < len(ymed_full) else ymed_full[-1]
                r_gh = ymed_full[j] if j < len(ymed_full) else ymed_full[-1]
                if r_gh <= 0 or r_act <= 0:
                    continue
                radial_factor = (r_act / r_gh) ** slope_power
                r_avg = 0.5 * (r_act + r_gh)
                radial_corr = (1.0 - r_gh / r_avg) * flaring_index * (r_avg / r0) ** (-2.0 * flaring_index - 1.0)
                
                for i in range(nx):
                    for k in range(nz):
                        theta = zmed_full[k]
                        exp_factor = -(math.cos(theta) ** 2) / (aspect_ratio * aspect_ratio) * radial_corr
                        exp_factor = max(min(exp_factor, 700), -700)
                        rho_gh = density[i, jact, k] * radial_factor * math.exp(exp_factor)
                        
                        rho_gh = max(rho_gh, 1e-11)
                        
                        density[i, j, k] = rho_gh


def apply_keplerian_3d_sph_dens_col(
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply Keplerian 3D spherical density boundary in colatitude (Z) direction.

    Translated from FARGO3D's KEPLERIAN3DSPHDENSCOL boundary type.
    FULLY VECTORIZED for GPU!

    Formula from FARGO3D std/boundaries.txt:
    ds * (sin(theta_gh) / sin(theta_act))^(FLARINGINDEX - 2 - SIGMASLOPE + 1/h^2 * (r/R0)^(-2*FLARINGINDEX))

    Args:
        density: 3D density field array (modified in place)
        grid: Grid object
        params: Simulation parameters
        lower: True for lower boundary (ZMIN), False for upper (ZMAX)
        nghost: Number of ghost cells
    """
    nx, ny, nz = density.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    has_ghost_cells = nz > grid_nz
    
    # Get physical parameters
    sigma_slope = params.get('SIGMASLOPE', 0.0)
    flaring_index = params.get('FLARINGINDEX', 0.5)
    aspect_ratio = params.get('ASPECTRATIO', 0.05)
    r0 = params.get('R0', 1.0)
    
    # Get coordinate arrays
    ymed = grid.ymed
    zmed = grid.zmed
    
    if HAS_TORCH and isinstance(density, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        device = density.device
        dtype = density.dtype
        
        # Convert coordinates to tensors on GPU
        ymed_t = torch.tensor(ymed, device=device, dtype=dtype)  # [ny]
        zmed_t = torch.tensor(zmed, device=device, dtype=dtype)  # [nz]
        
        # Determine active and ghost cell indices
        if has_ghost_cells:
            if lower:
                k_ghost = torch.arange(nghz, device=device, dtype=torch.long)
                kact = 2 * nghz - 1 - k_ghost
            else:
                k_start = nghz + grid_nz
                k_ghost = torch.arange(k_start, nz, device=device, dtype=torch.long)
                kact = 2 * k_start - 1 - k_ghost
        else:
            if lower:
                k_ghost = torch.arange(nghost, device=device, dtype=torch.long)
                kact = 2 * nghost - 1 - k_ghost
            else:
                k_start = nz - nghost
                k_ghost = torch.arange(k_start, nz, device=device, dtype=torch.long)
                kact = 2 * k_start - 1 - k_ghost
        
        # Get theta values for ghost and active cells
        theta_gh = zmed_t[k_ghost]
        theta_act = zmed_t[kact]
        
        # Match std/boundaries.txt exactly:
        # FLARINGINDEX - 2 - SIGMASLOPE + 1/(ASPECTRATIO^2) * (r/R0)^(-2*FLARINGINDEX)
        exponent = (
            flaring_index
            - 2.0
            - sigma_slope
            + (1.0 / (aspect_ratio * aspect_ratio)) * (ymed_t / r0) ** (-2.0 * flaring_index)
        )
        
        sin_theta_gh = torch.sin(theta_gh)
        sin_theta_act = torch.sin(theta_act)
        sin_ratio = sin_theta_gh / sin_theta_act
        
        ds = density.index_select(2, kact)
        
        sin_ratio_pow = sin_ratio.view(1, 1, -1) ** exponent.view(1, ny, 1)
        rho_gh = ds * sin_ratio_pow
        
        # Assign to ghost cells
        if has_ghost_cells:
            if lower:
                density[:, :, k_ghost] = rho_gh
            else:
                density[:, :, k_ghost] = rho_gh
        else:
            if lower:
                density[:, :, k_ghost] = rho_gh
            else:
                density[:, :, k_ghost] = rho_gh
    else:
        # CPU implementation
        import math
        
        def get_exponent(r):
            return (
                flaring_index
                - 2.0
                - sigma_slope
                + 1.0 / (aspect_ratio * aspect_ratio) * (r / r0) ** (-2.0 * flaring_index)
            )
        
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    kact = 2 * nghz - 1 - k
                    theta_act = zmed[kact]
                    theta_gh = zmed[k]
                    
                    for i in range(nx):
                        for j in range(ny):
                            r = ymed[j]
                            exp = get_exponent(r)
                            sin_ratio = math.sin(theta_gh) / math.sin(theta_act)
                            
                            ds = density[i, j, kact]
                            density[i, j, k] = ds * (sin_ratio ** exp)
            else:
                k_start = nghz + grid_nz
                
                for k in range(k_start, nz):
                    kact = 2 * k_start - 1 - k
                    theta_act = zmed[kact]
                    theta_gh = zmed[k]
                    
                    for i in range(nx):
                        for j in range(ny):
                            r = ymed[j]
                            exp = get_exponent(r)
                            sin_ratio = math.sin(theta_gh) / math.sin(theta_act)
                            
                            ds = density[i, j, kact]
                            density[i, j, k] = ds * (sin_ratio ** exp)
        else:
            if lower:
                for k in range(nghost):
                    kact = 2 * nghost - 1 - k
                    theta_act = zmed[kact]
                    theta_gh = zmed[k]
                    
                    for i in range(nx):
                        for j in range(ny):
                            r = ymed[j]
                            exp = get_exponent(r)
                            sin_ratio = math.sin(theta_gh) / math.sin(theta_act)
                            
                            ds = density[i, j, kact]
                            density[i, j, k] = ds * (sin_ratio ** exp)
            else:
                k_start = nz - nghost
                
                for k in range(k_start, nz):
                    kact = 2 * k_start - 1 - k
                    theta_act = zmed[kact]
                    theta_gh = zmed[k]
                    
                    for i in range(nx):
                        for j in range(ny):
                            r = ymed[j]
                            exp = get_exponent(r)
                            sin_ratio = math.sin(theta_gh) / math.sin(theta_act)
                            
                            ds = density[i, j, kact]
                            density[i, j, k] = ds * (sin_ratio ** exp)


def _p3diso_adiabatic_energy_from_density(density, radius, params):
    """Return p3diso internal energy density, keeping P = rho * cs^2."""
    aspect_ratio = params.get('ASPECTRATIO', 0.05)
    flaring_index = params.get('FLARINGINDEX', 0.5)
    r0 = params.get('R0', 1.0)
    if r0 == 'N/A' or r0 is None:
        r0 = 1.0
    gamma = params.get('GAMMA', 1.4)
    g = params.get('G', 1.0)
    mstar = params.get('MSTAR', 1.0)

    cs2 = (
        aspect_ratio * aspect_ratio
        * (radius / r0) ** (2.0 * flaring_index)
        * g * mstar
        / radius
    )
    return density * cs2 / (gamma - 1.0)


def apply_keplerian_3d_sph_energy_rad(
    energy: np.ndarray,
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply an equilibrium adiabatic p3diso energy boundary in radius.

    The original p3diso setup is locally isothermal, but the adiabatic Python
    variant stores internal energy density. Keep the ghost pressure consistent
    with the analytic disk by setting e = rho * cs^2 / (gamma - 1).
    """
    nx, ny, nz = energy.shape
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    j_start = 0 if inner else nghy + grid_ny
    j_stop = nghy if inner else ny
    if j_start >= j_stop:
        return

    if HAS_TORCH and isinstance(energy, torch.Tensor):
        device = energy.device
        dtype = energy.dtype
        ymed = torch.as_tensor(grid.ymed, device=device, dtype=dtype)
        radius = ymed[j_start:j_stop].view(1, -1, 1)
        energy[:, j_start:j_stop, :] = _p3diso_adiabatic_energy_from_density(
            density[:, j_start:j_stop, :],
            radius,
            params,
        )
    else:
        radius = np.asarray(grid.ymed, dtype=np.float64)[j_start:j_stop].reshape(1, -1, 1)
        energy[:, j_start:j_stop, :] = _p3diso_adiabatic_energy_from_density(
            density[:, j_start:j_stop, :],
            radius,
            params,
        )


def apply_keplerian_3d_sph_energy_col(
    energy: np.ndarray,
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply an equilibrium adiabatic p3diso energy boundary in colatitude.

    For this locally isothermal temperature law, cs^2 depends on radius but not
    colatitude, so the energy ghost follows the already-filled density ghost.
    """
    nx, ny, nz = energy.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    k_start = 0 if lower else nghz + grid_nz
    k_stop = nghz if lower else nz
    if k_start >= k_stop:
        return

    if HAS_TORCH and isinstance(energy, torch.Tensor):
        device = energy.device
        dtype = energy.dtype
        ymed = torch.as_tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        energy[:, :, k_start:k_stop] = _p3diso_adiabatic_energy_from_density(
            density[:, :, k_start:k_stop],
            ymed,
            params,
        )
    else:
        radius = np.asarray(grid.ymed, dtype=np.float64).reshape(1, -1, 1)
        energy[:, :, k_start:k_stop] = _p3diso_adiabatic_energy_from_density(
            density[:, :, k_start:k_stop],
            radius,
            params,
        )


def apply_keplerian_3d_sph_vazim_rad(
    vx: np.ndarray,
    grid: 'Grid',
    params: dict,
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply Keplerian 3D spherical azimuthal velocity boundary in radial (Y) direction.

    Translated from FARGO3D's KEPLERIAN3DSPHVAZIMRAD boundary type.
    FULLY VECTORIZED for GPU!

    Formula from FARGO3D std/boundaries.txt:
    (vv + OmegaFrame * r_act * sin(theta_act)) * sqrt(r_act/r_gh) * 
    (1 + (2 + SIGMASLOPE - FLARINGINDEX) * (r_act - r_gh)/R0 * FLARINGINDEX * h^2 * (r_avg/R0)^(2*FLARINGINDEX-1))
    - r_gh * OmegaFrame * sin(theta_gh)

    Args:
        vx: 3D azimuthal velocity field array (modified in place)
        grid: Grid object
        params: Simulation parameters
        inner: True for inner boundary, False for outer
        nghost: Number of ghost cells
    """
    nx, ny, nz = vx.shape
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    has_ghost_cells = ny > grid_ny
    
    # Get physical parameters
    sigma_slope = params.get('SIGMASLOPE', 0.0)
    flaring_index = params.get('FLARINGINDEX', 0.5)
    aspect_ratio = params.get('ASPECTRATIO', 0.05)
    r0 = params.get('R0', 1.0)
    omega_frame = params.get('OMEGAFRAME', 1.0)
    
    # Get coordinate arrays
    ymed = grid.ymed
    zmed = grid.zmed
    
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        device = vx.device
        dtype = vx.dtype
        
        # Convert coordinates to tensors on GPU
        ymed_t = torch.tensor(ymed, device=device, dtype=dtype)  # [ny]
        zmed_t = torch.tensor(zmed, device=device, dtype=dtype)  # [nz]
        
        # Determine active and ghost cell indices
        if has_ghost_cells:
            if inner:
                j_ghost = torch.arange(nghy, device=device, dtype=torch.long)
                jact = 2 * nghy - 1 - j_ghost
            else:
                j_start = nghy + grid_ny
                j_ghost = torch.arange(j_start, ny, device=device, dtype=torch.long)
                jact = 2 * j_start - 1 - j_ghost
        else:
            if inner:
                j_ghost = torch.arange(nghost, device=device, dtype=torch.long)
                jact = 2 * nghost - 1 - j_ghost
            else:
                j_start = ny - nghost
                j_ghost = torch.arange(j_start, ny, device=device, dtype=torch.long)
                jact = 2 * j_start - 1 - j_ghost
        
        # Get r values for ghost and active cells
        r_gh = ymed_t[j_ghost]
        r_act = ymed_t[jact]
        r_avg = 0.5 * (r_act + r_gh)
        
        # Keplerian factor: sqrt(r_act / r_gh)
        keplerian_factor = torch.sqrt(r_act / r_gh)  # [nghost]
        
        # Match std/boundaries.txt exactly:
        # 1 + (2 + SIGMASLOPE - FLARINGINDEX) * (r_act-r_gh)/R0
        #     * FLARINGINDEX * ASPECTRATIO^2 * (r_avg/R0)^(2*FLARINGINDEX-1)
        pressure_correction = 1.0 + (
            (2.0 + sigma_slope - flaring_index)
            * (r_act - r_gh) / r0
            * flaring_index
            * (aspect_ratio * aspect_ratio)
            * (r_avg / r0) ** (2.0 * flaring_index - 1.0)
        )  # [nghost]
        
        # Get velocity at the mirrored active row for each ghost row.
        vv = vx.index_select(1, jact)
        
        theta_act = zmed_t
        sin_theta_act = torch.sin(theta_act)
        v_total = vv + omega_frame * r_act.view(1, -1, 1) * sin_theta_act.view(1, 1, -1)
        
        keplerian_factor_b = keplerian_factor.view(1, -1, 1)
        pressure_correction_b = pressure_correction.view(1, -1, 1)
        
        v_gh = v_total * keplerian_factor_b * pressure_correction_b
        
        theta_gh = theta_act
        sin_theta_gh = torch.sin(theta_gh)
        frame_term = omega_frame * r_gh.view(1, -1, 1) * sin_theta_gh.view(1, 1, -1)
        v_gh = v_gh - frame_term
        
        # Assign to ghost cells
        if has_ghost_cells:
            if inner:
                vx[:, :nghy, :] = v_gh
            else:
                vx[:, j_start:ny, :] = v_gh
        else:
            if inner:
                vx[:, :nghost, :] = v_gh
            else:
                vx[:, j_start:ny, :] = v_gh
    else:
        # CPU implementation
        import math
        
        if has_ghost_cells:
            if inner:
                for j in range(nghy):
                    jact = 2 * nghy - 1 - j
                    r_act = ymed[jact]
                    r_gh = ymed[j]
                    r_avg = 0.5 * (r_act + r_gh)
                    
                    keplerian_factor = math.sqrt(r_act / r_gh)
                    pressure_correction = 1.0 + (
                        (2.0 + sigma_slope - flaring_index) * 
                        (r_act - r_gh) / r0 *
                        flaring_index * (aspect_ratio * aspect_ratio) *
                        (r_avg / r0) ** (2.0 * flaring_index - 1.0)
                    )
                    
                    for i in range(nx):
                        for k in range(nz):
                            theta_act = zmed[k]
                            theta_gh = zmed[k]
                            
                            vv = vx[i, jact, k]
                            v_total = vv + omega_frame * r_act * math.sin(theta_act)
                            v_gh = v_total * keplerian_factor * pressure_correction - omega_frame * r_gh * math.sin(theta_gh)
                            
                            vx[i, j, k] = v_gh
            else:
                j_start = nghy + grid_ny
                
                for j in range(j_start, ny):
                    jact = 2 * j_start - 1 - j
                    r_act = ymed[jact]
                    r_gh = ymed[j]
                    r_avg = 0.5 * (r_act + r_gh)
                    
                    keplerian_factor = math.sqrt(r_act / r_gh)
                    pressure_correction = 1.0 + (
                        (2.0 + sigma_slope - flaring_index) * 
                        (r_act - r_gh) / r0 *
                        flaring_index * (aspect_ratio * aspect_ratio) *
                        (r_avg / r0) ** (2.0 * flaring_index - 1.0)
                    )
                    
                    for i in range(nx):
                        for k in range(nz):
                            theta_act = zmed[k]
                            theta_gh = zmed[k]
                            
                            vv = vx[i, jact, k]
                            v_total = vv + omega_frame * r_act * math.sin(theta_act)
                            v_gh = v_total * keplerian_factor * pressure_correction - omega_frame * r_gh * math.sin(theta_gh)
                            
                            vx[i, j, k] = v_gh
        else:
            if inner:
                for j in range(nghost):
                    jact = 2 * nghost - 1 - j
                    r_act = ymed[jact]
                    r_gh = ymed[j]
                    r_avg = 0.5 * (r_act + r_gh)
                    
                    keplerian_factor = math.sqrt(r_act / r_gh)
                    pressure_correction = 1.0 + (
                        (2.0 + sigma_slope - flaring_index) * 
                        (r_act - r_gh) / r0 *
                        flaring_index * (aspect_ratio * aspect_ratio) *
                        (r_avg / r0) ** (2.0 * flaring_index - 1.0)
                    )
                    
                    for i in range(nx):
                        for k in range(nz):
                            theta_act = zmed[k]
                            theta_gh = zmed[k]
                            
                            vv = vx[i, jact, k]
                            v_total = vv + omega_frame * r_act * math.sin(theta_act)
                            v_gh = v_total * keplerian_factor * pressure_correction - omega_frame * r_gh * math.sin(theta_gh)
                            
                            vx[i, j, k] = v_gh
            else:
                j_start = ny - nghost
                
                for j in range(j_start, ny):
                    jact = 2 * j_start - 1 - j
                    r_act = ymed[jact]
                    r_gh = ymed[j]
                    r_avg = 0.5 * (r_act + r_gh)
                    
                    keplerian_factor = math.sqrt(r_act / r_gh)
                    pressure_correction = 1.0 + (
                        (2.0 + sigma_slope - flaring_index) * 
                        (r_act - r_gh) / r0 *
                        flaring_index * (aspect_ratio * aspect_ratio) *
                        (r_avg / r0) ** (2.0 * flaring_index - 1.0)
                    )
                    
                    for i in range(nx):
                        for k in range(nz):
                            theta_act = zmed[k]
                            theta_gh = zmed[k]
                            
                            vv = vx[i, jact, k]
                            v_total = vv + omega_frame * r_act * math.sin(theta_act)
                            v_gh = v_total * keplerian_factor * pressure_correction - omega_frame * r_gh * math.sin(theta_gh)
                            
                            vx[i, j, k] = v_gh


def apply_keplerian_3d_sph_vazim_col(
    vx: np.ndarray,
    grid: 'Grid',
    params: dict,
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply Keplerian 3D spherical azimuthal velocity boundary in colatitude (Z).

    Formula from FARGO3D std/boundaries.txt:
    (vv + OmegaFrame * r * sin(theta_act)) *
    (1 + FlaringIndex * cos(0.5*(theta_gh + theta_act)) * (theta_act - theta_gh))
    - r * OmegaFrame * sin(theta_gh)
    """
    nx, ny, nz = vx.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    has_ghost_cells = nz > grid_nz

    flaring_index = params.get('FLARINGINDEX', 0.5)
    omega_frame = params.get('OMEGAFRAME', 1.0)

    ymed = grid.ymed
    zmed = grid.zmed

    if HAS_TORCH and isinstance(vx, torch.Tensor):
        device = vx.device
        dtype = vx.dtype
        ymed_t = torch.tensor(ymed, device=device, dtype=dtype)
        zmed_t = torch.tensor(zmed, device=device, dtype=dtype)

        if has_ghost_cells:
            if lower:
                k_ghost = torch.arange(nghz, device=device, dtype=torch.long)
                kact = 2 * nghz - 1 - k_ghost
            else:
                k_start = nghz + grid_nz
                k_ghost = torch.arange(k_start, nz, device=device, dtype=torch.long)
                kact = 2 * k_start - 1 - k_ghost
        else:
            if lower:
                k_ghost = torch.arange(nghost, device=device, dtype=torch.long)
                kact = 2 * nghost - 1 - k_ghost
            else:
                k_start = nz - nghost
                k_ghost = torch.arange(k_start, nz, device=device, dtype=torch.long)
                kact = 2 * k_start - 1 - k_ghost

        theta_gh = zmed_t[k_ghost]
        theta_act = zmed_t[kact]
        correction = 1.0 + flaring_index * torch.cos(0.5 * (theta_gh + theta_act)) * (theta_act - theta_gh)

        vv = vx.index_select(2, kact)
        r = ymed_t.view(1, ny, 1)
        v_total = vv + omega_frame * r * torch.sin(theta_act).view(1, 1, -1)
        v_gh = v_total * correction.view(1, 1, -1) - omega_frame * r * torch.sin(theta_gh).view(1, 1, -1)

        if has_ghost_cells:
            if lower:
                vx[:, :, k_ghost] = v_gh
            else:
                vx[:, :, k_ghost] = v_gh
        else:
            if lower:
                vx[:, :, k_ghost] = v_gh
            else:
                vx[:, :, k_ghost] = v_gh
    else:
        import math

        if has_ghost_cells:
            if lower:
                k_range = range(nghz)
            else:
                k_start = nghz + grid_nz
                k_range = range(k_start, nz)
        else:
            if lower:
                k_range = range(nghost)
            else:
                k_start = nz - nghost
                k_range = range(k_start, nz)

        for k in k_range:
            if has_ghost_cells and lower:
                kact = 2 * nghz - 1 - k
            elif has_ghost_cells:
                kact = 2 * k_start - 1 - k
            elif lower:
                kact = 2 * nghost - 1 - k
            else:
                kact = 2 * k_start - 1 - k

            theta_act = zmed[kact]
            sin_theta_act = math.sin(theta_act)
            theta_gh = zmed[k]
            correction = 1.0 + flaring_index * math.cos(0.5 * (theta_gh + theta_act)) * (theta_act - theta_gh)
            sin_theta_gh = math.sin(theta_gh)
            for j in range(ny):
                r = ymed[j]
                for i in range(nx):
                    vv = vx[i, j, kact]
                    v_total = vv + omega_frame * r * sin_theta_act
                    vx[i, j, k] = v_total * correction - omega_frame * r * sin_theta_gh


def apply_antisymmetric_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply antisymmetric boundary conditions in Y direction.
    FULLY VECTORIZED for GPU!

    Pattern: |-a|0|a| for staggered fields
    This means:
    - Ghost cells: -a (negative of mirrored interior faces)
    - Staggered null face at the boundary: 0
    - Interior staggered faces: a (original values)
    """
    nx, ny, nz = field.shape
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    has_ghost_cells = ny > grid_ny

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if inner:
                # Set the inner staggered null face to ZERO
                field[:, nghy, :] = 0.0
                
                # Set ghost cells to negative of mirrored active cells
                # Ghost cell j gets value from active cell (2*nghy - j) with negative sign
                for j in range(nghy):
                    j_src = 2 * nghy - j
                    if j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]
            else:
                j_null = nghy + grid_ny
                # C boundparser writes the staggered null face at j=nghy+ny.
                field[:, j_null, :] = 0.0

                # The outer staggered side has nghy-1 ghost faces:
                # j = j_null + 1 .. ny-1 mirrored from j = j_null - 1 .. down.
                for j in range(j_null + 1, ny):
                    j_src = 2 * j_null - j
                    if j_src >= 0:
                        field[:, j, :] = -field[:, j_src, :]
        else:
            if inner:
                # Set the inner staggered null face to ZERO
                field[:, nghost, :] = 0.0
                
                # Set ghost cells to negative of mirrored active cells
                for j in range(nghost):
                    j_src = 2 * nghost - j
                    if j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]
            else:
                j_null = ny - nghost
                field[:, j_null, :] = 0.0

                for j in range(j_null + 1, ny):
                    j_src = 2 * j_null - j
                    if j_src >= 0:
                        field[:, j, :] = -field[:, j_src, :]
    else:
        # CPU implementation
        if has_ghost_cells:
            if inner:
                field[:, nghy, :] = 0.0
                for j in range(nghy):
                    j_src = 2 * nghy - j
                    if j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]
            else:
                j_null = nghy + grid_ny
                field[:, j_null, :] = 0.0
                for j in range(j_null + 1, ny):
                    j_src = 2 * j_null - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]
        else:
            if inner:
                field[:, nghost, :] = 0.0
                for j in range(nghost):
                    j_src = 2 * nghost - j
                    if j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]
            else:
                j_null = ny - nghost
                field[:, j_null, :] = 0.0
                for j in range(j_null + 1, ny):
                    j_src = 2 * j_null - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = -field[:, j_src, :]


def apply_symmetric_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply symmetric boundary conditions in Y direction for centered fields.

    Mirror centered values across the radial boundary face.
    """
    nx, ny, nz = field.shape
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    has_ghost_cells = ny > grid_ny

    if HAS_TORCH and isinstance(field, torch.Tensor):
        if has_ghost_cells:
            if inner:
                j_indices = torch.arange(nghy, device=field.device)
                src_indices = 2 * nghy - 1 - j_indices
                field[:, :nghy, :] = field[:, src_indices, :]
            else:
                j_start = nghy + grid_ny
                j_indices = torch.arange(j_start, ny, device=field.device)
                src_indices = 2 * j_start - 1 - j_indices
                src_indices = torch.clamp(src_indices, 0, ny - 1)
                field[:, j_start:ny, :] = field[:, src_indices, :]
        else:
            if inner:
                j_indices = torch.arange(nghost, device=field.device)
                src_indices = 2 * nghost - 1 - j_indices
                field[:, :nghost, :] = field[:, src_indices, :]
            else:
                j_start = ny - nghost
                j_indices = torch.arange(j_start, ny, device=field.device)
                src_indices = 2 * j_start - 1 - j_indices
                src_indices = torch.clamp(src_indices, 0, ny - 1)
                field[:, j_start:ny, :] = field[:, src_indices, :]
    else:
        if has_ghost_cells:
            if inner:
                for j in range(nghy):
                    field[:, j, :] = field[:, 2 * nghy - 1 - j, :]
            else:
                j_start = nghy + grid_ny
                for j in range(j_start, ny):
                    j_src = 2 * j_start - 1 - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = field[:, j_src, :]
        else:
            if inner:
                for j in range(nghost):
                    field[:, j, :] = field[:, 2 * nghost - 1 - j, :]
            else:
                j_start = ny - nghost
                for j in range(j_start, ny):
                    j_src = 2 * j_start - 1 - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = field[:, j_src, :]


def apply_open_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply open (outflow) boundary conditions in Y direction.
    FULLY VECTORIZED for GPU!

    Open boundaries allow material to flow out of the domain.
    """
    nx, ny, nz = field.shape
    
    # Get ghost cell count from grid if available
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    
    # Check if field has ghost cells (shape larger than active grid)
    has_ghost_cells = ny > grid_ny
    
    # Calculate actual number of ghost cells on each side
    nghost_inner = nghy
    nghost_outer = ny - (nghy + grid_ny) if has_ghost_cells else nghost

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if inner:
                # Inner boundary: copy from first active cell
                source = field[:, nghy:nghy+1, :]  # [nx, 1, nz]
                field[:, :nghy, :] = source.expand(nx, nghy, nz)
            else:
                # Outer boundary: copy from last active cell (only if ghost cells exist)
                if nghost_outer > 0:
                    source = field[:, nghy + grid_ny - 1:nghy + grid_ny, :]  # [nx, 1, nz]
                    field[:, nghy + grid_ny:ny, :] = source.expand(nx, nghost_outer, nz)
        else:
            # No ghost cells in field - use nghost parameter
            if inner:
                source = field[:, nghost:nghost+1, :]
                field[:, :nghost, :] = source.expand(nx, nghost, nz)
            else:
                if nghost > 0:
                    source = field[:, ny - nghost - 1:ny - nghost, :]
                    field[:, ny - nghost:ny, :] = source.expand(nx, nghost, nz)
    else:
        # CPU implementation - vectorized with slicing
        if has_ghost_cells:
            if inner:
                for j in range(nghy):
                    field[:, j, :] = field[:, nghy, :]
            else:
                for j in range(nghy + grid_ny, ny):
                    field[:, j, :] = field[:, nghy + grid_ny - 1, :]
        else:
            if inner:
                for j in range(nghost):
                    field[:, j, :] = field[:, nghost, :]
            else:
                for j in range(ny - nghost, ny):
                    field[:, j, :] = field[:, ny - nghost - 1, :]


def apply_reflecting_y(
    field: np.ndarray,
    grid: 'Grid',
    inner: bool = True,
    nghost: int = 3,
):
    """
    Apply reflecting boundary conditions in Y direction.
    FULLY VECTORIZED for GPU!

    Reflecting boundaries bounce material back into the domain.
    """
    nx, ny, nz = field.shape
    nghy = getattr(grid, 'nghy', nghost)
    grid_ny = getattr(grid, 'ny', ny - 2 * nghy)
    has_ghost_cells = ny > grid_ny

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if inner:
                # Mirror indices: ghost j -> 2*nghy - 1 - j
                j_indices = torch.arange(nghy, device=field.device)
                src_indices = 2 * nghy - 1 - j_indices
                field[:, :nghy, :] = field[:, src_indices, :]
            else:
                # Match the outer staggered null face convention used by the
                # generated FARGO3D boundary code: j_null = nghy + ny_active.
                j_null = nghy + grid_ny
                j_indices = torch.arange(j_null, ny, device=field.device)
                src_indices = 2 * j_null - 1 - j_indices
                src_indices = torch.clamp(src_indices, 0, ny - 1)
                field[:, j_null:ny, :] = field[:, src_indices, :]
        else:
            if inner:
                j_indices = torch.arange(nghost, device=field.device)
                src_indices = 2 * nghost - 1 - j_indices
                field[:, :nghost, :] = field[:, src_indices, :]
            else:
                j_null = ny - nghost
                j_indices = torch.arange(j_null, ny, device=field.device)
                src_indices = 2 * j_null - 1 - j_indices
                src_indices = torch.clamp(src_indices, 0, ny - 1)
                field[:, j_null:ny, :] = field[:, src_indices, :]
    else:
        # CPU implementation
        if has_ghost_cells:
            if inner:
                for j in range(nghy):
                    j_src = 2 * nghy - 1 - j
                    field[:, j, :] = field[:, j_src, :]
            else:
                j_null = nghy + grid_ny
                for j in range(j_null, ny):
                    j_src = 2 * j_null - 1 - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = field[:, j_src, :]
        else:
            if inner:
                for j in range(nghost):
                    j_src = 2 * nghost - 1 - j
                    field[:, j, :] = field[:, j_src, :]
            else:
                j_null = ny - nghost
                for j in range(j_null, ny):
                    j_src = 2 * j_null - 1 - j
                    if 0 <= j_src < ny:
                        field[:, j, :] = field[:, j_src, :]


def apply_open_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply open (outflow) boundary conditions in Z direction.
    FULLY VECTORIZED for GPU!

    Open boundaries allow material to flow out of the domain.
    """
    nx, ny, nz = field.shape
    
    # Get ghost cell count from grid if available
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    
    # Check if field has ghost cells (shape larger than active grid)
    has_ghost_cells = nz > grid_nz
    
    # Calculate actual number of ghost cells on each side
    nghost_lower = nghz
    nghost_upper = nz - (nghz + grid_nz) if has_ghost_cells else nghost

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if lower:
                # Lower boundary: copy from first active cell
                source = field[:, :, nghz:nghz+1]  # [nx, ny, 1]
                field[:, :, :nghz] = source.expand(nx, ny, nghz)
            else:
                # Upper boundary: copy from last active cell (only if ghost cells exist)
                if nghost_upper > 0:
                    source = field[:, :, nghz + grid_nz - 1:nghz + grid_nz]  # [nx, ny, 1]
                    field[:, :, nghz + grid_nz:nz] = source.expand(nx, ny, nghost_upper)
        else:
            # No ghost cells in field - use nghost parameter
            if lower:
                source = field[:, :, nghost:nghost+1]
                field[:, :, :nghost] = source.expand(nx, ny, nghost)
            else:
                if nghost > 0:
                    source = field[:, :, nz - nghost - 1:nz - nghost]
                    field[:, :, nz - nghost:nz] = source.expand(nx, ny, nghost)
    else:
        # CPU implementation - vectorized with slicing
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    field[:, :, k] = field[:, :, nghz]
            else:
                for k in range(nghz + grid_nz, nz):
                    field[:, :, k] = field[:, :, nghz + grid_nz - 1]
        else:
            if lower:
                for k in range(nghost):
                    field[:, :, k] = field[:, :, nghost]
            else:
                for k in range(nz - nghost, nz):
                    field[:, :, k] = field[:, :, nz - nghost - 1]


def apply_reflecting_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply reflecting boundary conditions in Z direction.
    FULLY VECTORIZED for GPU!

    Used for half-disk simulations at the equator.
    """
    nx, ny, nz = field.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    has_ghost_cells = nz > grid_nz

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if lower:
                # Mirror indices: ghost k -> 2*nghz - 1 - k
                k_indices = torch.arange(nghz, device=field.device)
                src_indices = 2 * nghz - 1 - k_indices
                field[:, :, :nghz] = field[:, :, src_indices]
            else:
                # Match the outer staggered null face convention used by the
                # generated FARGO3D boundary code: k_null = nghz + nz_active.
                k_null = nghz + grid_nz
                k_indices = torch.arange(k_null, nz, device=field.device)
                src_indices = 2 * k_null - 1 - k_indices
                src_indices = torch.clamp(src_indices, 0, nz - 1)
                field[:, :, k_null:nz] = field[:, :, src_indices]
        else:
            if lower:
                k_indices = torch.arange(nghost, device=field.device)
                src_indices = 2 * nghost - 1 - k_indices
                field[:, :, :nghost] = field[:, :, src_indices]
            else:
                k_null = nz - nghost
                k_indices = torch.arange(k_null, nz, device=field.device)
                src_indices = 2 * k_null - 1 - k_indices
                src_indices = torch.clamp(src_indices, 0, nz - 1)
                field[:, :, k_null:nz] = field[:, :, src_indices]
    else:
        # CPU implementation
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    k_src = 2 * nghz - 1 - k
                    field[:, :, k] = field[:, :, k_src]
            else:
                k_null = nghz + grid_nz
                for k in range(k_null, nz):
                    k_src = 2 * k_null - 1 - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = field[:, :, k_src]
        else:
            if lower:
                for k in range(nghost):
                    k_src = 2 * nghost - 1 - k
                    field[:, :, k] = field[:, :, k_src]
            else:
                k_null = nz - nghost
                for k in range(k_null, nz):
                    k_src = 2 * k_null - 1 - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = field[:, :, k_src]


def apply_antisymmetric_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply antisymmetric boundary conditions in Z direction.
    FULLY VECTORIZED for GPU!

    Pattern: |-a|0|a| for staggered fields (like Vz)
    This means:
    - Ghost cells: -a (negative of mirrored interior faces)
    - Staggered null face at the boundary: 0
    - Interior staggered faces: a (original values)
    """
    nx, ny, nz = field.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    has_ghost_cells = nz > grid_nz

    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        if has_ghost_cells:
            if lower:
                # Set the lower staggered null face to ZERO
                field[:, :, nghz] = 0.0
                
                # Set ghost cells to negative of mirrored active cells
                for k in range(nghz):
                    k_src = 2 * nghz - k
                    if k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]
            else:
                k_null = nghz + grid_nz
                # C boundparser writes the staggered null face at k=nghz+nz.
                field[:, :, k_null] = 0.0

                # The upper staggered side has nghz-1 ghost faces.
                for k in range(k_null + 1, nz):
                    k_src = 2 * k_null - k
                    if k_src >= 0:
                        field[:, :, k] = -field[:, :, k_src]
        else:
            if lower:
                # Set the lower staggered null face to ZERO
                field[:, :, nghost] = 0.0
                
                # Set ghost cells to negative of mirrored active cells
                for k in range(nghost):
                    k_src = 2 * nghost - k
                    if k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]
            else:
                k_null = nz - nghost
                field[:, :, k_null] = 0.0

                for k in range(k_null + 1, nz):
                    k_src = 2 * k_null - k
                    if k_src >= 0:
                        field[:, :, k] = -field[:, :, k_src]
    else:
        # CPU implementation
        if has_ghost_cells:
            if lower:
                # Set the lower staggered null face to ZERO
                field[:, :, nghz] = 0.0
                
                for k in range(nghz):
                    k_src = 2 * nghz - k
                    if k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]
            else:
                k_null = nghz + grid_nz
                field[:, :, k_null] = 0.0

                for k in range(k_null + 1, nz):
                    k_src = 2 * k_null - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]
        else:
            if lower:
                field[:, :, nghost] = 0.0
                
                for k in range(nghost):
                    k_src = 2 * nghost - k
                    if k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]
            else:
                k_null = nz - nghost
                field[:, :, k_null] = 0.0

                for k in range(k_null + 1, nz):
                    k_src = 2 * k_null - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = -field[:, :, k_src]


def apply_shearing_periodic(
    field: np.ndarray,
    grid: 'Grid',
    shear: float,
    time: float,
    y_boundary: bool = False,
):
    """
    Apply shearing periodic boundary conditions.

    Translated from ShearingPeriodicBC.c.

    Shearing periodic boundaries are used for shearing box simulations.
    The X boundaries are periodic but with a shear offset.

    Args:
        field: 3D field array
        grid: Grid object
        shear: Shear rate
        time: Current simulation time
        y_boundary: Also apply Y boundary conditions
    """
    nx, ny, nz = field.shape

    # Compute shear offset
    delta_y = shear * time

    # Shift in Y index
    dy = grid.dy[0] if hasattr(grid, 'dy') else 1.0
    shift = int(delta_y / dy)

    # Apply shearing periodic in X
    if HAS_TORCH and isinstance(field, torch.Tensor):
        if shift != 0:
            field.copy_(torch.roll(field, shifts=shift, dims=0))
    else:
        if shift != 0:
            for k in range(nz):
                for j in range(ny):
                    field[:, j, k] = np.roll(field[:, j, k], shift)


def apply_symmetric_z(
    field: np.ndarray,
    grid: 'Grid',
    lower: bool = True,
    nghost: int = 3,
):
    """
    Apply symmetric boundary conditions in Z direction for centered fields.
    FULLY VECTORIZED for GPU!

    Mirror centered values across the boundary face.

    For NGHZ ghost cells this gives:
    - lower: ghost k -> active (2*NGHZ-1-k)
    - upper: ghost k -> active (2*(k_start)-1-k)

    This matches the centered symmetric behavior used by FARGO3D's generated
    boundary code, rather than flat-copying the last active layer into every
    ghost cell.
    """
    nx, ny, nz = field.shape
    nghz = getattr(grid, 'nghz', nghost)
    grid_nz = getattr(grid, 'nz', nz - 2 * nghz)
    has_ghost_cells = nz > grid_nz

    if HAS_TORCH and isinstance(field, torch.Tensor):
        if has_ghost_cells:
            if lower:
                k_indices = torch.arange(nghz, device=field.device)
                src_indices = 2 * nghz - 1 - k_indices
                field[:, :, :nghz] = field[:, :, src_indices]
            else:
                k_start = nghz + grid_nz
                if k_start < nz:
                    k_indices = torch.arange(k_start, nz, device=field.device)
                    src_indices = 2 * k_start - 1 - k_indices
                    src_indices = torch.clamp(src_indices, 0, nz - 1)
                    field[:, :, k_start:nz] = field[:, :, src_indices]
        else:
            if lower:
                k_indices = torch.arange(nghost, device=field.device)
                src_indices = 2 * nghost - 1 - k_indices
                field[:, :, :nghost] = field[:, :, src_indices]
            else:
                k_start = nz - nghost
                if k_start < nz:
                    k_indices = torch.arange(k_start, nz, device=field.device)
                    src_indices = 2 * k_start - 1 - k_indices
                    src_indices = torch.clamp(src_indices, 0, nz - 1)
                    field[:, :, k_start:nz] = field[:, :, src_indices]
    else:
        if has_ghost_cells:
            if lower:
                for k in range(nghz):
                    field[:, :, k] = field[:, :, 2 * nghz - 1 - k]
            else:
                k_start = nghz + grid_nz
                for k in range(k_start, nz):
                    k_src = 2 * k_start - 1 - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = field[:, :, k_src]
        else:
            if lower:
                for k in range(nghost):
                    field[:, :, k] = field[:, :, 2 * nghost - 1 - k]
            else:
                k_start = nz - nghost
                for k in range(k_start, nz):
                    k_src = 2 * k_start - 1 - k
                    if 0 <= k_src < nz:
                        field[:, :, k] = field[:, :, k_src]


def apply_open_boundary_gpu(field, nghost, nx, ny, nz, inner):
    """
    PyTorch vectorized open boundary conditions for GPU.

    Uses torch.vstack for efficient boundary stacking.
    """
    if inner:
        # Inner boundary: copy from first active cell (nghost)
        boundary_slice = slice(0, nghost)
        source = field[:, nghost, :].unsqueeze(1)  # Shape: (nx, 1, nz)
        field[:, boundary_slice, :] = source.expand(nx, nghost, nz)
    else:
        # Outer boundary: copy from last active cell (ny - nghost - 1)
        boundary_slice = slice(ny - nghost, ny)
        source = field[:, ny - nghost - 1, :].unsqueeze(1)  # Shape: (nx, 1, nz)
        field[:, boundary_slice, :] = source.expand(nx, nghost, nz)


def apply_reflecting_boundary_gpu(field, nghost, nx, ny, nz, inner):
    """
    PyTorch vectorized reflecting boundary conditions for GPU.

    Uses torch.vstack for efficient mirror indexing.
    """
    device = field.device
    dtype = field.dtype

    if inner:
        # Inner boundary: mirror around nghost
        for j in range(nghost):
            j_src = 2 * nghost - 1 - j
            field[:, j, :] = field[:, j_src, :]
    else:
        # Outer boundary: mirror around ny - nghost - 1
        for j in range(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j
            field[:, j, :] = field[:, j_src, :]


@jit(nopython=True, parallel=True)
def apply_open_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for open boundary conditions (CPU fallback).
    """
    if inner:
        for j in prange(nghost):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, nghost, k]
    else:
        for j in prange(ny - nghost, ny):
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, ny - nghost - 1, k]


@jit(nopython=True, parallel=True)
def apply_reflecting_boundary_kernel(
    field: np.ndarray,
    nghost: int,
    nx: int,
    ny: int,
    nz: int,
    inner: bool,
):
    """
    JIT-compiled kernel for reflecting boundary conditions (CPU fallback).
    """
    if inner:
        for j in prange(nghost):
            j_src = 2 * nghost - 1 - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]
    else:
        for j in prange(ny - nghost, ny):
            j_src = 2 * (ny - nghost - 1) - j
            for i in prange(nx):
                for k in prange(nz):
                    field[i, j, k] = field[i, j_src, k]


def apply_damping_zone(
    field: np.ndarray,
    target: np.ndarray,
    grid: 'Grid',
    damping_rate: float,
    dt: float,
    inner: bool = True,
    width: float = 0.1,
):
    """
    Apply damping zone (Stockholm boundary).
    FULLY VECTORIZED for GPU!

    Damping zones gradually drive the solution toward a target state.
    """
    nx, ny, nz = field.shape

    # Compute damping zone extent
    y_min_val = grid.ymin[0] if hasattr(grid, 'ymin') else 0.0
    y_max_val = grid.ymax[-1] if hasattr(grid, 'ymax') else 1.0
    domain_size = y_max_val - y_min_val

    if inner:
        y_damp_max = y_min_val + width * domain_size
        y_damp_min = y_min_val
    else:
        y_damp_max = y_max_val
        y_damp_min = y_max_val - width * domain_size

    # Get y coordinates
    ymed = grid.ymed
    
    if HAS_TORCH and isinstance(field, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        device = field.device
        y_t = torch.tensor(ymed, device=device, dtype=field.dtype)
        
        # Create damping coefficient array [ny]
        y_in_damp = (y_t >= y_damp_min) & (y_t <= y_damp_max)
        
        if inner:
            frac = torch.where(y_in_damp, (y_damp_max - y_t) / (y_damp_max - y_damp_min + 1e-30), torch.zeros_like(y_t))
        else:
            frac = torch.where(y_in_damp, (y_t - y_damp_min) / (y_damp_max - y_damp_min + 1e-30), torch.zeros_like(y_t))
        
        kappa = damping_rate * frac * frac
        
        # Apply damping: field += dt * kappa * (target - field)
        # kappa is [ny], broadcast to [nx, ny, nz]
        field += dt * kappa.view(1, ny, 1) * (target - field)
    else:
        # CPU implementation
        for j in range(ny):
            y = ymed[j]
            if inner and y_min_val <= y <= y_damp_max:
                frac = (y_damp_max - y) / (y_damp_max - y_damp_min)
                kappa = damping_rate * frac * frac
                field[:, j, :] += dt * kappa * (target[:, j, :] - field[:, j, :])
            elif not inner and y_damp_min <= y <= y_max_val:
                frac = (y - y_damp_min) / (y_damp_max - y_damp_min)
                kappa = damping_rate * frac * frac
                field[:, j, :] += dt * kappa * (target[:, j, :] - field[:, j, :])


def apply_closed_boundary(
    vy: np.ndarray,
    vz: np.ndarray,
    grid: 'Grid',
    params: dict,
):
    """
    Apply closed (no-through-flow) boundary conditions.
    FULLY VECTORIZED for GPU!

    Closed boundaries enforce zero normal velocity at the boundary.
    """
    nx, ny, nz = vy.shape
    nghy = grid.nghy if hasattr(grid, 'nghy') else 3
    nghz = grid.nghz if hasattr(grid, 'nghz') else 3

    # Check which boundaries are closed
    ymin_closed = params.get('YMINCLOSED', False)
    ymax_closed = params.get('YMAXCLOSED', False)
    zmin_closed = params.get('ZMINCLOSED', False)
    zmax_closed = params.get('ZMAXCLOSED', False)

    if HAS_TORCH and isinstance(vy, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        # YMIN closed
        if ymin_closed:
            vy[:, nghy, :] = 0.0

        # YMAX closed
        if ymax_closed:
            vy[:, ny - nghy - 1, :] = 0.0

        # ZMIN closed
        if zmin_closed:
            vz[:, :, nghz] = 0.0

        # ZMAX closed
        if zmax_closed:
            vz[:, :, nz - nghz - 1] = 0.0
    else:
        # CPU implementation - vectorized with slicing
        if ymin_closed:
            vy[:, nghy, :] = 0.0
        if ymax_closed:
            vy[:, ny - nghy - 1, :] = 0.0
        if zmin_closed:
            vz[:, :, nghz] = 0.0
        if zmax_closed:
            vz[:, :, nz - nghz - 1] = 0.0


def apply_dust_hole_boundary(
    density: np.ndarray,
    grid: 'Grid',
    params: dict,
    hole_radius: float = 0.0,
):
    """
    Apply dust hole boundary conditions.
    FULLY VECTORIZED for GPU!

    Creates a depleted region in the inner disk for dust.
    """
    if hole_radius <= 0:
        return

    nx, ny, nz = density.shape
    ymed = grid.ymed

    if HAS_TORCH and isinstance(density, torch.Tensor):
        # FULLY VECTORIZED GPU implementation
        device = density.device
        y_t = torch.tensor(ymed, device=device, dtype=density.dtype)
        
        # Compute depletion factor for each radius [ny]
        depletion = torch.where(
            y_t < hole_radius,
            (y_t / hole_radius) ** 2,
            torch.ones_like(y_t)
        )
        
        # Apply depletion: multiply density by depletion factor
        density *= depletion.view(1, ny, 1)
    else:
        # CPU implementation - vectorized with numpy
        y_np = np.array(ymed)
        depletion = np.where(y_np < hole_radius, (y_np / hole_radius) ** 2, 1.0)
        density *= depletion.reshape(1, ny, 1)


class ClosedBoundaryHandler:
    """
    Handler for closed boundary conditions.

    Translated from closed_bc.c.
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize closed boundary handler.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Get boundary flags
        self.ymin_closed = params.get('YMINCLOSED', False)
        self.ymax_closed = params.get('YMAXCLOSED', False)
        self.zmin_closed = params.get('ZMINCLOSED', False)
        self.zmax_closed = params.get('ZMAXCLOSED', False)

    def apply(self, fluid):
        """
        Apply closed boundaries to a fluid.

        Args:
            fluid: Fluid object
        """
        apply_closed_boundary(
            fluid.vy.data,
            fluid.vz.data,
            self.grid,
            self.params
        )


def closed_boundary_gpu(vy, vz, nx, ny, nz, nghy, nghz, ymin_closed, ymax_closed, zmin_closed, zmax_closed):
    """
    PyTorch vectorized closed boundary conditions for GPU.

    Uses torch.vstack for efficient boundary stacking.
    Enforces zero normal velocity at closed boundaries.
    """
    # YMIN closed
    if ymin_closed:
        vy[:, nghy, :] = 0.0

    # YMAX closed
    if ymax_closed:
        vy[:, ny - nghy - 1, :] = 0.0

    # ZMIN closed
    if zmin_closed:
        vz[:, :, nghz] = 0.0

    # ZMAX closed
    if zmax_closed:
        vz[:, :, nz - nghz - 1] = 0.0


@jit(nopython=True, parallel=True)
def closed_boundary_kernel(vy, vz, nx, ny, nz, nghy, nghz, ymin_closed, ymax_closed, zmin_closed, zmax_closed):
    """
    JIT-compiled kernel for closed boundary conditions (CPU fallback).
    """
    # YMIN closed
    if ymin_closed:
        j = nghy
        for i in prange(nx):
            for k in prange(nz):
                vy[i, j, k] = 0.0

    # YMAX closed
    if ymax_closed:
        j = ny - nghy - 1
        for i in prange(nx):
            for k in prange(nz):
                vy[i, j, k] = 0.0

    # ZMIN closed
    if zmin_closed:
        k = nghz
        for i in prange(nx):
            for j in prange(ny):
                vz[i, j, k] = 0.0

    # ZMAX closed
    if zmax_closed:
        k = nz - nghz - 1
        for i in prange(nx):
            for j in prange(ny):
                vz[i, j, k] = 0.0
