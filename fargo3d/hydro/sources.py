"""
Sources module for FARGO3D Python.

Translated from: algogas.c, substep1_x.c, substep1_y.c, substep1_z.c,
                 substep2_a.c, substep2_b.c, substep3.c

This module handles the source terms in the hydrodynamic equations:
- Momentum equations (pressure gradient, gravity, viscosity)
- Energy equation (PdV work, heating/cooling)

All operations use PyTorch for GPU acceleration with fully vectorized operations.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from ..viscosity import ViscosityTensor, apply_viscosity
    HAS_VISCOSITY = True
except ImportError:
    HAS_VISCOSITY = False

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid

from ..core.fluid import GAS


def _extract_active_cells(field, grid: 'Grid'):
    """Extract active cells from a field that may have ghost cells.
    
    Args:
        field: 3D tensor or array
        grid: Grid object with ghost cell info
        
    Returns:
        Tuple of (active_field, has_ghost, slices) where slices can be used to put back
    """
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Check if field has ghost cells (larger than active grid)
    has_ghost = (field.shape[1] > grid.ny) or (field.shape[2] > grid.nz)
    
    if has_ghost:
        return field[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz], True, (nghx, nghy, nghz)
    else:
        return field, False, (0, 0, 0)


def _put_back_active_cells(result, active_data, grid: 'Grid', slices):
    """Put active cell results back into the full field.
    
    Args:
        result: Full field to modify
        active_data: Active cell data
        grid: Grid object
        slices: Tuple of (nghx, nghy, nghz) from extract
    """
    nghx, nghy, nghz = slices
    if nghx > 0 or nghy > 0 or nghz > 0:
        result[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz] = active_data
    from ..core.field import Field


class Sources:
    """
    Sources class for computing source terms.

    Translated from algogas.c - Sources function.

    This class coordinates the computation of all source terms
    in the hydrodynamic equations.
    """

    def __init__(self, grid: 'Grid', params):
        """
        Initialize sources.

        Args:
            grid: Grid object
            params: Simulation parameters (dict or Parameters object with .get() method)
        """
        self.grid = grid
        self.params = params

        # Get parameters
        self.omega_frame = params.get('OMEGAFRAME', 0.0)
        self.gamma = params.get('GAMMA', 1.4)
        isothermal = params.get('ISOTHERMAL', None)
        if isothermal is None:
            isothermal = not params.get('ADIABATIC', False)
        elif isinstance(isothermal, str):
            isothermal = isothermal.lower() in ('yes', 'true', '1', 'y')
        self.isothermal = bool(isothermal)
        self.G = params.get('G', 1.0)
        self.MSTAR = params.get('MSTAR', 1.0)
    
    def __call__(self, fluid: 'Fluid', dt: float):
        """
        Compute all source terms for a fluid.

        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Compute pressure (for ALL equation of state types, including isothermal)
        # In FARGO3D, pressure is computed for isothermal as P = rho * cs^2
        # where cs is stored in the Energy field
        self._compute_pressure(fluid)

        # Substep 1: Momentum source terms
        self._substep1(fluid, dt)

        # FARGO3D algogas.c applies the explicit viscosity module here,
        # after SubStep1_* and before SubStep2_*.
        if HAS_VISCOSITY and fluid.fluid_type == GAS:
            nu = self.params.get('NU', 0.0)
            alpha = self.params.get('ALPHAVISCOSITY', 0.0)
            if nu != 0.0 or alpha != 0.0:
                if not hasattr(self, '_viscosity_tensor'):
                    self._viscosity_tensor = ViscosityTensor(self.grid, self.params)
                self._viscosity_tensor.compute(fluid)
                apply_viscosity(fluid, self._viscosity_tensor, self.grid, dt)

        # FARGO3D runs SubStep2_a/SubStep2_b exactly once. Avoid a second
        # artificial-viscosity pass here so the source sequence stays aligned
        # with the C code.
        if self.params.get('SUBSTEP2', True):
            self._substep2(fluid, dt)

        # Substep 3: Energy update (adiabatic only)
        if not self.isothermal and fluid.energy is not None:
            self._substep3(fluid, dt)
    
    def _compute_pressure(self, fluid: 'Fluid'):
        """Compute pressure field for any equation of state."""
        if self.isothermal:
            # Isothermal: P = rho * cs^2
            # In FARGO3D, Energy field stores the sound speed cs
            from .pressure import compute_pressure_iso

            if fluid.energy is not None:
                # Use energy field as sound speed (FARGO3D convention)
                pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
            else:
                # Fallback to constant sound speed from aspect ratio
                # cs = aspect_ratio * sqrt(G*MSTAR/r) but this needs grid info
                # Use a default value or compute from parameters
                aspect_ratio = self.params.get('ASPECTRATIO', 0.05)
                # This is a simplified fallback - proper initialization should set energy field
                pressure = compute_pressure_iso(fluid.density.data, aspect_ratio)
            fluid.pressure = pressure
        else:
            # Adiabatic: P = (gamma - 1) * e
            from .pressure import compute_pressure_adi

            if fluid.energy is not None:
                pressure = compute_pressure_adi(fluid.energy.data, self.gamma)
                fluid.pressure = pressure
    
    def _substep1(self, fluid: 'Fluid', dt: float):
        """
        Substep 1: Compute momentum source terms.

        Translated from substep1_x.c, substep1_y.c, substep1_z.c.
        
        FARGO3D applies pressure gradient in SubStep1.
        Geometric terms are in Y and Z substeps (NOT in X!).
        """
        pressure = fluid.pressure if hasattr(fluid, 'pressure') and fluid.pressure is not None else None
        
        # For gravity, compute simple Keplerian potential if no external potential
        # FARGO3D uses Pot field which is computed from planet potentials
        potential = None
        if hasattr(fluid, 'potential') and fluid.potential is not None:
            potential = fluid.potential.data
        elif self.G > 0 and self.MSTAR > 0:
            # Compute simple stellar potential: Phi = -G*M/r
            # This is used if no external potential is provided
            if HAS_TORCH and torch.is_tensor(fluid.density.data):
                device = fluid.density.data.device
                dtype = fluid.density.data.dtype
                r = torch.as_tensor(self.grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
                potential = -self.G * self.MSTAR / r
            else:
                r = np.asarray(self.grid.ymed, dtype=np.float64).reshape(1, -1, 1)
                potential = -self.G * self.MSTAR / r
        
        # X direction - FARGO3D: ONLY pressure gradient, NO geometric terms
        substep1_x(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vx_temp.data,
            self.grid,
            dt,
            self.omega_frame,
            pressure,
            potential,
        )

        # Y direction - FARGO3D: pressure + geometric + gravity
        substep1_y(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vy_temp.data,
            self.grid,
            dt,
            self.G,
            self.MSTAR,
            self.omega_frame,
            pressure,
            potential,
        )

        # Z direction - FARGO3D: pressure + geometric + gravity
        substep1_z(
            fluid.density.data,
            fluid.vx.data,
            fluid.vy.data,
            fluid.vz.data,
            fluid.vz_temp.data,
            self.grid,
            dt,
            pressure,
            potential,
            self.omega_frame,
        )
    
    def _substep2(self, fluid: 'Fluid', dt: float):
        """
        Substep 2: Apply artificial viscosity once.
        
        Translated from substep2_a.c, substep2_b.c.
        """
        substep2_a(fluid, self.grid, dt)
        substep2_b(fluid, self.grid, dt)
    
    def _substep3(self, fluid: 'Fluid', dt: float):
        """
        Substep 3: Update energy for adiabatic simulations.
        
        Translated from substep3.c.
        """
        substep3(fluid, self.grid, dt, self.gamma)


def substep1_x(
    density,
    vx,
    vy,
    vz,
    vx_temp,
    grid: 'Grid',
    dt: float,
    omega_frame: float = 0.0,
    pressure=None,
    potential=None,
):
    """
    Compute X momentum source terms.

    Translated from substep1_x.c.

    FARGO3D applies the pressure gradient and, when POTENTIAL is enabled,
    the X-gradient of the gravitational potential in SubStep1_x.
    NO centrifugal/geometric terms are added here!
    The centrifugal terms for cylindrical/spherical coordinates are in SubStep1_y.
    
    This is a critical difference from what was previously implemented.
    
    Args:
        density: Density field
        vx: X velocity field
        vy: Y velocity field (unused in FARGO3D's substep1_x)
        vz: Z velocity field (unused in FARGO3D's substep1_x)
        vx_temp: Temporary X velocity field (output)
        grid: Grid object
        dt: Time step
        omega_frame: Frame rotation rate (unused in FARGO3D's substep1_x)
        pressure: Pressure field (optional)
        potential: Gravitational potential field (optional)
    """
    original_vx_temp = vx_temp
    output_is_torch = HAS_TORCH and isinstance(vx_temp, torch.Tensor)
    using_torch_path = HAS_TORCH and (
        isinstance(vx, torch.Tensor) or isinstance(vx_temp, torch.Tensor)
    )

    if using_torch_path:
        if not torch.is_tensor(vx):
            vx = torch.tensor(vx, dtype=torch.float64)
        if not torch.is_tensor(vx_temp):
            vx_temp = torch.tensor(vx_temp, dtype=torch.float64)
        if not torch.is_tensor(density):
            density = torch.tensor(density, device=vx.device, dtype=vx.dtype)
        if pressure is not None and not torch.is_tensor(pressure):
            pressure = torch.tensor(pressure, device=vx.device, dtype=vx.dtype)
        if potential is not None and not torch.is_tensor(potential):
            potential = torch.tensor(potential, device=vx.device, dtype=vx.dtype)

        device = vx.device
        dtype = vx.dtype

        # FARGO3D: vx_temp[ll] = vx[ll] (line 115)
        vx_temp.copy_(vx)
        
        # Get ghost cell counts
        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0
        
        # Check if fields have ghost cells
        has_ghost = (vx.shape[1] > grid.ny) or (vx.shape[2] > grid.nz)
        
        if has_ghost:
            # Extract active cells
            density_active = density[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            vx_active = vx[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            vx_temp_active = vx_temp[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            pressure_active = pressure[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if pressure is not None else None
            if potential is not None:
                if potential.shape == density.shape:
                    potential_active = potential[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
                elif (
                    potential.ndim == 3
                    and potential.shape[1] >= nghy + grid.ny
                    and (potential.shape[2] >= nghz + grid.nz or potential.shape[2] == 1)
                ):
                    z_slice = slice(nghz, nghz+grid.nz) if potential.shape[2] >= nghz + grid.nz else slice(None)
                    potential_active = potential[:, nghy:nghy+grid.ny, z_slice]
                else:
                    potential_active = potential
            else:
                potential_active = None
        else:
            density_active = density
            vx_active = vx
            vx_temp_active = vx_temp
            pressure_active = pressure
            potential_active = potential
        
        # Convert density to tensor if needed
        if not torch.is_tensor(density_active):
            density_active = torch.tensor(density_active, device=device, dtype=dtype)

        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0

        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx

        sxi_active = grid.sxi[nghx:nghx + grid.nx] if len(grid.sxi) > grid.nx else grid.sxi
        sxi_tensor = torch.as_tensor(sxi_active, device=device, dtype=dtype).view(-1, 1, 1)
        sxi_left = torch.roll(sxi_tensor, 1, dims=0)
        dxmed = 0.5 * (sxi_tensor + sxi_left)

        inv_diff_x = grid.inv_diff_xmed[nghx:nghx + grid.nx] if len(grid.inv_diff_xmed) > grid.nx else grid.inv_diff_xmed
        inv_diff_x_t = torch.as_tensor(inv_diff_x, device=device, dtype=dtype).view(-1, 1, 1)

        # Compute Inv_zone_size_xmed(i,j,k) exactly like define.h
        if grid.coordsys.name == "SPHERICAL":
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
            sin_zmed = torch.sin(zmed_tensor)
            sin_zmed = torch.where(torch.abs(sin_zmed) > 1e-30, sin_zmed, torch.full_like(sin_zmed, 1e-30))
            inv_zone_size_xmed = inv_diff_x_t / (ymed_tensor * sin_zmed)
        elif grid.coordsys.name == "CYLINDRICAL":
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            inv_zone_size_xmed = inv_diff_x_t / ymed_tensor
        else:
            inv_zone_size_xmed = inv_diff_x_t

        # FARGO3D substep1_x.c line 116:
        # vx_temp[ll] -= dtOVERrhom*(p[ll]-p[llxm])*Inv_zone_size_xmed(i,j,k);
        # Pressure gradient plus potential gradient, with NO geometric terms.
        if pressure_active is not None:
            if not torch.is_tensor(pressure_active):
                pressure_active = torch.tensor(pressure_active, device=device, dtype=dtype)
            
            p_left = torch.roll(pressure_active, 1, dims=0)
            rho_left = torch.roll(density_active, 1, dims=0)
            dt_over_rhom = 2.0 * dt * dxmed / (
                density_active * sxi_tensor + rho_left * sxi_left + 1e-30
            )
            
            if has_ghost:
                vx_temp_active -= dt_over_rhom * (pressure_active - p_left) * inv_zone_size_xmed
            else:
                vx_temp -= dt_over_rhom * (pressure_active - p_left) * inv_zone_size_xmed

        if potential_active is not None:
            if not torch.is_tensor(potential_active):
                potential_active = torch.tensor(potential_active, device=device, dtype=dtype)
            if potential_active.shape != density_active.shape:
                potential_active = potential_active.expand_as(density_active)

            pot_left = torch.roll(potential_active, 1, dims=0)

            if has_ghost:
                vx_temp_active -= dt * (potential_active - pot_left) * inv_zone_size_xmed
            else:
                vx_temp -= dt * (potential_active - pot_left) * inv_zone_size_xmed
        if not output_is_torch:
            np.copyto(original_vx_temp, vx_temp.detach().cpu().numpy())
    else:
        vx_temp[:] = vx

        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0
        has_ghost = (vx.shape[1] > grid.ny) or (vx.shape[2] > grid.nz)

        if has_ghost:
            density_active = density[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            vx_temp_active = vx_temp[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            pressure_active = pressure[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz] if pressure is not None and getattr(pressure, "shape", None) == density.shape else pressure
            if potential is not None and getattr(potential, "shape", None) == density.shape:
                potential_active = potential[nghx:nghx+grid.nx, nghy:nghy+grid.ny, nghz:nghz+grid.nz]
            elif (
                potential is not None
                and getattr(potential, "ndim", 0) == 3
                and potential.shape[1] >= nghy + grid.ny
                and (potential.shape[2] >= nghz + grid.nz or potential.shape[2] == 1)
            ):
                z_slice = slice(nghz, nghz+grid.nz) if potential.shape[2] >= nghz + grid.nz else slice(None)
                potential_active = potential[:, nghy:nghy+grid.ny, z_slice]
            else:
                potential_active = potential
        else:
            density_active = density
            vx_temp_active = vx_temp
            pressure_active = pressure
            potential_active = potential

        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        sxi_active = grid.sxi[nghx:nghx + grid.nx] if len(grid.sxi) > grid.nx else grid.sxi
        sxi_arr = np.asarray(sxi_active, dtype=np.float64).reshape(-1, 1, 1)
        sxi_left = np.roll(sxi_arr, 1, axis=0)
        dxmed = 0.5 * (sxi_arr + sxi_left)

        inv_diff_x = grid.inv_diff_xmed[nghx:nghx + grid.nx] if len(grid.inv_diff_xmed) > grid.nx else grid.inv_diff_xmed
        inv_diff_x_arr = np.asarray(inv_diff_x, dtype=np.float64).reshape(-1, 1, 1)

        if grid.coordsys.name == "SPHERICAL":
            ymed_arr = np.asarray(ymed_active, dtype=np.float64).reshape(1, -1, 1)
            zmed_arr = np.asarray(zmed_active, dtype=np.float64).reshape(1, 1, -1)
            sin_zmed = np.sin(zmed_arr)
            sin_zmed = np.where(np.abs(sin_zmed) > 1e-30, sin_zmed, 1e-30)
            inv_zone_size_xmed = inv_diff_x_arr / (ymed_arr * sin_zmed)
        elif grid.coordsys.name == "CYLINDRICAL":
            ymed_arr = np.asarray(ymed_active, dtype=np.float64).reshape(1, -1, 1)
            inv_zone_size_xmed = inv_diff_x_arr / ymed_arr
        else:
            inv_zone_size_xmed = inv_diff_x_arr

        if pressure_active is not None:
            p_left = np.roll(pressure_active, 1, axis=0)
            rho_left = np.roll(density_active, 1, axis=0)
            dt_over_rhom = 2.0 * dt * dxmed / (
                density_active * sxi_arr + rho_left * sxi_left + 1e-30
            )
            vx_temp_active -= dt_over_rhom * (pressure_active - p_left) * inv_zone_size_xmed

        if potential_active is not None:
            if potential_active.shape != density_active.shape:
                potential_active = np.broadcast_to(potential_active, density_active.shape)
            pot_left = np.roll(potential_active, 1, axis=0)
            vx_temp_active -= dt * (potential_active - pot_left) * inv_zone_size_xmed


def substep1_y(
    density,
    vx,
    vy,
    vz,
    vy_temp,
    grid: 'Grid',
    dt: float,
    G: float = 1.0,
    MSTAR: float = 1.0,
    omega_frame: float = 0.0,
    pressure=None,
    potential=None,
):
    """
    Compute Y momentum source terms.

    Translated from substep1_y.c.

    FARGO3D applies:
    1. Pressure gradient (one-sided difference)
    2. Geometric terms (centrifugal) using AVERAGED velocities
    3. Gravity/potential
    
    CRITICAL: For SPHERICAL/CYLINDRICAL, FARGO3D uses vx_half (averaged vx)
    for the geometric terms, NOT the raw vx. The averaging is a 4-cell average:
    vphi = 0.25*(vx_half[ll] + vx_half[llxp] + vx_half[llym] + vx_half[llxp-pitch])
    
    Args:
        density: Density field
        vx: X velocity field (used for averaging)
        vy: Y velocity field
        vz: Z velocity field (used for averaging in SPHERICAL)
        vy_temp: Temporary Y velocity field (output)
        grid: Grid object
        dt: Time step
        G: Gravitational constant (default 1.0)
        MSTAR: Central star mass (default 1.0)
        omega_frame: Frame rotation rate (default 0.0)
        pressure: Pressure field (optional)
        potential: Gravitational potential field (optional)
    """
    original_vy_temp = vy_temp
    output_is_torch = HAS_TORCH and isinstance(vy_temp, torch.Tensor)

    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float64)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float64)

    # FARGO3D line 149: vy_temp[ll] = vy[ll]
    vy_temp.copy_(vy)
    
    # Extract active cells if needed
    density_a, has_ghost, slices = _extract_active_cells(density, grid)
    vx_a, _, _ = _extract_active_cells(vx, grid)
    vy_a, _, _ = _extract_active_cells(vy, grid)
    vz_a, _, _ = _extract_active_cells(vz, grid)
    vy_temp_a, _, _ = _extract_active_cells(vy_temp, grid)
    pressure_a, _, _ = _extract_active_cells(pressure, grid) if pressure is not None else (None, False, (0,0,0))
    potential_a, _, _ = _extract_active_cells(potential, grid) if potential is not None else (None, False, (0,0,0))

    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0

    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
    ymin_active = grid.ymin[nghy:nghy + grid.ny + 1] if hasattr(grid, 'ymin') and len(grid.ymin) > grid.ny else ymed_active
    zmin_active = grid.zmin[nghz:nghz + grid.nz + 1] if hasattr(grid, 'zmin') and len(grid.zmin) > grid.nz else zmed_active
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy

    device = vy_a.device
    dtype = vy_a.dtype

    if grid.coordsys.name == "CYLINDRICAL":
        # FARGO3D substep1_y.c lines 186-210 (CYLINDRICAL)
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        ymin_tensor = torch.tensor(ymin_active[:-1], device=device, dtype=dtype).view(1, -1, 1)
        dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)

        # FARGO3D: vphi = .25*(vx_half[ll] + vx_half[llxp] + vx_half[llym] + vx_half[llxp-pitch])
        # CRITICAL: Y boundaries are NOT periodic - must handle boundaries properly
        vx_xp = torch.roll(vx_a, -1, dims=0)   # X is periodic - roll is OK
        
        # Y direction - use proper boundary handling
        vx_ym = torch.zeros_like(vx_a)
        vx_ym[:, 1:, :] = vx_a[:, :-1, :]      # j-1 for j>0
        vx_ym[:, 0, :] = vx_a[:, 0, :]         # At j=0, use same value
        
        vx_xpym = torch.zeros_like(vx_a)
        vx_xpym[:, 1:, :] = vx_xp[:, :-1, :]   # (i+1, j-1) for j>0
        vx_xpym[:, 0, :] = vx_xp[:, 0, :]      # At j=0, use (i+1, 0)
        
        vphi = 0.25 * (vx_a + vx_xp + vx_ym + vx_xpym)
        vphi = vphi + ymin_tensor * omega_frame  # FARGO3D uses ymin(j) here
        
        # FARGO3D: vy_temp[ll] += vphi*vphi/ymin(j)*dt
        vy_temp_a += dt * vphi * vphi / ymin_tensor

        # Pressure gradient (FARGO3D line 150)
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            # CRITICAL: Use one-sided difference at boundaries
            p_left = torch.zeros_like(pressure_a)
            p_left[:, 1:, :] = pressure_a[:, :-1, :]
            p_left[:, 0, :] = pressure_a[:, 0, :]
            dp_dy = (pressure_a - p_left) / dy_3d
            rho_left = torch.zeros_like(density_a)
            rho_left[:, 1:, :] = density_a[:, :-1, :]
            rho_left[:, 0, :] = density_a[:, 0, :]
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vy_temp_a -= dt * dp_dy / rho_avg

        # Gravity/potential (FARGO3D lines 242-244)
        # CRITICAL: Use one-sided difference at inner boundary to avoid wrap-around
        if potential_a is not None:
            if not torch.is_tensor(potential_a):
                potential_a = torch.tensor(potential_a, device=device, dtype=dtype)
            # Create shifted array with boundary handling
            pot_left = torch.zeros_like(potential_a)
            pot_left[:, 1:, :] = potential_a[:, :-1, :]  # j-1 for j>0
            pot_left[:, 0, :] = potential_a[:, 0, :]    # At j=0, use same value (no gradient at boundary)
            vy_temp_a -= dt * (potential_a - pot_left) / dy_3d

    elif grid.coordsys.name == "SPHERICAL":
        # Match substep1_y.c, but do it with batched Torch ops on the full
        # staggered mesh to avoid the slow Python j/k loops on GPU.
        density_full = density if torch.is_tensor(density) else torch.tensor(density, device=device, dtype=dtype)
        vx_full = vx if torch.is_tensor(vx) else torch.tensor(vx, device=device, dtype=dtype)
        vy_full = vy if torch.is_tensor(vy) else torch.tensor(vy, device=device, dtype=dtype)
        vz_full = vz if torch.is_tensor(vz) else torch.tensor(vz, device=device, dtype=dtype)
        vy_temp_full = vy_temp
        pressure_full = None if pressure is None else (pressure if torch.is_tensor(pressure) else torch.tensor(pressure, device=device, dtype=dtype))
        potential_full = None if potential is None else (potential if torch.is_tensor(potential) else torch.tensor(potential, device=device, dtype=dtype))
        if pressure_full is not None and pressure_full.shape != density_full.shape:
            pressure_full = pressure_full.expand_as(density_full)
        if potential_full is not None and potential_full.shape != density_full.shape:
            potential_full = potential_full.expand_as(density_full)

        nx_full, ny_full, nz_full = density_full.shape
        nghx = getattr(grid, "nghx", 0)

        vy_temp_full.copy_(vy_full)
        if nghx > 0:
            x_slice = slice(1, nx_full - 1)
            vx_xp_cur = vx_full[2:, 1:-1, 1:-1]
            vx_xp_ym = vx_full[2:, :-2, 1:-1]
        else:
            x_slice = slice(None)
            vx_xp = torch.roll(vx_full, -1, dims=0)
            vx_xp_cur = vx_xp[:, 1:-1, 1:-1]
            vx_xp_ym = vx_xp[:, :-2, 1:-1]

        rho_cur = density_full[x_slice, 1:-1, 1:-1]
        rho_ym = density_full[x_slice, :-2, 1:-1]

        dymed = torch.as_tensor(grid.ymed[1:-1] - grid.ymed[:-2], device=device, dtype=dtype).view(1, -1, 1)
        dy_cur = torch.as_tensor(grid.ymin[2:-1] - grid.ymin[1:-2], device=device, dtype=dtype).view(1, -1, 1)
        dy_prev = torch.as_tensor(grid.ymin[1:-2] - grid.ymin[:-3], device=device, dtype=dtype).view(1, -1, 1)
        ymin_cur = torch.as_tensor(grid.ymin[1:-2], device=device, dtype=dtype).view(1, -1, 1)
        sin_zmed = torch.as_tensor(np.sin(grid.zmed[1:-1]), device=device, dtype=dtype).view(1, 1, -1)

        dt_over_rhom = 2.0 * dt / (rho_cur * dy_cur + rho_ym * dy_prev + 1e-30) * dymed

        vy_target = vy_temp_full[x_slice, 1:-1, 1:-1]

        if pressure_full is not None:
            p_cur = pressure_full[x_slice, 1:-1, 1:-1]
            p_ym = pressure_full[x_slice, :-2, 1:-1]
            vy_target -= dt_over_rhom * (p_cur - p_ym) / dymed

        vx_cur = vx_full[x_slice, 1:-1, 1:-1]
        vx_ym = vx_full[x_slice, :-2, 1:-1]
        vphi = 0.25 * (vx_cur + vx_xp_cur + vx_ym + vx_xp_ym)
        vphi = vphi + ymin_cur * sin_zmed * omega_frame

        vz_cur = vz_full[x_slice, 1:-1, 1:-1]
        vz_zp = vz_full[x_slice, 1:-1, 2:]
        vz_ym = vz_full[x_slice, :-2, 1:-1]
        vz_ym_zp = vz_full[x_slice, :-2, 2:]
        vzz = 0.25 * (vz_cur + vz_zp + vz_ym + vz_ym_zp)

        vy_target += dt * (vphi * vphi + vzz * vzz) / ymin_cur

        if potential_full is not None:
            pot_cur = potential_full[x_slice, 1:-1, 1:-1]
            pot_ym = potential_full[x_slice, :-2, 1:-1]
            vy_target -= (pot_cur - pot_ym) * dt / dymed

        if not output_is_torch:
            np.copyto(original_vy_temp, vy_temp.detach().cpu().numpy())
        return

    else:
        # CARTESIAN - just pressure gradient and potential
        dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
        
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            # CRITICAL: Use one-sided difference at boundaries (Y is not periodic)
            p_left = torch.zeros_like(pressure_a)
            p_left[:, 1:, :] = pressure_a[:, :-1, :]
            p_left[:, 0, :] = pressure_a[:, 0, :]
            dp_dy = (pressure_a - p_left) / dy_3d
            rho_left = torch.zeros_like(density_a)
            rho_left[:, 1:, :] = density_a[:, :-1, :]
            rho_left[:, 0, :] = density_a[:, 0, :]
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vy_temp_a -= dt * dp_dy / rho_avg

        if potential_a is not None:
            if not torch.is_tensor(potential_a):
                potential_a = torch.tensor(potential_a, device=device, dtype=dtype)
            # CRITICAL: Use one-sided difference at boundaries to avoid wrap-around
            pot_left = torch.zeros_like(potential_a)
            pot_left[:, 1:, :] = potential_a[:, :-1, :]  # j-1 for j>0
            pot_left[:, 0, :] = potential_a[:, 0, :]    # At j=0, use same value (no gradient at boundary)
            vy_temp_a -= dt * (potential_a - pot_left) / dy_3d

    # Copy active results back to full field if needed
    if has_ghost:
        _put_back_active_cells(vy_temp, vy_temp_a, grid, slices)

    if not output_is_torch:
        np.copyto(original_vy_temp, vy_temp.detach().cpu().numpy())


def substep1_z(
    density,
    vx,
    vy,
    vz,
    vz_temp,
    grid: 'Grid',
    dt: float,
    pressure=None,
    potential=None,
    omega_frame: float = 0.0,
):
    """
    Compute Z momentum source terms.
    
    Translated from substep1_z.c.

    FARGO3D applies:
    1. Pressure gradient (one-sided difference)
    2. Geometric terms using AVERAGED velocities
    3. Gravity/potential
    
    CRITICAL: For SPHERICAL coordinates, FARGO3D uses:
    - vphi = 0.25*(vx_half[ll] + vx_half[llxp] + vx_half[llzm] + vx_half[llxp-stride])
    - vphi += ymed(j)*sin(zmin(k))*OMEGAFRAME
    - vz_temp += vphi*vphi*cos(zmin(k))/(sin(zmin(k))*ymed(j))*dt
    
    The geometric term is the centrifugal term in the theta-direction momentum equation.
    
    Args:
        density: Density field
        vx: X velocity field (used for averaging)
        vy: Y velocity field (unused in SPHERICAL z-momentum)
        vz: Z velocity field
        vz_temp: Temporary Z velocity field (output)
        grid: Grid object
        dt: Time step
        pressure: Pressure field (optional)
        potential: Gravitational potential field (optional)
        omega_frame: Frame rotation rate (default 0.0)
    """
    original_vz_temp = vz_temp
    output_is_torch = HAS_TORCH and isinstance(vz_temp, torch.Tensor)

    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float64)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float64)
    
    # FARGO3D line 178: vz_temp[ll] = vz[ll]
    vz_temp.copy_(vz)
    
    # Extract active cells if needed
    density_a, has_ghost, slices = _extract_active_cells(density, grid)
    vx_a, _, _ = _extract_active_cells(vx, grid)
    vy_a, _, _ = _extract_active_cells(vy, grid)
    vz_a, _, _ = _extract_active_cells(vz, grid)
    vz_temp_a, _, _ = _extract_active_cells(vz_temp, grid)
    pressure_a, _, _ = _extract_active_cells(pressure, grid) if pressure is not None else (None, False, (0,0,0))
    potential_a, _, _ = _extract_active_cells(potential, grid) if potential is not None else (None, False, (0,0,0))
    
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0

    ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
    zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
    ymin_active = grid.ymin[nghy:nghy + grid.ny + 1] if hasattr(grid, 'ymin') and len(grid.ymin) > grid.ny else ymed_active
    zmin_active = grid.zmin[nghz:nghz + grid.nz + 1] if hasattr(grid, 'zmin') and len(grid.zmin) > grid.nz else zmed_active
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz

    device = vz_a.device
    dtype = vz_a.dtype

    if grid.coordsys.name == "SPHERICAL":
        # FARGO3D substep1_z.c lines 123-185 use the full staggered mesh.
        density_full = density if torch.is_tensor(density) else torch.tensor(density, device=device, dtype=dtype)
        vx_full = vx if torch.is_tensor(vx) else torch.tensor(vx, device=device, dtype=dtype)
        vz_full = vz if torch.is_tensor(vz) else torch.tensor(vz, device=device, dtype=dtype)
        vz_temp_full = vz_temp
        pressure_full = None if pressure is None else (pressure if torch.is_tensor(pressure) else torch.tensor(pressure, device=device, dtype=dtype))
        potential_full = None if potential is None else (potential if torch.is_tensor(potential) else torch.tensor(potential, device=device, dtype=dtype))
        if pressure_full is not None and pressure_full.shape != density_full.shape:
            pressure_full = pressure_full.expand_as(density_full)
        if potential_full is not None and potential_full.shape != density_full.shape:
            potential_full = potential_full.expand_as(density_full)

        ymed_full = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
        zmed_full = torch.tensor(grid.zmed, device=device, dtype=dtype).view(1, 1, -1)
        zmin_full = torch.tensor(grid.zmin, device=device, dtype=dtype).view(1, 1, -1)
        dz_full = zmin_full[:, :, 1:] - zmin_full[:, :, :-1]

        j_slice = slice(1, -1)
        k_slice = slice(1, -1)
        vx_xp = torch.roll(vx_full, -1, dims=0)

        rho_cur = density_full[:, j_slice, k_slice]
        rho_zm = density_full[:, j_slice, :-2]
        dz_cur = dz_full[:, :, 1:-1]
        dz_prev = dz_full[:, :, :-2]
        dz_med = zmed_full[:, :, 1:-1] - zmed_full[:, :, :-2]
        ymed_cur = ymed_full[:, 1:-1, :]
        dt_over_rhom = 2.0 * dt * dz_med / (
            rho_cur * dz_cur + rho_zm * dz_prev + 1e-30
        )

        # STEP 1: Pressure gradient (FARGO3D line 150) - BEFORE geometric terms!
        if pressure_full is not None:
            vz_temp_full[:, j_slice, k_slice] -= dt_over_rhom * (
                pressure_full[:, j_slice, k_slice] - pressure_full[:, j_slice, :-2]
            ) / (ymed_cur * dz_med)

        # STEP 2: Geometric terms (FARGO3D lines 194-206)
        vphi = 0.25 * (
            vx_full[:, j_slice, k_slice]
            + vx_xp[:, j_slice, k_slice]
            + vx_full[:, j_slice, :-2]
            + vx_xp[:, j_slice, :-2]
        )
        zmin_cur = zmin_full[:, :, 1:-2]
        vphi = vphi + ymed_cur * torch.sin(zmin_cur) * omega_frame

        sin_zmin = torch.sin(zmin_cur)
        cos_zmin = torch.cos(zmin_cur)
        sin_zmin_safe = torch.where(torch.abs(sin_zmin) > 1e-12, sin_zmin, torch.full_like(sin_zmin, 1e-12))
        vz_temp_full[:, j_slice, k_slice] += dt * vphi * vphi * cos_zmin / (
            sin_zmin_safe * ymed_cur
        )

        # STEP 3: Potential gradient (FARGO3D line 243)
        if potential_full is not None:
            vz_temp_full[:, j_slice, k_slice] -= dt * (
                potential_full[:, j_slice, k_slice] - potential_full[:, j_slice, :-2]
            ) / (ymed_cur * dz_med)

        if not output_is_torch:
            np.copyto(original_vz_temp, vz_temp.detach().cpu().numpy())
        return

    elif grid.coordsys.name == "CYLINDRICAL":
        # FARGO3D substep1_z.c lines 149-173 (CYLINDRICAL)
        dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Pressure gradient
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            # CRITICAL: Use one-sided difference at boundaries (Z is not periodic)
            p_left = torch.zeros_like(pressure_a)
            p_left[:, :, 1:] = pressure_a[:, :, :-1]
            p_left[:, :, 0] = pressure_a[:, :, 0]
            dp_dz = (pressure_a - p_left) / dz_3d
            rho_left = torch.zeros_like(density_a)
            rho_left[:, :, 1:] = density_a[:, :, :-1]
            rho_left[:, :, 0] = density_a[:, :, 0]
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vz_temp_a -= dt * dp_dz / rho_avg

        # Gravity/potential
        if potential_a is not None:
            if not torch.is_tensor(potential_a):
                potential_a = torch.tensor(potential_a, device=device, dtype=dtype)
            pot_left = torch.zeros_like(potential_a)
            pot_left[:, :, 1:] = potential_a[:, :, :-1]
            pot_left[:, :, 0] = potential_a[:, :, 0]
            vz_temp_a -= dt * (potential_a - pot_left) / dz_3d

    else:
        # CARTESIAN
        dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Pressure gradient (FARGO3D lines 126-127)
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            # CRITICAL: Use one-sided difference at boundaries (Z is not periodic)
            p_left = torch.zeros_like(pressure_a)
            p_left[:, :, 1:] = pressure_a[:, :, :-1]
            p_left[:, :, 0] = pressure_a[:, :, 0]
            dp_dz = (pressure_a - p_left) / dz_3d
            rho_left = torch.zeros_like(density_a)
            rho_left[:, :, 1:] = density_a[:, :, :-1]
            rho_left[:, :, 0] = density_a[:, :, 0]
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vz_temp_a -= dt * dp_dz / rho_avg

        # Gravity/potential (FARGO3D lines 129-131)
        if potential_a is not None:
            if not torch.is_tensor(potential_a):
                potential_a = torch.tensor(potential_a, device=device, dtype=dtype)
            pot_left = torch.zeros_like(potential_a)
            pot_left[:, :, 1:] = potential_a[:, :, :-1]
            pot_left[:, :, 0] = potential_a[:, :, 0]
            vz_temp_a -= dt * (potential_a - pot_left) / dz_3d
    
    # Copy active results back to full field if needed
    if has_ghost:
        _put_back_active_cells(vz_temp, vz_temp_a, grid, slices)

    if not output_is_torch:
        np.copyto(original_vz_temp, vz_temp.detach().cpu().numpy())


def substep2_a(fluid: 'Fluid', grid: 'Grid', dt: float):
    """
    Substep 2a: Compute artificial viscosity pressure.
    
    Translated from substep2_a.c.
    
    FARGO3D computes artificial viscosity (Monaghan switch) here.
    This is for shock handling - computes pressure-like term from
    velocity convergence (compression).
    
    The artificial viscosity is only applied in compressing flows (dv < 0).
    FARGO3D uses CVNR = 1.41 (Courant number for artificial viscosity).
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
    """
    # Get velocity and density fields
    vx = fluid.vx.data
    vy = fluid.vy.data
    vz = fluid.vz.data
    rho = fluid.density.data
    
    # Ensure tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(rho):
        rho = torch.tensor(rho, dtype=torch.float64)
    
    device = vx.device
    dtype = vx.dtype
    
    # CVNR is the Courant number for artificial viscosity (from define.h)
    # FARGO3D: CVNR = 1.41
    CVNR = 1.41
    
    # Compute velocity differences (for compression detection)
    # FARGO3D substep2_a.c lines 124-159:
    # dvx = vx[llxp]-vx[ll]
    # CRITICAL: X is periodic, Y and Z are NOT periodic
    vx_xp = torch.roll(vx, -1, dims=0)  # X is periodic - roll is OK
    
    # FARGO3D substep2_a.c loops over size_y = Ny+2*NGHY-1 and
    # size_z = Nz+2*NGHZ-1, so the last Y/Z layers are intentionally left
    # untouched rather than mirrored from the edge velocity.
    vy_yp = torch.zeros_like(vy)
    vy_yp[:, :-1, :] = vy[:, 1:, :]
    
    vz_zp = torch.zeros_like(vz)
    vz_zp[:, :, :-1] = vz[:, :, 1:]
    
    dvx = vx_xp - vx
    dvy = vy_yp - vy
    dvz = vz_zp - vz
    
    # Artificial viscosity pressure (only for compression: dv < 0)
    # FARGO3D: pres = CVNR^2 * rho * (dv)^2 for dv < 0, else 0
    pres_x = torch.where(dvx < 0, CVNR * CVNR * rho * dvx * dvx, torch.zeros_like(vx))
    pres_y = torch.where(dvy < 0, CVNR * CVNR * rho * dvy * dvy, torch.zeros_like(vy))
    pres_z = torch.where(dvz < 0, CVNR * CVNR * rho * dvz * dvz, torch.zeros_like(vz))
    pres_y[:, -1, :] = 0.0
    pres_z[:, :, -1] = 0.0
    
    # Store artificial viscosity pressures for substep2_b
    fluid.pres_x = pres_x
    fluid.pres_y = pres_y
    fluid.pres_z = pres_z


def substep2_b(fluid: 'Fluid', grid: 'Grid', dt: float):
    """
    Substep 2b: Apply artificial viscosity pressure gradient and copy velocities.
    
    Translated from substep2_b.c.
    
    FARGO3D applies the artificial viscosity pressure gradient to the
    temporary velocity fields, then copies them to the main velocity fields.
    
    The gradient formula (from substep2_b.c):
    v_temp[ll] += -2.0*dt*dxmed*(pres[ll]-pres[llm])/(rho[ll]*drho1+rho[llm]*drho2)
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
    """
    original_vx = fluid.vx.data
    original_vy = fluid.vy.data
    original_vz = fluid.vz.data
    original_vx_temp = fluid.vx_temp.data
    original_vy_temp = fluid.vy_temp.data
    original_vz_temp = fluid.vz_temp.data

    vx = original_vx
    vy = original_vy
    vz = original_vz
    vx_temp = original_vx_temp
    vy_temp = original_vy_temp
    vz_temp = original_vz_temp
    rho = fluid.density.data

    outputs_are_torch = HAS_TORCH and all(
        torch.is_tensor(arr)
        for arr in (original_vx, original_vy, original_vz, original_vx_temp, original_vy_temp, original_vz_temp)
    )
    
    # Ensure tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(vx_temp):
        vx_temp = torch.tensor(vx_temp, dtype=torch.float64)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float64)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float64)
    if not torch.is_tensor(rho):
        rho = torch.tensor(rho, dtype=torch.float64)
    
    device = vx.device
    dtype = vx.dtype
    
    # Get ghost cell counts
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0
    
    # Check if fields have ghost cells
    has_ghost = (rho.shape[1] > grid.ny) or (rho.shape[2] > grid.nz)
    
    # Extract active cells if needed
    if has_ghost:
        rho_a = rho[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        vx_temp_a = vx_temp[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        vy_temp_a = vy_temp[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        vz_temp_a = vz_temp[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
    else:
        rho_a = rho
        vx_temp_a = vx_temp
        vy_temp_a = vy_temp
        vz_temp_a = vz_temp
    
    # Get cell sizes for weighted average
    ymin = grid.ymin if hasattr(grid, 'ymin') else grid.ymed
    zmin = grid.zmin if hasattr(grid, 'zmin') else grid.zmed
    
    # Get artificial viscosity pressures from substep2_a
    pres_x = fluid.pres_x if hasattr(fluid, 'pres_x') else None
    pres_y = fluid.pres_y if hasattr(fluid, 'pres_y') else None
    pres_z = fluid.pres_z if hasattr(fluid, 'pres_z') else None

    # Apply X direction artificial viscosity (FARGO3D substep2_b.c lines 142-149)
    # vx_temp[ll] += -2*dt*dxmed*(pres_x[ll]-pres_x[llxm]) /
    #               (rho[ll]*dxrho1 + rho[llxm]*dxrho2) * Inv_zone_size_xmed(i,j,k)
    if pres_x is not None and torch.is_tensor(pres_x) and torch.any(pres_x != 0):
        if has_ghost:
            pres_x_a = pres_x[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        else:
            pres_x_a = pres_x

        pres_x_left = torch.roll(pres_x_a, 1, dims=0)
        rho_left = torch.roll(rho_a, 1, dims=0)

        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        if hasattr(grid, 'sxi'):
            sxi = grid.sxi
            if isinstance(sxi, np.ndarray):
                sxi_t = torch.tensor(sxi, device=device, dtype=dtype)
            else:
                sxi_t = sxi.to(device=device, dtype=dtype)
        else:
            sxi_t = torch.tensor(grid.dx, device=device, dtype=dtype)

        if sxi_t.ndim == 1:
            sxi_a = sxi_t[nghx:nghx + grid.nx].view(-1, 1, 1)
        elif sxi_t.ndim == 2:
            sxi_a = sxi_t[nghx:nghx + grid.nx, nghy:nghy + grid.ny].unsqueeze(-1)
        else:
            sxi_a = sxi_t[nghx:nghx + grid.nx, nghy:nghy + grid.ny, nghz:nghz + grid.nz]

        sxi_left = torch.roll(sxi_a, 1, dims=0)
        dxmed = 0.5 * (sxi_a + sxi_left)
        weight_x = rho_a * sxi_a + rho_left * sxi_left + 1e-30

        inv_diff_x = grid.inv_diff_xmed[nghx:nghx + grid.nx] if len(grid.inv_diff_xmed) > grid.nx else grid.inv_diff_xmed
        inv_diff_x_t = torch.tensor(inv_diff_x, device=device, dtype=dtype).view(-1, 1, 1)

        if grid.coordsys.name == "SPHERICAL":
            ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
            zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
            ymed_t = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            zmed_t = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
            sinz = torch.sin(zmed_t)
            sinz = torch.where(torch.abs(sinz) > 1e-30, sinz, torch.full_like(sinz, 1e-30))
            inv_zone_size_xmed = inv_diff_x_t / (ymed_t * sinz)
        elif grid.coordsys.name == "CYLINDRICAL":
            ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
            ymed_t = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            inv_zone_size_xmed = inv_diff_x_t / ymed_t
        else:
            inv_zone_size_xmed = inv_diff_x_t

        dp_x = pres_x_a - pres_x_left
        vx_temp_a -= 2.0 * dt * dxmed * dp_x / weight_x * inv_zone_size_xmed
    
    # Apply Y direction artificial viscosity (FARGO3D lines 167-179)
    # FARGO3D: dyrho1 = ymin(j+1)-ymin(j); dyrho2 = ymin(j)-ymin(j-1)
    # vy_temp[ll] += - 2.0*(pres_y[ll]-pres_y[llym])/(rho[ll]*dyrho1+rho[llym]*dyrho2)*dt
    if pres_y is not None and torch.is_tensor(pres_y) and torch.any(pres_y != 0):
        if has_ghost:
            ymin_t = torch.tensor(ymin, device=device, dtype=dtype)
            j_slice = slice(1, -1)
            k_slice = slice(1, -1)

            rho_cur = rho[:, j_slice, k_slice]
            rho_ym = rho[:, :-2, k_slice]
            pres_y_cur = pres_y[:, j_slice, k_slice]
            pres_y_ym = pres_y[:, :-2, k_slice]

            dy1 = (ymin_t[2:-1] - ymin_t[1:-2]).view(1, -1, 1)
            dy2 = (ymin_t[1:-2] - ymin_t[:-3]).view(1, -1, 1)
            weight_y = rho_cur * dy1 + rho_ym * dy2 + 1e-30
            vy_temp[:, j_slice, k_slice] -= 2.0 * dt * (pres_y_cur - pres_y_ym) / weight_y
        else:
            pres_y_left = torch.roll(pres_y, 1, dims=1)
            rho_left = torch.roll(rho_a, 1, dims=1)
            if len(ymin) > grid.ny + 1:
                dy1 = torch.tensor(ymin[nghy+1:nghy+grid.ny+1] - ymin[nghy:nghy+grid.ny],
                                  device=device, dtype=dtype).view(1, -1, 1)
                dy2 = torch.tensor(ymin[nghy:nghy+grid.ny] - ymin[nghy-1:nghy+grid.ny-1],
                                  device=device, dtype=dtype).view(1, -1, 1)
            else:
                dy1 = torch.ones(grid.ny, device=device, dtype=dtype).view(1, -1, 1)
                dy2 = dy1.clone()
            dp_y = pres_y - pres_y_left
            weight_y = rho_a * dy1 + rho_left * dy2 + 1e-30
            vy_temp_a -= 2.0 * dt * dp_y / weight_y
    
    # Apply Z direction artificial viscosity (FARGO3D lines 182-198)
    # FARGO3D SPHERICAL: vz_temp[ll] += -2.0*dzmed*(pres_z[ll]-pres_z[llzm])/(rho[ll]*dzrho1+rho[llzm]*dzrho2)*dt/(ymed(j)*(zmed(k)-zmed(k-1)))
    if pres_z is not None and torch.is_tensor(pres_z) and torch.any(pres_z != 0):
        zmed = grid.zmed
        if has_ghost:
            zmin_t = torch.tensor(zmin, device=device, dtype=dtype)
            zmed_t = torch.tensor(zmed, device=device, dtype=dtype)
            j_slice = slice(1, -1)
            k_slice = slice(1, -1)

            rho_cur = rho[:, j_slice, k_slice]
            rho_zm = rho[:, j_slice, :-2]
            pres_z_cur = pres_z[:, j_slice, k_slice]
            pres_z_zm = pres_z[:, j_slice, :-2]

            dzmed = (zmed_t[1:-1] - zmed_t[:-2]).view(1, 1, -1)
            dz1 = (zmin_t[2:-1] - zmin_t[1:-2]).view(1, 1, -1)
            dz2 = (zmin_t[1:-2] - zmin_t[:-3]).view(1, 1, -1)
            weight_z = rho_cur * dz1 + rho_zm * dz2 + 1e-30

            if grid.coordsys.name == "SPHERICAL":
                ymed_t = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
                ymed_cur = ymed_t[:, 1:-1, :]
                vz_temp[:, j_slice, k_slice] -= 2.0 * dzmed * dt * (pres_z_cur - pres_z_zm) / (
                    weight_z * ymed_cur * dzmed + 1e-30
                )
            else:
                vz_temp[:, j_slice, k_slice] -= 2.0 * dt * (pres_z_cur - pres_z_zm) / weight_z
        else:
            pres_z_left = torch.roll(pres_z, 1, dims=2)
            rho_left = torch.roll(rho_a, 1, dims=2)
            if len(zmed) > grid.nz:
                dzmed = torch.tensor(zmed[nghz:nghz+grid.nz] - zmed[nghz-1:nghz+grid.nz-1],
                                    device=device, dtype=dtype).view(1, 1, -1)
            else:
                dzmed = torch.ones(grid.nz, device=device, dtype=dtype).view(1, 1, -1)
            if len(zmin) > grid.nz + 1:
                dz1 = torch.tensor(zmin[nghz+1:nghz+grid.nz+1] - zmin[nghz:nghz+grid.nz],
                                  device=device, dtype=dtype).view(1, 1, -1)
                dz2 = torch.tensor(zmin[nghz:nghz+grid.nz] - zmin[nghz-1:nghz+grid.nz-1],
                                  device=device, dtype=dtype).view(1, 1, -1)
            else:
                dz1 = torch.ones(grid.nz, device=device, dtype=dtype).view(1, 1, -1)
                dz2 = dz1.clone()
            dp_z = pres_z - pres_z_left
            weight_z = rho_a * dz1 + rho_left * dz2 + 1e-30
            if grid.coordsys.name == "SPHERICAL":
                ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
                ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
                vz_temp_a -= 2.0 * dzmed * dt * dp_z / (weight_z * ymed_tensor * dzmed + 1e-30)
            else:
                vz_temp_a -= 2.0 * dt * dp_z / weight_z
    
    # Copy temporary velocities to main velocities
    # FARGO3D: After artificial viscosity, copy v_temp to v
    if HAS_TORCH and isinstance(vx, torch.Tensor):
        if has_ghost:
            vx[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_temp_a
            vy[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vy_temp_a
            vz[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vz_temp_a
        else:
            vx.copy_(vx_temp_a)
            vy.copy_(vy_temp_a)
            vz.copy_(vz_temp_a)
    else:
        if has_ghost:
            vx[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vx_temp_a
            vy[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vy_temp_a
            vz[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz] = vz_temp_a
        else:
            vx[:] = vx_temp_a
            vy[:] = vy_temp_a
            vz[:] = vz_temp_a

    if not outputs_are_torch:
        np.copyto(original_vx_temp, vx_temp.detach().cpu().numpy())
        np.copyto(original_vy_temp, vy_temp.detach().cpu().numpy())
        np.copyto(original_vz_temp, vz_temp.detach().cpu().numpy())
        np.copyto(original_vx, vx.detach().cpu().numpy())
        np.copyto(original_vy, vy.detach().cpu().numpy())
        np.copyto(original_vz, vz.detach().cpu().numpy())


def substep3(fluid: 'Fluid', grid: 'Grid', dt: float, gamma: float):
    """
    Substep 3: Update energy for adiabatic simulations.
    
    Translated from substep3.c.
    
    The energy equation is:
    dE/dt = -P * div(v) + (viscous heating terms)
    
    For isothermal simulations, this step is skipped.
    
    Args:
        fluid: Fluid object
        grid: Grid object
        dt: Time step
        gamma: Adiabatic index
    """
    if fluid.energy is None:
        return
    
    # FARGO3D substep3.c uses the temporary velocities produced by SubStep1/2,
    # not the main primitive velocities.
    vx = fluid.vx_temp.data
    vy = fluid.vy_temp.data
    vz = fluid.vz_temp.data
    energy = fluid.energy.data

    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float64)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float64)
    if not torch.is_tensor(energy):
        energy = torch.tensor(energy, dtype=torch.float64)
    
    if torch.is_tensor(energy):
        device = energy.device
        dtype = energy.dtype

        from .transport_optimized import _get_cached_geometry

        geom = _get_cached_geometry(grid, device, dtype)
        surf_x = geom['surf_x']
        surf_y = geom['surf_y']
        surf_z = geom['surf_z']
        vol = geom['cell_volume']

        nx_tot, ny_tot, nz_tot = energy.shape
        size_x = nx_tot - 1 if getattr(grid, 'nghx', 0) > 0 else nx_tot
        size_y = ny_tot - 1
        size_z = nz_tot - 1

        e_view = energy[:size_x, :size_y, :size_z]
        vx_view = vx[:size_x, :size_y, :size_z]
        vy_view = vy[:size_x, :size_y, :size_z]
        vz_view = vz[:size_x, :size_y, :size_z]

        if getattr(grid, 'nghx', 0) > 0:
            vx_xp = vx[1:size_x + 1, :size_y, :size_z]
        else:
            vx_xp = torch.roll(vx, -1, dims=0)[:size_x, :size_y, :size_z]

        vy_yp = vy[:size_x, 1:size_y + 1, :size_z]
        vz_zp = vz[:size_x, :size_y, 1:size_z + 1]

        surf_x_view = surf_x[:size_x, :size_y, :size_z]
        surf_y_view = surf_y[:size_x, :size_y, :size_z]
        surf_y_yp = surf_y[:size_x, 1:size_y + 1, :size_z]
        surf_z_view = surf_z[:size_x, :size_y, :size_z]
        surf_z_zp = surf_z[:size_x, :size_y, 1:size_z + 1]
        inv_vol = 1.0 / (vol[:size_x, :size_y, :size_z] + 1e-30)

        div_v = (vx_xp - vx_view) * surf_x_view
        div_v += vy_yp * surf_y_yp - vy_view * surf_y_view
        div_v += vz_zp * surf_z_zp - vz_view * surf_z_view

        term = 0.5 * dt * (gamma - 1.0) * div_v * inv_vol
        e_view *= (1.0 - term) / (1.0 + term + 1e-30)
        e_view.clamp_(min=1e-30)
    else:
        vol = np.asarray(grid.volume, dtype=np.float64)
        surf_x = (
            np.asarray(grid.sxj, dtype=np.float64).reshape(1, -1, 1)
            * np.asarray(grid.sxk, dtype=np.float64).reshape(1, 1, -1)
        )
        surf_x = np.broadcast_to(surf_x, energy.shape)
        surf_y = (
            np.asarray(grid.sxi, dtype=np.float64).reshape(-1, 1, 1)
            * np.asarray(grid.syj, dtype=np.float64).reshape(1, -1, 1)
            * np.asarray(grid.syk, dtype=np.float64).reshape(1, 1, -1)
        )
        surf_z = (
            np.asarray(grid.sxi, dtype=np.float64).reshape(-1, 1, 1)
            * np.asarray(grid.szj, dtype=np.float64).reshape(1, -1, 1)
            * np.asarray(grid.szk, dtype=np.float64).reshape(1, 1, -1)
        )

        nx_tot, ny_tot, nz_tot = energy.shape
        size_x = nx_tot - 1 if getattr(grid, 'nghx', 0) > 0 else nx_tot
        size_y = ny_tot - 1
        size_z = nz_tot - 1

        if getattr(grid, 'nghx', 0) > 0:
            vx_xp = vx[1:size_x + 1, :size_y, :size_z]
        else:
            vx_xp = np.roll(vx, -1, axis=0)[:size_x, :size_y, :size_z]

        div_v = (vx_xp - vx[:size_x, :size_y, :size_z]) * surf_x[:size_x, :size_y, :size_z]
        div_v += (
            vy[:size_x, 1:size_y + 1, :size_z] * surf_y[:size_x, 1:size_y + 1, :size_z]
            - vy[:size_x, :size_y, :size_z] * surf_y[:size_x, :size_y, :size_z]
        )
        div_v += (
            vz[:size_x, :size_y, 1:size_z + 1] * surf_z[:size_x, :size_y, 1:size_z + 1]
            - vz[:size_x, :size_y, :size_z] * surf_z[:size_x, :size_y, :size_z]
        )

        term = 0.5 * dt * (gamma - 1.0) * div_v / (vol[:size_x, :size_y, :size_z] + 1e-30)
        energy[:size_x, :size_y, :size_z] *= (1.0 - term) / (1.0 + term + 1e-30)
        np.maximum(energy[:size_x, :size_y, :size_z], 1e-30, out=energy[:size_x, :size_y, :size_z])


def compute_momentum_x(density, vx):
    """
    Compute X momentum (rho * vx) using GPU.
    """
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float64)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float64)
    
    return density * vx


def divide_by_rho(momentum, density, velocity):
    """
    Divide momentum by density to get velocity using GPU.
    """
    if not torch.is_tensor(momentum):
        momentum = torch.tensor(momentum, dtype=torch.float64)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float64)
    if not torch.is_tensor(velocity):
        velocity = torch.tensor(velocity, dtype=torch.float64)
    
    velocity.copy_(momentum / (density + 1e-30))
