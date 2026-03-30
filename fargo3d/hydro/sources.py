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

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid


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
        self.isothermal = params.get('ISOTHERMAL', True)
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

        # Substep 2: Velocity update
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
            import torch
            if torch.is_tensor(fluid.density.data):
                device = fluid.density.data.device
                dtype = fluid.density.data.dtype
                nghy = self.grid.nghy if hasattr(self.grid, 'nghy') else 0
                ymed_active = self.grid.ymed[nghy:nghy + self.grid.ny] if len(self.grid.ymed) > self.grid.ny else self.grid.ymed
                r = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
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
        Substep 2: Update velocities.
        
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
):
    """
    Compute X momentum source terms.

    Translated from substep1_x.c.

    FARGO3D applies ONLY the pressure gradient in SubStep1_x.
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
    """
    if HAS_TORCH and isinstance(vx, torch.Tensor):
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
        else:
            density_active = density
            vx_active = vx
            vx_temp_active = vx_temp
            pressure_active = pressure
        
        # Convert density to tensor if needed
        if not torch.is_tensor(density_active):
            density_active = torch.tensor(density_active, device=device, dtype=dtype)

        nghx = grid.nghx if hasattr(grid, 'nghx') else 0
        nghy = grid.nghy if hasattr(grid, 'nghy') else 0
        nghz = grid.nghz if hasattr(grid, 'nghz') else 0

        ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
        zmed_active = grid.zmed[nghz:nghz + grid.nz] if len(grid.zmed) > grid.nz else grid.zmed
        dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx

        # Compute zone size in X (depends on coordinate system)
        # FARGO3D uses Inv_zone_size_xmed which accounts for geometry
        if grid.coordsys.name == "SPHERICAL":
            # zone_size_x = dx * r * sin(theta)
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
            dx_3d = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
            dx_3d = dx_3d * ymed_tensor * torch.sin(zmed_tensor)

        elif grid.coordsys.name == "CYLINDRICAL":
            # zone_size_x = dx * r
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            dx_3d = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
            dx_3d = dx_3d * ymed_tensor

        else:
            # Cartesian: zone_size_x = dx
            dx_3d = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)

        # FARGO3D substep1_x.c line 116:
        # vx_temp[ll] -= dtOVERrhom*(p[ll]-p[llxm])*Inv_zone_size_xmed(i,j,k);
        # This is: dvx/dt = -(1/rho_avg) * (P[i] - P[i-1]) / dx
        # ONLY pressure gradient - NO centrifugal terms!
        if pressure_active is not None:
            if not torch.is_tensor(pressure_active):
                pressure_active = torch.tensor(pressure_active, device=device, dtype=dtype)
            
            # Pressure at left interface (i-1)
            p_left = torch.roll(pressure_active, 1, dims=0)
            dp_dx = (pressure_active - p_left) / dx_3d
            
            # Density average: FARGO3D uses area-weighted average
            # dtOVERrhom = 2.*dt/( rho[ll]*Sxi(i) + rho[llxm]*Sxi(ixm) )*dxmed
            # For uniform dx, this simplifies to: dt / (0.5*(rho[i] + rho[i-1]))
            rho_left = torch.roll(density_active, 1, dims=0)
            rho_avg = 0.5 * (density_active + rho_left) + 1e-30
            
            # Apply pressure gradient: vx_temp -= dt * dp/dx / rho_avg
            if has_ghost:
                vx_temp_active -= dt * dp_dx / rho_avg
            else:
                vx_temp -= dt * dp_dx / rho_avg
    else:
        # CPU fallback - just copy vx to vx_temp (pressure gradient optional)
        vx_temp[:] = vx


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
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float32)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)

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
        dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)

        # FARGO3D: vphi = .25*(vx_half[ll] + vx_half[llxp] + vx_half[llym] + vx_half[llxp-pitch])
        # We approximate vx_half by averaging vx
        vx_xp = torch.roll(vx_a, -1, dims=0)   # vx[i+1, j, k] (llxp)
        vx_ym = torch.roll(vx_a, 1, dims=1)    # vx[i, j-1, k] (llym)
        vx_xpym = torch.roll(vx_a, (-1, 1), dims=(0, 1))  # vx[i+1, j-1, k] (llxp-pitch)
        
        vphi = 0.25 * (vx_a + vx_xp + vx_ym + vx_xpym)
        vphi = vphi + ymed_tensor * omega_frame  # Add frame rotation
        
        # FARGO3D: vy_temp[ll] += vphi*vphi/ymin(j)*dt
        vy_temp_a += dt * vphi * vphi / ymed_tensor

        # Pressure gradient (FARGO3D line 150)
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=1)
            dp_dy = (pressure_a - p_left) / dy_3d
            rho_left = torch.roll(density_a, 1, dims=1)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vy_temp_a -= dt * dp_dy / rho_avg

        # Gravity/potential (FARGO3D lines 242-244)
        if potential_a is not None:
            pot_left = torch.roll(potential_a, 1, dims=1)
            vy_temp_a -= dt * (potential_a - pot_left) / dy_3d

    elif grid.coordsys.name == "SPHERICAL":
        # FARGO3D substep1_y.c lines 213-240 (SPHERICAL)
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        ymin_tensor = torch.tensor(ymin_active, device=device, dtype=dtype).view(1, -1, 1)
        dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)

        # FARGO3D lines 214-217: 4-cell average for vphi
        # vphi = .25*(vx_half[ll] + vx_half[llxp] + vx_half[llym] + vx_half[llxp-pitch])
        vx_xp = torch.roll(vx_a, -1, dims=0)
        vx_ym = torch.roll(vx_a, 1, dims=1)
        vx_xpym = torch.roll(vx_a, (-1, 1), dims=(0, 1))
        vphi = 0.25 * (vx_a + vx_xp + vx_ym + vx_xpym)
        # Add frame rotation: vphi += ymin(j)*sin(zmed(k))*OMEGAFRAME
        # Note: FARGO3D uses ymin(j) but we need to match tensor sizes
        # Use ymed (cell center) which matches our 3D field size
        vphi = vphi + ymed_tensor * torch.sin(zmed_tensor) * omega_frame
        
        # FARGO3D line 216: vzz = .25*(vz_half[ll] + vz_half[llzp] + vz_half[llym] + vz_half[llzp-pitch])
        vz_zp = torch.roll(vz_a, -1, dims=2)
        vz_ym = torch.roll(vz_a, 1, dims=1)
        vz_zpym = torch.roll(vz_a, (-1, 1), dims=(2, 1))
        vzz = 0.25 * (vz_a + vz_zp + vz_ym + vz_zpym)
        
        # FARGO3D line 217: vy_temp[ll] += (vphi*vphi + vzz*vzz)/ymin(j)*dt
        # Use ymed for consistency with tensor sizes
        vy_temp_a += dt * (vphi * vphi + vzz * vzz) / ymed_tensor

        # Pressure gradient (FARGO3D line 150)
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=1)
            dp_dy = (pressure_a - p_left) / dy_3d
            rho_left = torch.roll(density_a, 1, dims=1)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vy_temp_a -= dt * dp_dy / rho_avg

        # Gravity/potential (FARGO3D lines 242-244)
        if potential_a is not None:
            pot_left = torch.roll(potential_a, 1, dims=1)
            vy_temp_a -= dt * (potential_a - pot_left) / dy_3d

    else:
        # CARTESIAN - just pressure gradient and potential
        dy_3d = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
        
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=1)
            dp_dy = (pressure_a - p_left) / dy_3d
            rho_left = torch.roll(density_a, 1, dims=1)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vy_temp_a -= dt * dp_dy / rho_avg

        if potential_a is not None:
            pot_left = torch.roll(potential_a, 1, dims=1)
            vy_temp_a -= dt * (potential_a - pot_left) / dy_3d
    
    # Copy active results back to full field if needed
    if has_ghost:
        _put_back_active_cells(vy_temp, vy_temp_a, grid, slices)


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
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float32)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    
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
        # FARGO3D substep1_z.c lines 175-210 (SPHERICAL)
        ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
        zmed_tensor = torch.tensor(zmed_active, device=device, dtype=dtype).view(1, 1, -1)
        dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)

        # FARGO3D line 176: vphi = .25*(vx_half[ll] + vx_half[llxp] + vx_half[llzm] + vx_half[llxp-stride])
        # Note: stride = pitch*ysize in FARGO3D, which corresponds to nz in our layout
        vx_xp = torch.roll(vx_a, -1, dims=0)    # vx[i+1, j, k] (llxp)
        vx_zm = torch.roll(vx_a, 1, dims=2)     # vx[i, j, k-1] (llzm)
        vx_xpzm = torch.roll(vx_a, (-1, 1), dims=(0, 2))  # vx[i+1, j, k-1] (llxp-stride)
        vphi = 0.25 * (vx_a + vx_xp + vx_zm + vx_xpzm)
        
        # FARGO3D line 177: vphi += ymed(j)*sin(zmin(k))*OMEGAFRAME
        # Use zmed for consistent tensor sizes (matches the 3D field dimensions)
        vphi = vphi + ymed_tensor * torch.sin(zmed_tensor) * omega_frame

        # FARGO3D line 179: vz_temp[ll] -= dtOVERrhom*(p[ll]-p[llzm])/(ymed(j)*(zmed(k)-zmed(k-1)))
        # Pressure gradient
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=2)
            dp_dz = (pressure_a - p_left) / (ymed_tensor * dz_3d)
            rho_left = torch.roll(density_a, 1, dims=2)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vz_temp_a -= dt * dp_dz / rho_avg

        # FARGO3D line 181: vz_temp[ll] += vphi*vphi*cos(zmin(k))/(sin(zmin(k))*ymed(j))*dt
        # This is the geometric source term from centrifugal force in theta-direction
        sin_zmed = torch.sin(zmed_tensor)
        cos_zmed = torch.cos(zmed_tensor)
        # Avoid division by zero near poles
        sin_zmed_safe = torch.where(torch.abs(sin_zmed) > 1e-10, sin_zmed, torch.ones_like(sin_zmed) * 1e-10)
        geometric = vphi * vphi * cos_zmed / (sin_zmed_safe * ymed_tensor)
        vz_temp_a += dt * geometric

        # Gravity/potential (FARGO3D lines 183-185)
        if potential_a is not None:
            if not torch.is_tensor(potential_a):
                potential_a = torch.tensor(potential_a, device=device, dtype=dtype)
            pot_left = torch.roll(potential_a, 1, dims=2)
            vz_temp_a -= dt * (potential_a - pot_left) / (ymed_tensor * dz_3d)

    elif grid.coordsys.name == "CYLINDRICAL":
        # FARGO3D substep1_z.c lines 149-173 (CYLINDRICAL)
        dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Pressure gradient
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=2)
            dp_dz = (pressure_a - p_left) / dz_3d
            rho_left = torch.roll(density_a, 1, dims=2)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vz_temp_a -= dt * dp_dz / rho_avg

        # Gravity/potential
        if potential_a is not None:
            pot_left = torch.roll(potential_a, 1, dims=2)
            vz_temp_a -= dt * (potential_a - pot_left) / dz_3d

    else:
        # CARTESIAN
        dz_3d = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)
        
        # Pressure gradient (FARGO3D lines 126-127)
        if pressure_a is not None:
            if not torch.is_tensor(pressure_a):
                pressure_a = torch.tensor(pressure_a, device=device, dtype=dtype)
            p_left = torch.roll(pressure_a, 1, dims=2)
            dp_dz = (pressure_a - p_left) / dz_3d
            rho_left = torch.roll(density_a, 1, dims=2)
            rho_avg = 0.5 * (density_a + rho_left) + 1e-30
            vz_temp_a -= dt * dp_dz / rho_avg

        # Gravity/potential (FARGO3D lines 129-131)
        if potential_a is not None:
            pot_left = torch.roll(potential_a, 1, dims=2)
            vz_temp_a -= dt * (potential_a - pot_left) / dz_3d
    
    # Copy active results back to full field if needed
    if has_ghost:
        _put_back_active_cells(vz_temp, vz_temp_a, grid, slices)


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
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(rho):
        rho = torch.tensor(rho, dtype=torch.float32)
    
    device = vx.device
    dtype = vx.dtype
    
    # CVNR is the Courant number for artificial viscosity (from define.h)
    # FARGO3D: CVNR = 1.41
    CVNR = 1.41
    
    # Compute velocity differences (for compression detection)
    # FARGO3D substep2_a.c lines 124-159:
    # dvx = vx[llxp]-vx[ll]
    # if (dvx < 0.0) pres_x[ll] = CVNR*CVNR*rho[ll]*dvx*dvx
    # else pres_x[ll] = 0.0
    
    vx_xp = torch.roll(vx, -1, dims=0)  # vx[llxp]
    vy_yp = torch.roll(vy, -1, dims=1)  # vy[llyp]
    vz_zp = torch.roll(vz, -1, dims=2)  # vz[llzp]
    
    dvx = vx_xp - vx
    dvy = vy_yp - vy
    dvz = vz_zp - vz
    
    # Artificial viscosity pressure (only for compression: dv < 0)
    # FARGO3D: pres = CVNR^2 * rho * (dv)^2 for dv < 0, else 0
    pres_x = torch.where(dvx < 0, CVNR * CVNR * rho * dvx * dvx, torch.zeros_like(vx))
    pres_y = torch.where(dvy < 0, CVNR * CVNR * rho * dvy * dvy, torch.zeros_like(vy))
    pres_z = torch.where(dvz < 0, CVNR * CVNR * rho * dvz * dvz, torch.zeros_like(vz))
    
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
    vx = fluid.vx.data
    vy = fluid.vy.data
    vz = fluid.vz.data
    vx_temp = fluid.vx_temp.data
    vy_temp = fluid.vy_temp.data
    vz_temp = fluid.vz_temp.data
    rho = fluid.density.data
    
    # Ensure tensors
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(vx_temp):
        vx_temp = torch.tensor(vx_temp, dtype=torch.float32)
    if not torch.is_tensor(vy_temp):
        vy_temp = torch.tensor(vy_temp, dtype=torch.float32)
    if not torch.is_tensor(vz_temp):
        vz_temp = torch.tensor(vz_temp, dtype=torch.float32)
    if not torch.is_tensor(rho):
        rho = torch.tensor(rho, dtype=torch.float32)
    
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
    
    # Apply Y direction artificial viscosity (FARGO3D lines 167-179)
    # FARGO3D: dyrho1 = ymin(j+1)-ymin(j); dyrho2 = ymin(j)-ymin(j-1)
    # vy_temp[ll] += - 2.0*(pres_y[ll]-pres_y[llym])/(rho[ll]*dyrho1+rho[llym]*dyrho2)*dt
    if pres_y is not None and torch.is_tensor(pres_y) and torch.any(pres_y != 0):
        # Extract active cells from pres_y if needed
        if has_ghost:
            pres_y_a = pres_y[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        else:
            pres_y_a = pres_y
        
        pres_y_left = torch.roll(pres_y_a, 1, dims=1)
        rho_left = torch.roll(rho_a, 1, dims=1)
        
        # Get dy for weighted average
        if len(ymin) > grid.ny + 1:
            dy1 = torch.tensor(ymin[nghy+1:nghy+grid.ny+1] - ymin[nghy:nghy+grid.ny], 
                              device=device, dtype=dtype).view(1, -1, 1)
            dy2 = torch.tensor(ymin[nghy:nghy+grid.ny] - ymin[nghy-1:nghy+grid.ny-1], 
                              device=device, dtype=dtype).view(1, -1, 1)
        else:
            dy1 = torch.ones(grid.ny, device=device, dtype=dtype).view(1, -1, 1)
            dy2 = dy1.clone()
        
        dp_y = pres_y_a - pres_y_left
        weight_y = rho_a * dy1 + rho_left * dy2 + 1e-30
        vy_temp_a -= 2.0 * dt * dp_y / weight_y
    
    # Apply Z direction artificial viscosity (FARGO3D lines 182-198)
    # FARGO3D SPHERICAL: vz_temp[ll] += -2.0*dzmed*(pres_z[ll]-pres_z[llzm])/(rho[ll]*dzrho1+rho[llzm]*dzrho2)*dt/(ymed(j)*(zmed(k)-zmed(k-1)))
    if pres_z is not None and torch.is_tensor(pres_z) and torch.any(pres_z != 0):
        # Extract active cells from pres_z if needed
        if has_ghost:
            pres_z_a = pres_z[:, nghy:nghy + grid.ny, nghz:nghz + grid.nz]
        else:
            pres_z_a = pres_z
        
        pres_z_left = torch.roll(pres_z_a, 1, dims=2)
        rho_left = torch.roll(rho_a, 1, dims=2)
        
        # Get dz for weighted average
        zmed = grid.zmed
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
        
        dp_z = pres_z_a - pres_z_left
        weight_z = rho_a * dz1 + rho_left * dz2 + 1e-30
        
        if grid.coordsys.name == "SPHERICAL":
            ymed_active = grid.ymed[nghy:nghy + grid.ny] if len(grid.ymed) > grid.ny else grid.ymed
            ymed_tensor = torch.tensor(ymed_active, device=device, dtype=dtype).view(1, -1, 1)
            # In spherical: divide by ymed(j)*(zmed(k)-zmed(k-1)) = ymed*dzmed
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
    
    # Get fields
    density = fluid.density.data
    vx = fluid.vx.data
    vy = fluid.vy.data
    vz = fluid.vz.data
    energy = fluid.energy.data
    
    # Ensure all inputs are torch tensors
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    if not torch.is_tensor(vy):
        vy = torch.tensor(vy, dtype=torch.float32)
    if not torch.is_tensor(vz):
        vz = torch.tensor(vz, dtype=torch.float32)
    if not torch.is_tensor(energy):
        energy = torch.tensor(energy, dtype=torch.float32)
    
    device = density.device
    dtype = density.dtype

    # Get ghost cell counts
    nghx = grid.nghx if hasattr(grid, 'nghx') else 0
    nghy = grid.nghy if hasattr(grid, 'nghy') else 0
    nghz = grid.nghz if hasattr(grid, 'nghz') else 0

    # Get cell sizes for active cells only
    dx_active = grid.dx[nghx:nghx + grid.nx] if len(grid.dx) > grid.nx else grid.dx
    dy_active = grid.dy[nghy:nghy + grid.ny] if len(grid.dy) > grid.ny else grid.dy
    dz_active = grid.dz[nghz:nghz + grid.nz] if len(grid.dz) > grid.nz else grid.dz

    dx = torch.tensor(dx_active, device=device, dtype=dtype).view(-1, 1, 1)
    dy = torch.tensor(dy_active, device=device, dtype=dtype).view(1, -1, 1)
    dz = torch.tensor(dz_active, device=device, dtype=dtype).view(1, 1, -1)

    # Compute divergence of velocity: div(v) = dvx/dx + dvy/dy + dvz/dz
    # Using central differences
    dvx_dx = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2.0 * dx)
    dvy_dy = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2.0 * dy)
    dvz_dz = (torch.roll(vz, -1, dims=2) - torch.roll(vz, 1, dims=2)) / (2.0 * dz)
    
    div_v = dvx_dx + dvy_dy + dvz_dz
    
    # Compute pressure from energy: P = (gamma - 1) * E
    pressure = (gamma - 1.0) * energy
    
    # Energy update: dE/dt = -P * div(v)
    # E_new = E - dt * P * div(v)
    energy -= dt * pressure * div_v
    
    # Ensure energy stays positive
    energy.clamp_(min=1e-30)


def compute_momentum_x(density, vx):
    """
    Compute X momentum (rho * vx) using GPU.
    """
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(vx):
        vx = torch.tensor(vx, dtype=torch.float32)
    
    return density * vx


def divide_by_rho(momentum, density, velocity):
    """
    Divide momentum by density to get velocity using GPU.
    """
    if not torch.is_tensor(momentum):
        momentum = torch.tensor(momentum, dtype=torch.float32)
    if not torch.is_tensor(density):
        density = torch.tensor(density, dtype=torch.float32)
    if not torch.is_tensor(velocity):
        velocity = torch.tensor(velocity, dtype=torch.float32)
    
    velocity.copy_(momentum / (density + 1e-30))