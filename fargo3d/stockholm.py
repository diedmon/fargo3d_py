"""
Stockholm damping module for FARGO3D Python.

Translated from: stockholm.c, init_stockholm.c

The Stockholm damping is a boundary condition that prevents wave
reflection at the edges of the computational domain. It works by
damping the solution toward a reference state in damping zones.

Key features:
- Parabolic ramp function for smooth transition
- Configurable damping zones at inner and outer boundaries
- Can handle radial and vertical damping zones
- Preserves initial disk structure as reference state

Reference: de Val-Borro et al. (2006)
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from numba import jit, prange
import os

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class StockholmDamping:
    """
    Stockholm damping boundary condition.

    Translated from stockholm.c and init_stockholm.c.

    This class implements wave-killing boundary conditions that
    damp perturbations near the domain edges to prevent reflections.

    Attributes:
        grid: Grid object
        params: Simulation parameters
        density0: Reference density (2D Y-Z slice copied from the initial state)
        vx0: Reference X velocity
        vy0: Reference Y velocity
        vz0: Reference Z velocity
        energy0: Reference energy
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize Stockholm damping.

        Args:
            grid: Grid object
            params: Simulation parameters (dict or Parameters object)
        """
        self.grid = grid
        self.params = params

        # Helper to extract value from params (handles both dict and Parameters object)
        def get_param(name, default):
            val = params.get(name, default)
            # Handle ParamDefinition objects
            if hasattr(val, 'value'):
                return val.value
            return val

        # Default values must match FARGO3D std/stdpar.par.
        self.damping_zone = get_param('DAMPINGZONE', 1.15)
        self.tau_damp = get_param('TAUDAMP', 0.3)
        self.killing_bc_colatitude = get_param('KILLINGBCCOLATITUDE', -0.2)

        # Frame rotation
        self.omega_frame = get_param('OMEGAFRAME', 0.0)
        self.omega_frame0 = get_param('OMEGAFRAME0', 0.0)

        # Physical constants
        self.g = get_param('G', 1.0)
        self.mstar = get_param('MSTAR', 1.0)
        self.r0 = get_param('R0', 1.0)

        # Grid bounds
        self.ymin = get_param('YMIN', grid.ymin if hasattr(grid, 'ymin') else grid.ymed[0])
        self.ymax = get_param('YMAX', grid.ymax if hasattr(grid, 'ymax') else grid.ymed[-1])
        self.zmin = get_param('ZMIN', grid.zmin if hasattr(grid, 'zmin') else grid.zmed[0])
        self.zmax = get_param('ZMAX', grid.zmax if hasattr(grid, 'zmax') else grid.zmed[-1])

        # Periodic in Z?
        self.periodic_z = get_param('PERIODICZ', False)

        # FARGO3D stores the full Y-Z plane, including ghost cells.
        ny = grid.ny + 2 * grid.nghy
        nz = grid.nz + 2 * grid.nghz

        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.density0 = torch.zeros((ny, nz), device=device, dtype=torch.float64)
            self.vx0 = torch.zeros((ny, nz), device=device, dtype=torch.float64)
            self.vy0 = torch.zeros((ny, nz), device=device, dtype=torch.float64)
            self.vz0 = torch.zeros((ny, nz), device=device, dtype=torch.float64)
            self.energy0 = torch.zeros((ny, nz), device=device, dtype=torch.float64) if params.get('ADIABATIC', False) else None
        else:
            self.density0 = np.zeros((ny, nz), dtype=np.float64)
            self.vx0 = np.zeros((ny, nz), dtype=np.float64)
            self.vy0 = np.zeros((ny, nz), dtype=np.float64)
            self.vz0 = np.zeros((ny, nz), dtype=np.float64)
            self.energy0 = np.zeros((ny, nz), dtype=np.float64) if params.get('ADIABATIC', False) else None

        # Compute damping zone boundaries
        self._compute_damping_zones()

    def _compute_damping_zones(self):
        """Compute damping-zone limits exactly as in FARGO3D's stockholm.c."""
        y_min = self.ymin
        y_max = self.ymax
        z_min = self.zmin
        z_max = self.zmax

        self.Y_inf = y_min * (self.damping_zone ** (2.0 / 3.0))
        self.Y_sup = y_max * (self.damping_zone ** (-2.0 / 3.0))

        # Vertical damping zones
        coord_sys = self.grid.coordsys.name

        if coord_sys == "CARTESIAN":
            # FARGO3D: Push Z_inf & Z_sup out of the mesh
            self.Z_inf = z_min - (z_max - z_min)
            self.Z_sup = z_max + (z_max - z_min)
        elif coord_sys == "CYLINDRICAL":
            # FARGO3D: 10% of vertical extent for damping
            self.Z_inf = z_min + (z_max - z_min) * 0.1
            self.Z_sup = z_max - (z_max - z_min) * 0.1
            if self.periodic_z:
                # Push Z_inf & Z_sup out of mesh if periodic in Z
                self.Z_inf = z_min - self.r0
                self.Z_sup = z_max + self.r0
        elif coord_sys == "SPHERICAL":
            # FARGO3D: Colatitude damping for spherical coordinates
            # Z is colatitude (theta), damping near the poles
            # Note: kbcol is used as (1.0 - kbcol), so kbcol=0.1 means damping in 90% of domain
            import math
            self.Z_inf = math.pi / 2.0 - (math.pi / 2.0 - z_min) * (1.0 - self.killing_bc_colatitude)
            self.Z_sup = math.pi / 2.0 + (math.pi / 2.0 - z_min) * (1.0 - self.killing_bc_colatitude)

    def initialize(self, fluid: 'Fluid'):
        """
        Initialize the Y-Z reference slice exactly as in init_stockholm.c.

        Args:
            fluid: Fluid object
        """
        self._match_reference_backend(fluid)

        # FARGO3D copies a single Y-Z plane after primitive ghost filling.
        # With no X ghosts this is i=0; with X ghosts enabled the first plane is
        # still the reference plane used by the C code.
        yz_slice = (0, slice(None), slice(None))

        if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
            self.density0.copy_(fluid.density.data[yz_slice])
            self.vx0.copy_(fluid.vx.data[yz_slice])
            self.vy0.copy_(fluid.vy.data[yz_slice])
            self.vz0.copy_(fluid.vz.data[yz_slice])
            if self.energy0 is not None and fluid.energy is not None:
                self.energy0.copy_(fluid.energy.data[yz_slice])
        else:
            self.density0[...] = fluid.density.data[yz_slice]
            self.vx0[...] = fluid.vx.data[yz_slice]
            self.vy0[...] = fluid.vy.data[yz_slice]
            self.vz0[...] = fluid.vz.data[yz_slice]
            if self.energy0 is not None and fluid.energy is not None:
                self.energy0[...] = fluid.energy.data[yz_slice]

    def _match_reference_backend(self, fluid: 'Fluid'):
        """Keep the reference-state arrays on the same backend as the fluid."""
        if not HAS_TORCH:
            return

        is_torch = isinstance(fluid.density.data, torch.Tensor)
        if is_torch and not isinstance(self.density0, torch.Tensor):
            device = fluid.density.data.device
            dtype = fluid.density.data.dtype
            self.density0 = torch.as_tensor(self.density0, device=device, dtype=dtype)
            self.vx0 = torch.as_tensor(self.vx0, device=device, dtype=dtype)
            self.vy0 = torch.as_tensor(self.vy0, device=device, dtype=dtype)
            self.vz0 = torch.as_tensor(self.vz0, device=device, dtype=dtype)
            if self.energy0 is not None:
                self.energy0 = torch.as_tensor(self.energy0, device=device, dtype=dtype)
        elif (not is_torch) and isinstance(self.density0, torch.Tensor):
            self.density0 = self.density0.detach().cpu().numpy()
            self.vx0 = self.vx0.detach().cpu().numpy()
            self.vy0 = self.vy0.detach().cpu().numpy()
            self.vz0 = self.vz0.detach().cpu().numpy()
            if self.energy0 is not None:
                self.energy0 = self.energy0.detach().cpu().numpy()

    def apply(self, fluid: 'Fluid', dt: float):
        """
        Apply Stockholm damping to fluid.

        Translated from stockholm.c - StockholmBoundary function.

        Args:
            fluid: Fluid object (modified in place)
            dt: Time step
        """
        if HAS_TORCH and isinstance(fluid.density.data, torch.Tensor):
            self._apply_torch(fluid, dt)
        else:
            self._apply_numpy(fluid, dt)

    def _apply_numpy(self, fluid: 'Fluid', dt: float):
        """NumPy implementation of Stockholm damping."""
        rho = fluid.density.data
        vx = fluid.vx.data
        vy = fluid.vy.data
        vz = fluid.vz.data
        energy = fluid.energy.data if fluid.energy is not None else None
        # Field shape (includes ghosts on both sides)
        nx, ny, nz = rho.shape

        ymed = self.grid.ymed
        zmed = self.grid.zmed
        zmin = self.grid.zmin[:-1]

        for i in range(nx):
            for j in range(ny):
                r = ymed[j]
                rampy = 0.0
                if self.Y_sup < self.ymax and r > self.Y_sup:
                    rampy = ((r - self.Y_sup) / (self.ymax - self.Y_sup)) ** 2
                if self.Y_inf > self.ymin and r < self.Y_inf:
                    rampy = ((self.Y_inf - r) / (self.Y_inf - self.ymin)) ** 2

                tau = self.tau_damp * np.sqrt(r ** 3 / (self.g * self.mstar))

                for k in range(nz):
                    z = zmed[k]
                    rampz = 0.0
                    rampzz = 0.0
                    if not self.periodic_z:
                        if self.Z_sup < self.zmax and z > self.Z_sup:
                            rampz = ((z - self.Z_sup) / (self.zmax - self.Z_sup)) ** 2
                        if self.Z_inf > self.zmin and z < self.Z_inf:
                            rampz = ((self.Z_inf - z) / (self.Z_inf - self.zmin)) ** 2

                        z_lower = zmin[k]
                        if self.Z_sup < self.zmax and z_lower > self.Z_sup:
                            rampzz = ((z_lower - self.Z_sup) / (self.zmax - self.Z_sup)) ** 2
                        if self.Z_inf > self.zmin and z_lower < self.Z_inf:
                            rampzz = ((self.Z_inf - z_lower) / (self.Z_inf - self.zmin)) ** 2

                    ramp = rampy + rampz
                    rampi = rampy + rampzz

                    if ramp > 0:
                        taud = tau / ramp
                        rho[i, j, k] = (rho[i, j, k] * taud + self.density0[j, k] * dt) / (taud + dt)
                        radius = r
                        if self.grid.coordsys.name == "SPHERICAL":
                            radius *= np.sin(z)
                        vx0_target = self.vx0[j, k] - (self.omega_frame - self.omega_frame0) * radius
                        vx[i, j, k] = (vx[i, j, k] * taud + vx0_target * dt) / (taud + dt)
                        vy[i, j, k] = (vy[i, j, k] * taud + self.vy0[j, k] * dt) / (taud + dt)
                        if energy is not None and self.energy0 is not None:
                            energy[i, j, k] = (energy[i, j, k] * taud + self.energy0[j, k] * dt) / (taud + dt)

                    if rampi > 0:
                        taud = tau / rampi
                        vz[i, j, k] = (vz[i, j, k] * taud + self.vz0[j, k] * dt) / (taud + dt)

    def _apply_torch(self, fluid: 'Fluid', dt: float):
        """PyTorch implementation of Stockholm damping."""
        rho = fluid.density.data
        vx = fluid.vx.data
        vy = fluid.vy.data
        vz = fluid.vz.data
        energy = fluid.energy.data if fluid.energy is not None else None
        device = rho.device
        dtype = rho.dtype

        # Field shape (includes ghosts on both sides)
        nx, ny, nz = rho.shape
        ymed = torch.as_tensor(self.grid.ymed, device=device, dtype=dtype).view(1, ny, 1)
        zmed = torch.as_tensor(self.grid.zmed, device=device, dtype=dtype).view(1, 1, nz)
        zmin = torch.as_tensor(self.grid.zmin[:-1], device=device, dtype=dtype).view(1, 1, nz)

        rampy = torch.zeros((1, ny, 1), device=device, dtype=dtype)
        if self.Y_sup < self.ymax:
            rampy = torch.where(
                ymed > self.Y_sup,
                ((ymed - self.Y_sup) / (self.ymax - self.Y_sup)) ** 2,
                rampy,
            )
        if self.Y_inf > self.ymin:
            rampy = torch.where(
                ymed < self.Y_inf,
                ((self.Y_inf - ymed) / (self.Y_inf - self.ymin)) ** 2,
                rampy,
            )

        rampz = torch.zeros((1, 1, nz), device=device, dtype=dtype)
        rampzz = torch.zeros((1, 1, nz), device=device, dtype=dtype)
        if not self.periodic_z:
            if self.Z_sup < self.zmax:
                rampz = torch.where(
                    zmed > self.Z_sup,
                    ((zmed - self.Z_sup) / (self.zmax - self.Z_sup)) ** 2,
                    rampz,
                )
                rampzz = torch.where(
                    zmin > self.Z_sup,
                    ((zmin - self.Z_sup) / (self.zmax - self.Z_sup)) ** 2,
                    rampzz,
                )
            if self.Z_inf > self.zmin:
                rampz = torch.where(
                    zmed < self.Z_inf,
                    ((self.Z_inf - zmed) / (self.Z_inf - self.zmin)) ** 2,
                    rampz,
                )
                rampzz = torch.where(
                    zmin < self.Z_inf,
                    ((self.Z_inf - zmin) / (self.Z_inf - self.zmin)) ** 2,
                    rampzz,
                )

        ramp = rampy + rampz
        rampi = rampy + rampzz
        tau = self.tau_damp * torch.sqrt(ymed ** 3 / (self.g * self.mstar))
        mask = ramp > 0
        maski = rampi > 0
        taud = torch.where(mask, tau / ramp, torch.ones_like(tau))
        taudi = torch.where(maski, tau / rampi, torch.ones_like(tau))

        rho0_3d = self.density0.view(1, ny, nz).expand(nx, -1, -1)
        vx0_3d = self.vx0.view(1, ny, nz).expand(nx, -1, -1)
        vy0_3d = self.vy0.view(1, ny, nz).expand(nx, -1, -1)
        vz0_3d = self.vz0.view(1, ny, nz).expand(nx, -1, -1)

        # Correct vx0 for frame rotation
        radius = ymed
        if self.grid.coordsys.name == "SPHERICAL":
            radius = ymed * torch.sin(zmed)

        vx0_corrected = vx0_3d - (self.omega_frame - self.omega_frame0) * radius

        rho.copy_(torch.where(mask, (rho * taud + rho0_3d * dt) / (taud + dt), rho))
        vx.copy_(torch.where(mask, (vx * taud + vx0_corrected * dt) / (taud + dt), vx))
        vy.copy_(torch.where(mask, (vy * taud + vy0_3d * dt) / (taud + dt), vy))
        vz.copy_(torch.where(maski, (vz * taudi + vz0_3d * dt) / (taudi + dt), vz))
        if energy is not None and self.energy0 is not None:
            e0_3d = self.energy0.view(1, ny, nz).expand(nx, -1, -1)
            energy.copy_(torch.where(mask, (energy * taud + e0_3d * dt) / (taud + dt), energy))

    def save_reference_state(self, output_dir: str):
        """
        Save reference state to files for restart.

        Args:
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)

        if HAS_TORCH and isinstance(self.density0, torch.Tensor):
            np.save(os.path.join(output_dir, 'density0.npy'), self.density0.cpu().numpy())
            np.save(os.path.join(output_dir, 'vx0.npy'), self.vx0.cpu().numpy())
            np.save(os.path.join(output_dir, 'vy0.npy'), self.vy0.cpu().numpy())
            np.save(os.path.join(output_dir, 'vz0.npy'), self.vz0.cpu().numpy())
            if self.energy0 is not None:
                np.save(os.path.join(output_dir, 'energy0.npy'), self.energy0.cpu().numpy())
        else:
            np.save(os.path.join(output_dir, 'density0.npy'), self.density0)
            np.save(os.path.join(output_dir, 'vx0.npy'), self.vx0)
            np.save(os.path.join(output_dir, 'vy0.npy'), self.vy0)
            np.save(os.path.join(output_dir, 'vz0.npy'), self.vz0)
            if self.energy0 is not None:
                np.save(os.path.join(output_dir, 'energy0.npy'), self.energy0)

    def load_reference_state(self, output_dir: str):
        """
        Load reference state from files for restart.

        Args:
            output_dir: Output directory
        """
        if HAS_TORCH and isinstance(self.density0, torch.Tensor):
            device = self.density0.device
            self.density0 = torch.tensor(np.load(os.path.join(output_dir, 'density0.npy')), device=device)
            self.vx0 = torch.tensor(np.load(os.path.join(output_dir, 'vx0.npy')), device=device)
            self.vy0 = torch.tensor(np.load(os.path.join(output_dir, 'vy0.npy')), device=device)
            self.vz0 = torch.tensor(np.load(os.path.join(output_dir, 'vz0.npy')), device=device)
            if self.energy0 is not None:
                self.energy0 = torch.tensor(np.load(os.path.join(output_dir, 'energy0.npy')), device=device)
        else:
            self.density0 = np.load(os.path.join(output_dir, 'density0.npy'))
            self.vx0 = np.load(os.path.join(output_dir, 'vx0.npy'))
            self.vy0 = np.load(os.path.join(output_dir, 'vy0.npy'))
            self.vz0 = np.load(os.path.join(output_dir, 'vz0.npy'))
            if self.energy0 is not None:
                self.energy0 = np.load(os.path.join(output_dir, 'energy0.npy'))


def stockholm_damping_gpu(
    rho, vx, vy, vz, energy,
    rho0, vx0, vy0, vz0, e0,
    ymed, zmed,
    Y_inf, Y_sup, Z_inf, Z_sup,
    ymin_val, ymax_val, zmin_val, zmax_val,
    omega_frame, omega_frame0,
    tau_damp, g, mstar,
    dt, periodic_z, is_spherical
):
    """
    PyTorch vectorized Stockholm damping for GPU.

    Uses torch.vstack for efficient coordinate stacking.
    """
    device = rho.device
    dtype = rho.dtype
    nx, ny, nz = rho.shape

    # Stack coordinates using vstack
    ymed_t = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)
    zmed_t = torch.tensor(zmed, device=device, dtype=dtype).view(1, 1, -1)

    # Compute radial ramp vectorized
    rampy = torch.zeros((1, ny, 1), device=device, dtype=dtype)

    # Outer boundary ramp
    rampy = torch.where(
        ymed_t > Y_sup,
        ((ymed_t - Y_sup) / (ymax_val - Y_sup)) ** 2,
        rampy
    )

    # Inner boundary ramp
    rampy = torch.where(
        ymed_t < Y_inf,
        ((Y_inf - ymed_t) / (Y_inf - ymin_val)) ** 2,
        rampy
    )

    # Compute vertical ramp vectorized
    rampz = torch.zeros((1, 1, nz), device=device, dtype=dtype)

    if not periodic_z:
        rampz = torch.where(
            zmed_t > Z_sup,
            ((zmed_t - Z_sup) / (zmax_val - Z_sup)) ** 2,
            rampz
        )
        rampz = torch.where(
            zmed_t < Z_inf,
            ((Z_inf - zmed_t) / (Z_inf - zmin_val)) ** 2,
            rampz
        )

    # Total ramp broadcast
    ramp = rampy + rampz

    # Damping timescale
    tau = tau_damp * torch.sqrt(ymed_t ** 3 / (g * mstar))

    # Apply damping where ramp > 0
    mask = ramp > 0
    taud = torch.where(mask, tau / ramp, torch.ones_like(tau) * 1e30)

    # Stack reference states using vstack and expand
    rho0_3d = rho0.view(1, ny, nz).expand(nx, -1, -1)
    vx0_3d = vx0.view(1, ny, nz).expand(nx, -1, -1)
    vy0_3d = vy0.view(1, ny, nz).expand(nx, -1, -1)

    # Correct vx0 for frame rotation
    radius = ymed_t
    if is_spherical:
        radius = ymed_t * torch.sin(zmed_t)

    vx0_corrected = vx0_3d - (omega_frame - omega_frame0) * radius

    # Vectorized damping update
    rho.copy_(torch.where(mask, (rho * taud + rho0_3d * dt) / (taud + dt), rho))
    vx.copy_(torch.where(mask, (vx * taud + vx0_corrected * dt) / (taud + dt), vx))
    vy.copy_(torch.where(mask, (vy * taud + vy0_3d * dt) / (taud + dt), vy))

    if energy is not None and e0 is not None:
        e0_3d = e0.view(1, ny, nz).expand(nx, -1, -1)
        energy.copy_(torch.where(mask, (energy * taud + e0_3d * dt) / (taud + dt), energy))


@jit(nopython=True, parallel=True)
def stockholm_damping_kernel(
    rho, vx, vy, vz, energy,
    rho0, vx0, vy0, vz0, e0,
    ymed, zmed, zmin,
    Y_inf, Y_sup, Z_inf, Z_sup,
    ymin_val, ymax_val, zmin_val, zmax_val,
    omega_frame, omega_frame0,
    tau_damp, g, mstar,
    dt, nx, ny, nz, periodic_z, is_spherical
):
    """
    JIT-compiled kernel for Stockholm damping (CPU fallback).

    This is optimized for CPU execution.
    """
    for i in prange(nx):
        for j in range(ny):
            r = ymed[j]

            # Radial ramp
            rampy = 0.0
            if r > Y_sup:
                rampy = ((r - Y_sup) / (ymax_val - Y_sup)) ** 2
            elif r < Y_inf:
                rampy = ((Y_inf - r) / (Y_inf - ymin_val)) ** 2

            for k in range(nz):
                # Vertical ramp
                rampz = 0.0
                z = zmed[k]

                if not periodic_z:
                    if z > Z_sup:
                        rampz = ((z - Z_sup) / (zmax_val - Z_sup)) ** 2
                    elif z < Z_inf:
                        rampz = ((Z_inf - z) / (Z_inf - zmin_val)) ** 2

                ramp = rampy + rampz

                if ramp > 0:
                    tau = tau_damp * np.sqrt(r ** 3 / (g * mstar))
                    taud = tau / ramp

                    # Damping
                    rho[i, j, k] = (rho[i, j, k] * taud + rho0[j, k] * dt) / (taud + dt)

                    vx0_target = vx0[j, k]
                    radius = r
                    if is_spherical:
                        radius *= np.sin(z)
                    vx0_target -= (omega_frame - omega_frame0) * radius

                    vx[i, j, k] = (vx[i, j, k] * taud + vx0_target * dt) / (taud + dt)
                    vy[i, j, k] = (vy[i, j, k] * taud + vy0[j, k] * dt) / (taud + dt)


def apply_stockholm_damping(
    fluid: 'Fluid',
    grid: 'Grid',
    params: dict,
    dt: float,
    stockholm: Optional[StockholmDamping] = None,
):
    """
    Apply Stockholm damping to a fluid.

    Args:
        fluid: Fluid object
        grid: Grid object
        params: Simulation parameters
        dt: Time step
        stockholm: Optional pre-initialized StockholmDamping object
    """
    if stockholm is None:
        stockholm = StockholmDamping(grid, params)

    stockholm.apply(fluid, dt)
