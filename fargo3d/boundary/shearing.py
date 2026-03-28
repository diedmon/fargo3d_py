"""
Shearing box boundary conditions module for FARGO3D Python.

Translated from: ShearingPeriodicBC.c

The shearing box boundary conditions are used for local simulations
of shearing disks. The radial boundaries are periodic in the azimuthal
direction but shifted to account for the background shear flow.

Key features:
- Shifts fields in ghost zones to account for shear
- Uses PPA reconstruction for accurate interpolation
- Handles both integer and fractional shifts
- Updates velocity for shear contribution

Reference: Stone & Gardiner (2010), Hawley et al. (1995)

Note: This implementation is in Beta version and should be tested
thoroughly before production use.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class ShearingBoxBC:
    """
    Shearing box boundary conditions.

    Translated from ShearingPeriodicBC.c.

    This class handles the special boundary conditions needed for
    shearing box simulations. The radial boundaries (inner and outer)
    are shearing-periodic: the field values are shifted azimuthally
    to account for the background shear flow.

    Attributes:
        grid: Grid object
        params: Simulation parameters
        slide_vel: Shear velocity at outer edge
        sb_nint: Integer shift at inner and outer boundaries
        sb_resi: Fractional shift at inner and outer boundaries
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize shearing box boundary conditions.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        # Shear parameters
        self.omega0 = params.get('OMEGA0', 1.0)  # Background rotation rate
        self.q_shear = params.get('QSHEAR', 1.5)  # Shear parameter (1.5 for Keplerian)
        self.oort_a = 0.5 * self.omega0 * (1.0 - self.q_shear)  # Oort A constant

        # Grid bounds
        self.xmax = params.get('XMAX', 2.0 * np.pi)
        self.ymin = params.get('YMIN', 0.1)
        self.ymax = params.get('YMAX', 2.0)

        # Physical time (will be updated)
        self.physical_time = 0.0

        # Shift arrays
        self.slide_vel = 0.0
        self.sb_nint = [0, 0]  # Integer shifts [inner, outer]
        self.sb_resi = [0.0, 0.0]  # Fractional shifts [inner, outer]

        # Work arrays
        nx = grid.nx
        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.buffer = torch.zeros(nx, device=device, dtype=torch.float32)
            self.slope = torch.zeros(nx, device=device, dtype=torch.float32)
            self.ql = torch.zeros(nx, device=device, dtype=torch.float32)
            self.qr = torch.zeros(nx, device=device, dtype=torch.float32)
            self.qh = torch.zeros(nx, device=device, dtype=torch.float32)
            self.qs = torch.zeros(nx, device=device, dtype=torch.float32)
        else:
            self.buffer = np.zeros(nx, dtype=np.float64)
            self.slope = np.zeros(nx, dtype=np.float64)
            self.ql = np.zeros(nx, dtype=np.float64)
            self.qr = np.zeros(nx, dtype=np.float64)
            self.qh = np.zeros(nx, dtype=np.float64)
            self.qs = np.zeros(nx, dtype=np.float64)

    def compute_shifts(self):
        """
        Compute the azimuthal shifts at boundaries.

        Translated from ShearingPeriodicCondition.

        The total shift is:
        shift_total = SlideVel * PhysicalTime

        where SlideVel = 2 * (YMAX - YMIN) * OortA
        """
        nx = self.grid.nx
        period = self.xmax  # Assuming xmin = 0

        # Shear velocity
        self.slide_vel = 2.0 * (self.ymax - self.ymin) * self.oort_a

        # Total shift
        shift_total = self.slide_vel * self.physical_time

        # Remove integer periods
        nint = int(shift_total / period)
        shift_total = shift_total - nint * period

        # Ensure positive
        while shift_total < 0.0:
            shift_total += period
        while shift_total >= period:
            shift_total -= period

        # Fractional shift in grid cells (outer boundary)
        nfrac = float(nx) * shift_total / period
        self.sb_nint[1] = int(nfrac + 0.5)  # Outer boundary
        self.sb_resi[1] = nfrac - self.sb_nint[1]

        # Inner boundary (opposite direction)
        shift_total = -shift_total
        while shift_total < 0.0:
            shift_total += period

        nfrac = float(nx) * shift_total / period
        self.sb_nint[0] = int(nfrac + 0.5)  # Inner boundary
        self.sb_resi[0] = nfrac - self.sb_nint[0]

    def apply_to_field(self, field, is_vx: bool = False):
        """
        Apply shearing BC to a single field.

        Translated from SB_slide, SlideIntShearingBoundary, SlideResShearingBoundary.

        Args:
            field: 3D field array (modified in place)
            is_vx: Whether this is the X velocity component
        """
        self.compute_shifts()

        if HAS_TORCH and isinstance(field, torch.Tensor):
            self._apply_shearing_torch(field, is_vx)
        else:
            self._apply_shearing_numpy(field, is_vx)

    def _apply_shearing_numpy(self, field, is_vx: bool):
        """NumPy implementation of shearing BC."""
        nx, ny, nz = field.shape
        nghy = self.grid.nghy if hasattr(self.grid, 'nghy') else 3

        # Apply to inner and outer boundaries
        for side in [0, 1]:  # 0 = inner, 1 = outer
            # Determine ghost zone range
            if side == 0:  # Inner boundary
                j_start = 0
                j_end = nghy
            else:  # Outer boundary
                j_start = ny - nghy
                j_end = ny

            for k in range(nz):
                for j in range(j_start, j_end):
                    # Step 1: Integer shift
                    self._apply_integer_shift_numpy(field, j, k, side)

                    # Step 2: Fractional shift using PPA reconstruction
                    self._apply_fractional_shift_numpy(field, j, k, side)

                    # Step 3: Add shear velocity for Vx
                    if is_vx:
                        shear_vel = (2 * side - 1) * 2.0 * self.oort_a * (self.ymax - self.ymin)
                        for i in range(nx):
                            field[i, j, k] += shear_vel

    def _apply_integer_shift_numpy(self, field, j, k, side):
        """Apply integer cell shift for shearing BC."""
        nx = self.grid.nx

        # Copy row to buffer with shift
        for i in range(nx):
            ii = (i + self.sb_nint[side]) % nx
            self.buffer[ii] = field[i, j, k]

        # Copy back
        for i in range(nx):
            field[i, j, k] = self.buffer[i]

    def _apply_fractional_shift_numpy(self, field, j, k, side):
        """Apply fractional shift using PPA reconstruction."""
        nx = self.grid.nx

        # Compute slopes using MC limiter
        for i in range(nx):
            im = (i - 1) % nx
            ip = (i + 1) % nx

            dqm = field[i, j, k] - field[im, j, k]
            dqp = field[ip, j, k] - field[i, j, k]

            if dqp * dqm <= 0.0:
                self.slope[i] = 0.0
            else:
                slope = 0.5 * (field[ip, j, k] - field[im, j, k])
                work = abs(slope)
                if 2.0 * abs(dqm) < work:
                    work = 2.0 * abs(dqm)
                if 2.0 * abs(dqp) < work:
                    work = 2.0 * abs(dqp)
                if slope < 0:
                    self.slope[i] = -work
                else:
                    self.slope[i] = work

        # Compute interface values
        for i in range(nx):
            ip = (i + 1) % nx
            self.qh[i] = field[i, j, k] + 0.5 * (field[ip, j, k] - field[i, j, k]) - (1.0/6.0) * (self.slope[ip] - self.slope[i])

        # Left and right interface values
        for i in range(nx):
            self.qr[i] = self.qh[i]
            im = (i - 1) % nx
            self.ql[i] = self.qh[im]

        # Monotonicity constraints
        for i in range(nx):
            if (self.qr[i] - field[i, j, k]) * (field[i, j, k] - self.ql[i]) < 0.0:
                self.ql[i] = field[i, j, k]
                self.qr[i] = field[i, j, k]

            diff = self.qr[i] - self.ql[i]
            cord = field[i, j, k] - 0.5 * (self.ql[i] + self.qr[i])

            if 6.0 * diff * cord > diff * diff:
                self.ql[i] = 3.0 * field[i, j, k] - 2.0 * self.qr[i]
            if -diff * diff > 6.0 * diff * cord:
                self.qr[i] = 3.0 * field[i, j, k] - 2.0 * self.ql[i]

        # Compute shifted values
        ksi = self.sb_resi[side]

        for i in range(nx):
            im = (i - 1) % nx
            ip = (i + 1) % nx

            if ksi > 0.0:
                self.qs[i] = self.qr[im] + ksi * (field[im, j, k] - self.qr[im])
                self.qs[i] += ksi * (1.0 - ksi) * (2.0 * field[im, j, k] - self.qr[im] - self.ql[im])
            else:
                ksi_abs = -ksi
                self.qs[i] = self.ql[i] + ksi_abs * (field[i, j, k] - self.ql[i])
                self.qs[i] += ksi_abs * (1.0 - ksi_abs) * (2.0 * field[i, j, k] - self.qr[i] - self.ql[i])

        # Final update
        for i in range(nx):
            ip = (i + 1) % nx
            field[i, j, k] += (self.qs[i] - self.qs[ip]) * ksi

    def _apply_shearing_torch(self, field, is_vx: bool):
        """PyTorch implementation of shearing BC."""
        nx, ny, nz = field.shape
        nghy = self.grid.nghy if hasattr(self.grid, 'nghy') else 3
        device = field.device

        # Apply to inner and outer boundaries
        for side in [0, 1]:
            if side == 0:
                j_slice = slice(0, nghy)
            else:
                j_slice = slice(ny - nghy, ny)

            # Integer shift
            shift = self.sb_nint[side]
            field[:, j_slice, :] = torch.roll(field[:, j_slice, :], shifts=shift, dims=0)

            # Fractional shift (simplified - using linear interpolation)
            ksi = self.sb_resi[side]
            if abs(ksi) > 1e-10:
                field[:, j_slice, :] = (1.0 - abs(ksi)) * field[:, j_slice, :] + abs(ksi) * torch.roll(field[:, j_slice, :], shifts=1 if ksi > 0 else -1, dims=0)

            # Add shear velocity for Vx
            if is_vx:
                shear_vel = (2 * side - 1) * 2.0 * self.oort_a * (self.ymax - self.ymin)
                field[:, j_slice, :] += shear_vel

    def apply_to_fluid(self, fluid: 'Fluid'):
        """
        Apply shearing BC to all fields in a fluid.

        Args:
            fluid: Fluid object
        """
        self.apply_to_field(fluid.density.data)
        self.apply_to_field(fluid.vx.data, is_vx=True)
        self.apply_to_field(fluid.vy.data)
        self.apply_to_field(fluid.vz.data)

        if fluid.energy is not None:
            self.apply_to_field(fluid.energy.data)

        # Also apply to temp velocities if they exist
        if hasattr(fluid, 'vx_temp'):
            self.apply_to_field(fluid.vx_temp.data, is_vx=True)
        if hasattr(fluid, 'vy_temp'):
            self.apply_to_field(fluid.vy_temp.data)
        if hasattr(fluid, 'vz_temp'):
            self.apply_to_field(fluid.vz_temp.data)

    def update_time(self, physical_time: float):
        """
        Update the physical time for shift computation.

        Args:
            physical_time: Current simulation time
        """
        self.physical_time = physical_time


def apply_shearing_bc(
    fluid: 'Fluid',
    grid: 'Grid',
    params: dict,
    physical_time: float,
    shearing_bc: Optional[ShearingBoxBC] = None,
):
    """
    Apply shearing box boundary conditions to a fluid.

    Args:
        fluid: Fluid object
        grid: Grid object
        params: Simulation parameters
        physical_time: Current simulation time
        shearing_bc: Optional pre-initialized ShearingBoxBC object
    """
    if shearing_bc is None:
        shearing_bc = ShearingBoxBC(grid, params)

    shearing_bc.update_time(physical_time)
    shearing_bc.apply_to_fluid(fluid)


def shearing_bc_integer_shift_gpu(field, nx, ny, nz, nghy, sb_nint_inner, sb_nint_outer):
    """
    PyTorch vectorized shearing BC integer shift for GPU.

    Uses torch.roll for efficient periodic shift.
    """
    # Inner boundary: shift by sb_nint_inner
    inner_slice = slice(0, nghy)
    field[:, inner_slice, :] = torch.roll(field[:, inner_slice, :], shifts=sb_nint_inner, dims=0)

    # Outer boundary: shift by sb_nint_outer
    outer_slice = slice(ny - nghy, ny)
    field[:, outer_slice, :] = torch.roll(field[:, outer_slice, :], shifts=sb_nint_outer, dims=0)


def shearing_bc_fractional_shift_gpu(field, slope, ql, qr, ksi, nx, ny, nz, nghy):
    """
    PyTorch vectorized shearing BC fractional shift for GPU.

    Uses torch.vstack for efficient interface value stacking.
    """
    device = field.device
    dtype = field.dtype

    # Apply to inner and outer boundaries
    for j_range in [slice(0, nghy), slice(ny - nghy, ny)]:
        # Compute slopes using MC limiter
        dqm = field[:, j_range, :] - torch.roll(field[:, j_range, :], 1, dims=0)
        dqp = torch.roll(field[:, j_range, :], -1, dims=0) - field[:, j_range, :]

        slope_j = torch.zeros_like(field[:, j_range, :])
        slope_raw = 0.5 * (torch.roll(field[:, j_range, :], -1, dims=0) - torch.roll(field[:, j_range, :], 1, dims=0))
        work = torch.abs(slope_raw)
        work = torch.min(work, 2.0 * torch.abs(dqm))
        work = torch.min(work, 2.0 * torch.abs(dqp))
        slope_j = torch.where(slope_raw >= 0, work, -work)
        slope_j = torch.where(dqp * dqm > 0, slope_j, torch.zeros_like(slope_j))

        # Interface values
        slope_p = torch.roll(slope_j, -1, dims=0)
        q_p = torch.roll(field[:, j_range, :], -1, dims=0)
        qh = field[:, j_range, :] + 0.5 * (q_p - field[:, j_range, :]) - (1.0/6.0) * (slope_p - slope_j)

        qr_j = qh.clone()
        ql_j = torch.roll(qh, 1, dims=0)

        # Monotonicity
        extremum = (qr_j - field[:, j_range, :]) * (field[:, j_range, :] - ql_j) < 0.0
        ql_j = torch.where(extremum, field[:, j_range, :], ql_j)
        qr_j = torch.where(extremum, field[:, j_range, :], qr_j)

        diff = qr_j - ql_j
        cord = field[:, j_range, :] - 0.5 * (ql_j + qr_j)

        cond1 = 6.0 * diff * cord > diff * diff
        ql_j = torch.where(cond1, 3.0 * field[:, j_range, :] - 2.0 * qr_j, ql_j)

        cond2 = -diff * diff > 6.0 * diff * cord
        qr_j = torch.where(cond2, 3.0 * field[:, j_range, :] - 2.0 * ql_j, qr_j)

        # Compute shifted values
        ql_m = torch.roll(ql_j, 1, dims=0)
        qr_m = torch.roll(qr_j, 1, dims=0)
        q_m = torch.roll(field[:, j_range, :], 1, dims=0)

        # Parabolic reconstruction
        if ksi > 0:
            qs = qr_m + ksi * (q_m - qr_m) + ksi * (1.0 - ksi) * (2.0 * q_m - qr_m - ql_m)
        else:
            ksi_abs = -ksi
            qs = ql_j + ksi_abs * (field[:, j_range, :] - ql_j) + ksi_abs * (1.0 - ksi_abs) * (2.0 * field[:, j_range, :] - qr_j - ql_j)

        field[:, j_range, :] = qs


@jit(nopython=True, parallel=True)
def shearing_bc_integer_shift_kernel(field, buffer, nx, ny, nz, nghy, sb_nint_inner, sb_nint_outer):
    """JIT-compiled kernel for integer shift in shearing BC (CPU fallback)."""
    # Inner boundary
    for k in prange(nz):
        for j in prange(nghy):
            for i in prange(nx):
                ii = (i + sb_nint_inner) % nx
                buffer[ii] = field[i, j, k]
            for i in prange(nx):
                field[i, j, k] = buffer[i]

    # Outer boundary
    for k in prange(nz):
        for j in prange(ny - nghy, ny):
            for i in prange(nx):
                ii = (i + sb_nint_outer) % nx
                buffer[ii] = field[i, j, k]
            for i in prange(nx):
                field[i, j, k] = buffer[i]