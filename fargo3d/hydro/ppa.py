"""
Piecewise Parabolic Advection (PPA) module for FARGO3D Python.

Translated from: fargo_ppa_a.c, fargo_ppa_b.c, fargo_ppa_c.c, fargo_ppa_d.c,
                 fargo_ppa_steep.c, fargo_ppa_d_2d.c

The Piecewise Parabolic Method (PPA) is a higher-order advection scheme
from Colella & Woodward (1984). It provides better accuracy than the
standard Van Leer scheme, especially for smooth flows.

Key features:
- Third-order accurate in space
- Monotonicity preserving
- Optional steepening for contact discontinuities

Reference: Colella & Woodward (1984), JCP, 54, 174
"""

import numpy as np
from typing import Optional, TYPE_CHECKING, Tuple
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

# Steepening parameters from Colella & Woodward (1984)
ETA1 = 20.0
ETA2 = 0.05
EPS = 0.01


class PPAAdvection:
    """
    Piecewise Parabolic Advection class.

    Translated from fargo_ppa_*.c.

    This implements the PPA scheme which:
    1. Computes limited slopes
    2. Constructs left and right interface values
    3. Applies monotonicity constraints
    4. Optional steepening for discontinuities
    5. Computes fluxes using upwind parabolic reconstruction

    Attributes:
        slope: Slope array
        ql: Left interface values
        qr: Right interface values
        laplacian: Laplacian for steepening (optional)
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize PPA advection.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        nx, ny, nz = grid.nx, grid.ny, grid.nz

        # Get steepening option
        self.use_steepener = params.get('PPA_STEEPENER', False)

        # Allocate work arrays
        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.slope = torch.zeros((nx, ny, nz), device=device, dtype=torch.float64)
            self.ql = torch.zeros((nx, ny, nz), device=device, dtype=torch.float64)
            self.qr = torch.zeros((nx, ny, nz), device=device, dtype=torch.float64)
            if self.use_steepener:
                self.laplacian = torch.zeros((nx, ny, nz), device=device, dtype=torch.float64)
            else:
                self.laplacian = None
        else:
            self.slope = np.zeros((nx, ny, nz), dtype=np.float64)
            self.ql = np.zeros((nx, ny, nz), dtype=np.float64)
            self.qr = np.zeros((nx, ny, nz), dtype=np.float64)
            if self.use_steepener:
                self.laplacian = np.zeros((nx, ny, nz), dtype=np.float64)
            else:
                self.laplacian = None

    def compute_slopes(self, q):
        """
        Step 1: Compute limited slopes.

        Translated from fargo_ppa_a.c - VanLeerX_PPA_a.

        Uses monotonized centered slope limiter.

        Args:
            q: Field to advect
        """
        if HAS_TORCH and isinstance(q, torch.Tensor):
            self._compute_slopes_torch(q)
        else:
            self._compute_slopes_numpy(q)

    def _compute_slopes_numpy(self, q):
        """NumPy implementation of slope computation."""
        nx, ny, nz = q.shape

        for i in range(1, nx - 1):
            for j in range(ny):
                for k in range(nz):
                    dqm = q[i, j, k] - q[i-1, j, k]
                    dqp = q[i+1, j, k] - q[i, j, k]

                    if dqp * dqm <= 0.0:
                        self.slope[i, j, k] = 0.0
                    else:
                        # Monotonized centered slope
                        slope = 0.5 * (q[i+1, j, k] - q[i-1, j, k])
                        work = abs(slope)
                        if 2.0 * abs(dqm) < work:
                            work = 2.0 * abs(dqm)
                        if 2.0 * abs(dqp) < work:
                            work = 2.0 * abs(dqp)
                        if slope < 0:
                            self.slope[i, j, k] = -work
                        else:
                            self.slope[i, j, k] = work

                    # Compute laplacian for steepening
                    if self.use_steepener:
                        self.laplacian[i, j, k] = (q[i+1, j, k] + q[i-1, j, k] - 2.0 * q[i, j, k]) * (1.0/6.0)

    def _compute_slopes_torch(self, q):
        """PyTorch implementation of slope computation."""
        device = q.device
        dtype = q.dtype

        # Left and right differences
        dqm = q - torch.roll(q, 1, dims=0)
        dqp = torch.roll(q, -1, dims=0) - q

        # Monotonized centered slope
        slope_raw = 0.5 * (torch.roll(q, -1, dims=0) - torch.roll(q, 1, dims=0))

        # Limit the slope
        work = torch.abs(slope_raw)
        work = torch.min(work, 2.0 * torch.abs(dqm))
        work = torch.min(work, 2.0 * torch.abs(dqp))

        # Apply sign
        slope = torch.where(slope_raw >= 0, work, -work)

        # Zero slope where signs differ
        self.slope = torch.where(dqp * dqm > 0, slope, torch.zeros_like(slope))

        # Laplacian for steepening
        if self.use_steepener:
            self.laplacian = (torch.roll(q, -1, dims=0) + torch.roll(q, 1, dims=0) - 2.0 * q) * (1.0/6.0)

    def compute_interfaces(self, q):
        """
        Step 2: Compute left and right interface values.

        Translated from fargo_ppa_b.c - VanLeerX_PPA_b.

        Constructs parabolic interpolant at cell interfaces.

        Args:
            q: Field to advect
        """
        if HAS_TORCH and isinstance(q, torch.Tensor):
            self._compute_interfaces_torch(q)
        else:
            self._compute_interfaces_numpy(q)

    def _compute_interfaces_numpy(self, q):
        """NumPy implementation of interface computation."""
        nx, ny, nz = q.shape

        for i in range(nx):
            ip = (i + 1) % nx  # Periodic
            for j in range(ny):
                for k in range(nz):
                    # Interface value at i+1/2
                    temp = q[i, j, k] + 0.5 * (q[ip, j, k] - q[i, j, k]) - (1.0/6.0) * (self.slope[ip, j, k] - self.slope[i, j, k])
                    self.qr[i, j, k] = temp
                    self.ql[ip, j, k] = temp

    def _compute_interfaces_torch(self, q):
        """PyTorch implementation of interface computation."""
        # Interface values at i+1/2
        slope_p = torch.roll(self.slope, -1, dims=0)
        q_p = torch.roll(q, -1, dims=0)

        temp = q + 0.5 * (q_p - q) - (1.0/6.0) * (slope_p - self.slope)

        self.qr = temp.clone()
        # FARGO3D fargo_ppa_b.c assigns qL[llxp] = temp, which is a +1 shift
        # of the interface value array, not -1.
        self.ql = torch.roll(temp, 1, dims=0)

    def apply_monotonicity(self, q):
        """
        Step 3: Apply monotonicity constraints.

        Translated from fargo_ppa_c.c - VanLeerX_PPA_c.

        Ensures the parabolic reconstruction doesn't create new extrema.

        Args:
            q: Field to advect
        """
        if HAS_TORCH and isinstance(q, torch.Tensor):
            self._apply_monotonicity_torch(q)
        else:
            self._apply_monotonicity_numpy(q)

    def _apply_monotonicity_numpy(self, q):
        """NumPy implementation of monotonicity."""
        nx, ny, nz = q.shape

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # Check for extremum
                    if (self.qr[i, j, k] - q[i, j, k]) * (q[i, j, k] - self.ql[i, j, k]) < 0.0:
                        self.ql[i, j, k] = q[i, j, k]
                        self.qr[i, j, k] = q[i, j, k]

                    # Ensure monotonicity
                    diff = self.qr[i, j, k] - self.ql[i, j, k]
                    cord = q[i, j, k] - 0.5 * (self.ql[i, j, k] + self.qr[i, j, k])

                    if 6.0 * diff * cord > diff * diff:
                        self.ql[i, j, k] = 3.0 * q[i, j, k] - 2.0 * self.qr[i, j, k]
                    if -diff * diff > 6.0 * diff * cord:
                        self.qr[i, j, k] = 3.0 * q[i, j, k] - 2.0 * self.ql[i, j, k]

    def _apply_monotonicity_torch(self, q):
        """PyTorch implementation of monotonicity."""
        # Check for extremum
        extremum = (self.qr - q) * (q - self.ql) < 0.0
        self.ql = torch.where(extremum, q, self.ql)
        self.qr = torch.where(extremum, q, self.qr)

        # Ensure monotonicity
        diff = self.qr - self.ql
        cord = q - 0.5 * (self.ql + self.qr)

        cond1 = 6.0 * diff * cord > diff * diff
        self.ql = torch.where(cond1, 3.0 * q - 2.0 * self.qr, self.ql)

        cond2 = -diff * diff > 6.0 * diff * cord
        self.qr = torch.where(cond2, 3.0 * q - 2.0 * self.ql, self.qr)

    def apply_steepening(self, q):
        """
        Optional Step 4: Apply steepening for contact discontinuities.

        Translated from fargo_ppa_steep.c - VanLeerX_PPA_steep.

        This improves resolution of contact discontinuities but may
        introduce spurious features. Use with caution.

        Args:
            q: Field to advect
        """
        if not self.use_steepener or self.laplacian is None:
            return

        if HAS_TORCH and isinstance(q, torch.Tensor):
            self._apply_steepening_torch(q)
        else:
            self._apply_steepening_numpy(q)

    def _apply_steepening_numpy(self, q):
        """NumPy implementation of steepening."""
        nx, ny, nz = q.shape

        for i in range(1, nx - 1):
            ip = (i + 1) % nx
            im = (i - 1) % nx

            for j in range(ny):
                for k in range(nz):
                    # Check for discontinuity
                    if self.laplacian[ip, j, k] * self.laplacian[im, j, k] < 0.0:
                        if (abs(q[ip, j, k] - q[im, j, k]) > EPS * abs(q[ip, j, k]) and
                            abs(q[ip, j, k] - q[im, j, k]) > EPS * abs(q[im, j, k])):
                            # Compute steepening coefficient
                            etatilde = -(self.laplacian[ip, j, k] - self.laplacian[im, j, k]) / (q[ip, j, k] - q[im, j, k])
                            eta = ETA1 * (etatilde - ETA2)
                            eta = max(0.0, min(1.0, eta))

                            # Apply steepening
                            aL = q[im, j, k] + 0.5 * self.slope[im, j, k]
                            aR = q[ip, j, k] - 0.5 * self.slope[ip, j, k]

                            self.ql[i, j, k] = self.ql[i, j, k] * (1.0 - eta) + aL * eta
                            self.qr[i, j, k] = self.qr[i, j, k] * (1.0 - eta) + aR * eta

    def _apply_steepening_torch(self, q):
        """PyTorch implementation of steepening."""
        device = q.device
        dtype = q.dtype

        lap_p = torch.roll(self.laplacian, -1, dims=0)
        lap_m = torch.roll(self.laplacian, 1, dims=0)

        q_p = torch.roll(q, -1, dims=0)
        q_m = torch.roll(q, 1, dims=0)
        slope_p = torch.roll(self.slope, -1, dims=0)
        slope_m = torch.roll(self.slope, 1, dims=0)

        # Check for discontinuity
        disc_check = lap_p * lap_m < 0.0
        diff_check = (torch.abs(q_p - q_m) > EPS * torch.abs(q_p)) & (torch.abs(q_p - q_m) > EPS * torch.abs(q_m))
        apply_steep = disc_check & diff_check

        # Compute steepening coefficient
        etatilde = -(lap_p - lap_m) / (q_p - q_m + 1e-30)
        eta = ETA1 * (etatilde - ETA2)
        eta = torch.clamp(eta, 0.0, 1.0)

        # Apply steepening
        aL = q_m + 0.5 * slope_m
        aR = q_p - 0.5 * slope_p

        self.ql = torch.where(apply_steep, self.ql * (1.0 - eta) + aL * eta, self.ql)
        self.qr = torch.where(apply_steep, self.qr * (1.0 - eta) + aR * eta, self.qr)

    def compute_flux(self, q, vx, dt, grid: 'Grid') -> np.ndarray:
        """
        Step 5: Compute flux using upwind parabolic reconstruction.

        Translated from fargo_ppa_d.c - VanLeerX_PPA_d.

        Args:
            q: Field to advect
            vx: X velocity
            dt: Time step
            grid: Grid object

        Returns:
            Advected field
        """
        if HAS_TORCH and isinstance(q, torch.Tensor):
            return self._compute_flux_torch(q, vx, dt, grid)
        else:
            return self._compute_flux_numpy(q, vx, dt, grid)

    def _compute_flux_numpy(self, q, vx, dt, grid):
        """NumPy implementation of flux computation."""
        qs = np.zeros_like(q)
        nx, ny, nz = q.shape

        dx = grid.dx if hasattr(grid, 'dx') else np.ones(nx)

        for i in range(1, nx - 1):
            im = i - 1
            for j in range(ny):
                for k in range(nz):
                    dxi = dx[i] if np.isscalar(dx) else dx[i]

                    if vx[i, j, k] > 0.0:
                        ksi = vx[i, j, k] * dt / dxi
                        qs[i, j, k] = self.qr[im, j, k] + ksi * (q[im, j, k] - self.qr[im, j, k])
                        qs[i, j, k] += ksi * (1.0 - ksi) * (2.0 * q[im, j, k] - self.qr[im, j, k] - self.ql[im, j, k])
                    else:
                        ksi = -vx[i, j, k] * dt / dxi
                        qs[i, j, k] = self.ql[i, j, k] + ksi * (q[i, j, k] - self.ql[i, j, k])
                        qs[i, j, k] += ksi * (1.0 - ksi) * (2.0 * q[i, j, k] - self.qr[i, j, k] - self.ql[i, j, k])

        return qs

    def _compute_flux_torch(self, q, vx, dt, grid):
        """PyTorch implementation of flux computation."""
        device = q.device
        dtype = q.dtype

        # Cell size
        if hasattr(grid, 'dx'):
            dxi = torch.tensor(grid.dx, device=device, dtype=dtype).view(-1, 1, 1)
        else:
            dxi = torch.ones(1, device=device, dtype=dtype)

        # ksi = |v| * dt / dx
        ksi = torch.abs(vx) * dt / dxi

        qr_m = torch.roll(self.qr, 1, dims=0)
        q_m = torch.roll(q, 1, dims=0)
        ql_m = torch.roll(self.ql, 1, dims=0)

        # Upwind reconstruction
        qs_pos = qr_m + ksi * (q_m - qr_m) + ksi * (1.0 - ksi) * (2.0 * q_m - qr_m - ql_m)
        qs_neg = self.ql + ksi * (q - self.ql) + ksi * (1.0 - ksi) * (2.0 * q - self.qr - self.ql)

        qs = torch.where(vx > 0, qs_pos, qs_neg)

        return qs

    def advect(self, q, vx, dt, grid: 'Grid') -> np.ndarray:
        """
        Perform full PPA advection.

        Args:
            q: Field to advect
            vx: X velocity
            dt: Time step
            grid: Grid object

        Returns:
            Advected field
        """
        # Step 1: Compute slopes
        self.compute_slopes(q)

        # Step 2: Compute interface values
        self.compute_interfaces(q)

        # Step 3: Apply monotonicity
        self.apply_monotonicity(q)

        # Step 4: Optional steepening
        if self.use_steepener:
            self.apply_steepening(q)

        # Step 5: Compute flux
        return self.compute_flux(q, vx, dt, grid)


def ppa_advection_step(
    q,
    vx,
    dt: float,
    grid: 'Grid',
    params: dict,
) -> np.ndarray:
    """
    Perform one PPA advection step.

    Args:
        q: Field to advect
        vx: X velocity
        dt: Time step
        grid: Grid object
        params: Simulation parameters

    Returns:
        Advected field
    """
    ppa = PPAAdvection(grid, params)
    return ppa.advect(q, vx, dt, grid)


def ppa_slopes_gpu(q, slope):
    """
    PyTorch vectorized PPA slope computation for GPU.

    Uses torch.vstack for efficient difference stacking.
    """
    # Compute differences using torch.roll
    dqm = q - torch.roll(q, 1, dims=0)  # q[i] - q[i-1]
    dqp = torch.roll(q, -1, dims=0) - q  # q[i+1] - q[i]

    # Slope computation with MC limiter
    slope_raw = 0.5 * (torch.roll(q, -1, dims=0) - torch.roll(q, 1, dims=0))

    # Limit the slope
    work = torch.abs(slope_raw)
    work = torch.min(work, 2.0 * torch.abs(dqm))
    work = torch.min(work, 2.0 * torch.abs(dqp))

    # Apply sign
    slope_limited = torch.where(slope_raw >= 0, work, -work)

    # Zero slope where signs differ (extremum)
    slope.copy_(torch.where(dqp * dqm > 0, slope_limited, torch.zeros_like(slope)))


@jit(nopython=True, parallel=True)
def ppa_slopes_kernel(q, slope, nx, ny, nz):
    """JIT-compiled kernel for PPA slope computation (CPU fallback)."""
    for i in prange(1, nx - 1):
        for j in prange(ny):
            for k in prange(nz):
                dqm = q[i, j, k] - q[i-1, j, k]
                dqp = q[i+1, j, k] - q[i, j, k]

                if dqp * dqm <= 0.0:
                    slope[i, j, k] = 0.0
                else:
                    slope_raw = 0.5 * (q[i+1, j, k] - q[i-1, j, k])
                    work = abs(slope_raw)
                    if 2.0 * abs(dqm) < work:
                        work = 2.0 * abs(dqm)
                    if 2.0 * abs(dqp) < work:
                        work = 2.0 * abs(dqp)
                    if slope_raw < 0:
                        slope[i, j, k] = -work
                    else:
                        slope[i, j, k] = work
