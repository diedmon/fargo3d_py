"""
RAM (Radial-Azimuthal Method) advection module for FARGO3D Python.

Translated from: ram_advect.c, ram_advect_lin.c, ram_plm.c, ram_compute_ustar.c

The RAM algorithm is an alternative to FARGO that uses a Riemann-based
approach for advection in the azimuthal direction. It's particularly
useful for simulations with strong shear or when the standard FARGO
algorithm may not be appropriate.

Key features:
- Riemann-based flux computation
- Handles variable velocity fields
- Can work with both linear and non-linear advection
- Better suited for certain disk-planet interaction problems

Reference: See FARGO3D documentation
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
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


class RAMAdvection:
    """
    RAM (Radial-Azimuthal Method) advection class.

    Translated from ram_*.c.

    This implements a Riemann-based advection scheme that:
    1. Computes slopes for reconstruction
    2. Computes characteristic departure points
    3. Integrates along characteristics
    4. Updates field values

    Attributes:
        slope: Slope array for reconstruction
        ustar_min: Left characteristic departure index
        phi_star_min: Left characteristic departure coordinate
    """

    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize RAM advection.

        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params

        nx, ny, nz = grid.nx, grid.ny, grid.nz

        # Get options
        self.use_donor = params.get('DONOR', False)

        # Allocate work arrays
        if HAS_TORCH and params.get('USE_GPU', False):
            device = params.get('DEVICE', 'cuda')
            self.slope = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.ustar_min = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
            self.phi_star_min = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        else:
            self.slope = np.zeros((nx, ny, nz), dtype=np.float64)
            self.ustar_min = torch.zeros((nx, ny, nz), dtype=np.float64)
            self.phi_star_min = torch.zeros((nx, ny, nz), dtype=torch.float64)

        # Grid bounds
        self.xmin = params.get('XMIN', 0.0)
        self.xmax = params.get('XMAX', 2.0 * np.pi)

    def compute_slopes(self, q):
        """
        Compute slopes for reconstruction.

        Translated from ram_plm.c - RamSlopes.

        Uses monotonized centered (MC) limiter.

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
            ip = (i + 1) % nx
            im = (i - 1) % nx

            for j in range(ny):
                for k in range(nz):
                    dqm = q[i, j, k] - q[im, j, k]
                    dqp = q[ip, j, k] - q[i, j, k]

                    if dqp * dqm <= 0.0:
                        self.slope[i, j, k] = 0.0
                    elif not self.use_donor:
                        # MC limiter: 2*dqm*dqp / (dqm + dqp)
                        self.slope[i, j, k] = 2.0 * dqp * dqm / (dqm + dqp)
                    else:
                        self.slope[i, j, k] = 0.0

    def _compute_slopes_torch(self, q):
        """PyTorch implementation of slope computation."""
        dqm = q - torch.roll(q, 1, dims=0)
        dqp = torch.roll(q, -1, dims=0) - q

        # MC limiter
        slope_mc = 2.0 * dqp * dqm / (dqm + dqp + 1e-30)

        # Zero where signs differ or donor cell
        if self.use_donor:
            self.slope = torch.zeros_like(q)
        else:
            self.slope = torch.where(dqp * dqm > 0, slope_mc, torch.zeros_like(q))

    def compute_characteristics(self, vx_med, dt):
        """
        Compute characteristic departure points.

        Translated from ram_compute_ustar.c - RamComputeUstar.

        This computes where fluid parcels originated from
        by tracing characteristics backward.

        Args:
            vx_med: Azimuthally averaged velocity (2D array)
            dt: Time step
        """
        if HAS_TORCH and isinstance(self.phi_star_min, torch.Tensor):
            self._compute_characteristics_torch(vx_med, dt)
        else:
            self._compute_characteristics_numpy(vx_med, dt)

    def _compute_characteristics_numpy(self, vx_med, dt):
        """NumPy implementation of characteristic computation."""
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz

        xmin_arr = self.grid.xmin if hasattr(self.grid, 'xmin') else np.linspace(self.xmin, self.xmax, nx + 1)
        ymed = self.grid.ymed

        coord_sys = self.grid.coordsys.name

        for i in range(nx):
            for j in range(ny):
                r = ymed[j]

                # Compute departure coordinate
                if coord_sys == "CARTESIAN":
                    phi_star = xmin_arr[i] - vx_med[j, 0] * dt
                else:
                    # In curvilinear coordinates, account for radius
                    phi_star = xmin_arr[i] - vx_med[j, 0] * dt / r

                # Apply periodicity
                while phi_star < self.xmin:
                    phi_star += (self.xmax - self.xmin)
                while phi_star > self.xmax:
                    phi_star -= (self.xmax - self.xmin)

                self.phi_star_min[i, j, :] = phi_star
                self.ustar_min[i, j, :] = int(phi_star / (self.xmax - self.xmin) * nx)

    def _compute_characteristics_torch(self, vx_med, dt):
        """PyTorch implementation of characteristic computation."""
        device = self.phi_star_min.device
        dtype = self.phi_star_min.dtype

        nx = self.grid.nx

        # Create coordinate arrays
        xmin_arr = torch.linspace(self.xmin, self.xmax, nx + 1, device=device, dtype=dtype)[:-1]  # Left edges
        ymed = torch.tensor(self.grid.ymed, device=device, dtype=dtype).view(1, -1, 1)

        coord_sys = self.grid.coordsys.name

        # Compute departure coordinate
        if coord_sys == "CARTESIAN":
            phi_star = xmin_arr.view(-1, 1, 1) - vx_med.view(1, -1, 1) * dt
        else:
            phi_star = xmin_arr.view(-1, 1, 1) - vx_med.view(1, -1, 1) * dt / ymed

        # Apply periodicity
        period = self.xmax - self.xmin
        phi_star = torch.remainder(phi_star - self.xmin, period) + self.xmin

        self.phi_star_min = phi_star
        self.ustar_min = (phi_star / period * nx).long()

    def advect_linear(self, q, dt):
        """
        Perform linear RAM advection.

        Translated from ram_advect_lin.c - AdvectRAMlin.

        Uses the departure points to integrate along characteristics.

        Args:
            q: Field to advect
            dt: Time step

        Returns:
            Advected field
        """
        if HAS_TORCH and isinstance(q, torch.Tensor):
            return self._advect_linear_torch(q, dt)
        else:
            return self._advect_linear_numpy(q, dt)

    def _advect_linear_numpy(self, q, dt):
        """NumPy implementation of linear RAM advection."""
        qs = np.zeros_like(q)
        nx, ny, nz = q.shape

        xmin_arr = self.grid.xmin if hasattr(self.grid, 'xmin') else np.linspace(self.xmin, self.xmax, nx + 1)
        xmed_arr = self.grid.xmed if hasattr(self.grid, 'xmed') else (xmin_arr[:-1] + xmin_arr[1:]) / 2
        period = self.xmax - self.xmin

        for i in range(nx):
            ip = (i + 1) % nx

            for j in range(ny):
                for k in range(nz):
                    # Get departure indices
                    id_star = int((self.phi_star_min[i, j, k] - self.xmin) / period * nx)
                    id_starp = int((self.phi_star_min[ip, j, k] - self.xmin) / period * nx)

                    umin_total = (id_starp - id_star) % nx

                    if umin_total == 0:
                        # All flux comes from one cell
                        deltax0 = self.phi_star_min[ip, j, k] - self.phi_star_min[i, j, k]
                        deltax1 = self.phi_star_min[ip, j, k] - xmed_arr[id_star]
                        deltax2 = 0.0
                        deltax3 = 0.0
                        deltax4 = 0.0
                    else:
                        deltax0 = xmin_arr[id_star + 1] - self.phi_star_min[i, j, k]
                        deltax1 = xmin_arr[id_star + 1] - xmed_arr[id_star]
                        deltax2 = self.phi_star_min[ip, j, k] - xmin_arr[id_starp]
                        deltax3 = self.phi_star_min[ip, j, k] - xmed_arr[id_starp]
                        deltax4 = xmin_arr[id_starp] - xmed_arr[id_starp]

                    deltax = self.phi_star_min[i, j, k] - xmed_arr[id_star]

                    # Compute integral
                    l_star = id_star + j * nx + k * nx * ny
                    l_starp = id_starp + j * nx + k * nx * ny

                    integral = q[id_star, j, k] * deltax0
                    integral += 0.5 * self.slope[id_star, j, k] * (deltax1**2 - deltax**2)

                    integral += q[id_starp, j, k] * deltax2
                    integral += 0.5 * self.slope[id_starp, j, k] * (deltax3**2 - deltax4**2)

                    # Add contributions from intermediate cells
                    for m in range(id_star + 1, id_starp):
                        m_idx = m % nx
                        integral += q[m_idx, j, k] * (xmin_arr[m_idx + 1] - xmin_arr[m_idx])

                    qs[i, j, k] = integral / (xmin_arr[i + 1] - xmin_arr[i])

        return qs

    def _advect_linear_torch(self, q, dt):
        """PyTorch implementation of linear RAM advection."""
        device = q.device
        dtype = q.dtype
        nx, ny, nz = q.shape

        # Simplified implementation using rolled arrays
        period = self.xmax - self.xmin

        # Get departure indices
        id_star = (self.ustar_min.float() / nx * (self.xmax - self.xmin) + self.xmin).long()

        # Compute upwind values (simplified)
        qs = torch.zeros_like(q)

        for shift in range(-2, 3):
            q_shifted = torch.roll(q, shift, dims=0)
            mask = (self.ustar_min == (torch.arange(nx, device=device).view(-1, 1, 1) + shift) % nx)
            qs = torch.where(mask, q_shifted, qs)

        return qs

    def advect(self, q, vx_med, dt):
        """
        Perform full RAM advection.

        Args:
            q: Field to advect
            vx_med: Azimuthally averaged velocity (2D array)
            dt: Time step

        Returns:
            Advected field
        """
        # Step 1: Compute slopes
        self.compute_slopes(q)

        # Step 2: Compute characteristics
        self.compute_characteristics(vx_med, dt)

        # Step 3: Advect using linear method
        return self.advect_linear(q, dt)


def ram_advection_step(
    q,
    vx_med,
    dt: float,
    grid: 'Grid',
    params: dict,
) -> np.ndarray:
    """
    Perform one RAM advection step.

    Args:
        q: Field to advect
        vx_med: Azimuthally averaged velocity (2D array)
        dt: Time step
        grid: Grid object
        params: Simulation parameters

    Returns:
        Advected field
    """
    ram = RAMAdvection(grid, params)
    return ram.advect(q, vx_med, dt)


def ram_slopes_gpu(q, slope, use_donor):
    """
    PyTorch vectorized RAM slope computation for GPU.

    Uses torch.vstack for efficient difference stacking.
    """
    # Compute differences with periodic boundary handling
    dqm = q - torch.roll(q, 1, dims=0)  # q[i] - q[i-1]
    dqp = torch.roll(q, -1, dims=0) - q  # q[i+1] - q[i]

    # MC limiter: 2*dqm*dqp / (dqm + dqp)
    slope_mc = 2.0 * dqp * dqm / (dqm + dqp + 1e-30)

    # Zero where signs differ or donor cell
    if use_donor:
        slope.fill_(0)
    else:
        slope.copy_(torch.where(dqp * dqm > 0, slope_mc, torch.zeros_like(slope)))


def ram_characteristics_gpu(phi_star_min, ustar_min, xmin_arr, vx_med, ymed, dt, xmin, xmax, is_cartesian):
    """
    PyTorch vectorized characteristic computation for GPU.

    Uses torch.vstack for coordinate stacking.
    """
    device = phi_star_min.device
    dtype = phi_star_min.dtype
    nx, ny, nz = phi_star_min.shape

    period = xmax - xmin

    # Create coordinate tensors
    xmin_t = torch.tensor(xmin_arr, device=device, dtype=dtype).view(-1, 1, 1)
    ymed_t = torch.tensor(ymed, device=device, dtype=dtype).view(1, -1, 1)
    vx_med_t = torch.tensor(vx_med, device=device, dtype=dtype).view(1, -1, 1)

    # Compute departure coordinate
    if is_cartesian:
        phi_star = xmin_t - vx_med_t * dt
    else:
        phi_star = xmin_t - vx_med_t * dt / ymed_t

    # Apply periodicity using torch.remainder
    phi_star = torch.remainder(phi_star - xmin, period) + xmin

    phi_star_min.copy_(phi_star)
    ustar_min.copy_((phi_star / period * nx).long())


@jit(nopython=True, parallel=True)
def ram_slopes_kernel(q, slope, nx, ny, nz, use_donor):
    """JIT-compiled kernel for RAM slope computation (CPU fallback)."""
    for i in prange(1, nx - 1):
        ip = i + 1
        im = i - 1
        if ip >= nx:
            ip = ip - nx
        if im < 0:
            im = im + nx

        for j in prange(ny):
            for k in prange(nz):
                dqm = q[i, j, k] - q[im, j, k]
                dqp = q[ip, j, k] - q[i, j, k]

                if dqp * dqm <= 0.0:
                    slope[i, j, k] = 0.0
                elif not use_donor:
                    slope[i, j, k] = 2.0 * dqp * dqm / (dqm + dqp)
                else:
                    slope[i, j, k] = 0.0


@jit(nopython=True, parallel=True)
def ram_characteristics_kernel(phi_star_min, ustar_min, xmin_arr, vx_med, ymed, dt, nx, ny, nz, xmin, xmax, is_cartesian):
    """JIT-compiled kernel for characteristic computation (CPU fallback)."""
    period = xmax - xmin

    for i in prange(nx):
        for j in prange(ny):
            r = ymed[j]

            for k in prange(nz):
                if is_cartesian:
                    phi_star = xmin_arr[i] - vx_med[j, 0] * dt
                else:
                    phi_star = xmin_arr[i] - vx_med[j, 0] * dt / r

                # Periodicity
                while phi_star < xmin:
                    phi_star += period
                while phi_star > xmax:
                    phi_star -= period

                phi_star_min[i, j, k] = phi_star
                ustar_min[i, j, k] = int((phi_star - xmin) / period * nx)