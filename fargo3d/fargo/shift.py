"""
Shift advection module for FARGO3D Python.

Translated from: advect_shift.c

This module handles the shift operation in the FARGO algorithm,
which is the key to efficient advection in rotating frames.
"""

import numpy as np
from typing import TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class AdvectShift:
    """
    Class for performing shift advection.
    
    Translated from advect_shift.c.
    
    The shift operation is the core of the FARGO algorithm:
    instead of advecting with a uniform velocity using a standard
    scheme, we simply shift the array by an integer number of cells.
    """
    
    def __init__(self, grid: 'Grid'):
        """
        Initialize shift advection.
        
        Args:
            grid: Grid object
        """
        self.grid = grid
        self.nx = grid.nx
        self.ny = grid.ny
        self.nz = grid.nz
        self.nghx = getattr(grid, 'nghx', 0)
        self.nghy = getattr(grid, 'nghy', 0)
        self.nghz = getattr(grid, 'nghz', 0)
    
    def __call__(self, field: np.ndarray, nshift: np.ndarray):
        """
        Perform shift advection.
        
        Args:
            field: 3D field to shift
            nshift: Integer shift amounts (2D array)
        """
        self.shift(field, nshift)
    
    def shift(self, field: np.ndarray, nshift: np.ndarray):
        """
        Shift field in X direction.
        
        Args:
            field: 3D field to shift
            nshift: Integer shift amounts (2D array)
        """
        if HAS_TORCH and isinstance(field, torch.Tensor):
            self._shift_torch(field, nshift)
        else:
            self._shift_numpy(field, nshift)
    
    def _shift_numpy(self, field: np.ndarray, nshift: np.ndarray):
        """NumPy implementation of shift."""
        field_new = field.copy()
        x_start = self.nghx
        x_stop = self.nghx + self.nx

        if nshift.shape == field.shape[1:]:
            y_start = 0
            z_start = 0
            ny_work, nz_work = nshift.shape
        elif nshift.shape == (self.ny, self.nz):
            y_start = self.nghy
            z_start = self.nghz
            ny_work, nz_work = nshift.shape
        else:
            raise ValueError(
                f"nshift shape {nshift.shape} does not match field Y/Z shape {field.shape[1:]} "
                f"or active shape {(self.ny, self.nz)}"
            )

        for j in range(ny_work):
            for k in range(nz_work):
                shift = nshift[j, k]

                if shift != 0:
                    # Match FARGO3D advect_shift.c: output[i] = input[i-nshift]
                    jj = y_start + j
                    kk = z_start + k
                    field_new[x_start:x_stop, jj, kk] = np.roll(field[x_start:x_stop, jj, kk], shift)

        np.copyto(field, field_new)
    
    def _shift_torch(self, field, nshift):
        """PyTorch implementation of shift."""
        field_new = field.clone()
        x_start = self.nghx
        x_stop = self.nghx + self.nx

        if tuple(nshift.shape) == tuple(field.shape[1:]):
            y_start = 0
            z_start = 0
            ny_work, nz_work = nshift.shape
        elif tuple(nshift.shape) == (self.ny, self.nz):
            y_start = self.nghy
            z_start = self.nghz
            ny_work, nz_work = nshift.shape
        else:
            raise ValueError(
                f"nshift shape {tuple(nshift.shape)} does not match field Y/Z shape {tuple(field.shape[1:])} "
                f"or active shape {(self.ny, self.nz)}"
            )

        for j in range(ny_work):
            for k in range(nz_work):
                shift = nshift[j, k].item()

                if shift != 0:
                    jj = y_start + j
                    kk = z_start + k
                    field_new[x_start:x_stop, jj, kk] = torch.roll(field[x_start:x_stop, jj, kk], shift)

        field.copy_(field_new)
    
    def compute_nshift(
        self,
        vx_med: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """
        Compute number of cells to shift.
        
        Args:
            vx_med: Azimuthal average of velocity (2D)
            dt: Time step
        
        Returns:
            Integer array of shift amounts
        """
        ny_work, nz_work = vx_med.shape

        if HAS_TORCH and isinstance(vx_med, torch.Tensor):
            nshift = torch.zeros((ny_work, nz_work), dtype=torch.int32, device=vx_med.device)
            dtype = vx_med.dtype
            device = vx_med.device
        else:
            nshift = np.zeros((ny_work, nz_work), dtype=np.int32)

        dx = self.grid.dx[0]

        if len(self.grid.ymed) == ny_work:
            ymed = self.grid.ymed
        elif ny_work == self.ny and len(self.grid.ymed) >= self.nghy + self.ny:
            ymed = self.grid.ymed[self.nghy:self.nghy + self.ny]
        else:
            raise ValueError(
                f"vx_med Y size {ny_work} is incompatible with grid ymed size {len(self.grid.ymed)} "
                f"and active size {self.ny}"
            )

        if len(self.grid.zmed) == nz_work:
            zmed = self.grid.zmed
        elif nz_work == self.nz and len(self.grid.zmed) >= self.nghz + self.nz:
            zmed = self.grid.zmed[self.nghz:self.nghz + self.nz]
        else:
            raise ValueError(
                f"vx_med Z size {nz_work} is incompatible with grid zmed size {len(self.grid.zmed)} "
                f"and active size {self.nz}"
            )

        if HAS_TORCH and isinstance(vx_med, torch.Tensor):
            r = torch.as_tensor(ymed, device=device, dtype=dtype).view(-1, 1)
            if self.grid.coordsys.name == "SPHERICAL":
                theta = torch.as_tensor(zmed, device=device, dtype=dtype).view(1, -1)
                zone_size_x = dx * r * torch.sin(theta)
            elif self.grid.coordsys.name == "CYLINDRICAL":
                zone_size_x = dx * r
            else:
                zone_size_x = torch.full((ny_work, nz_work), dx, device=device, dtype=dtype)

            ntilde = vx_med * dt / zone_size_x
            nshift.copy_(torch.floor(ntilde + 0.5).to(torch.int32))
            return nshift

        for j in range(ny_work):
            if self.grid.coordsys.name in ("SPHERICAL", "CYLINDRICAL"):
                r = ymed[j]
            else:
                r = 1.0

            for k in range(nz_work):
                if self.grid.coordsys.name == "SPHERICAL":
                    zone_size_x = dx * r * np.sin(zmed[k])
                elif self.grid.coordsys.name == "CYLINDRICAL":
                    zone_size_x = dx * r
                else:
                    zone_size_x = dx

                ntilde = vx_med[j, k] * dt / zone_size_x
                nshift[j, k] = int(np.floor(ntilde + 0.5))
        
        return nshift


@jit(nopython=True, parallel=True)
def shift_field_kernel(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    nghx: int,
):
    """
    JIT-compiled kernel for shift advection.
    
    This kernel shifts each (j, k) slice of the field by the
    specified number of cells in the X direction.
    """
    field_new = field.copy()
    x_start = nghx
    x_stop = nghx + nx
    
    for j in prange(ny):
        for k in range(nz):
            shift = nshift[j, k]
            
            if shift != 0:
                for ia in range(nx):
                    i_src = (ia - shift) % nx
                    field_new[x_start + ia, j, k] = field[x_start + i_src, j, k]
    
    # Copy back
    for i in prange(x_start, x_stop):
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field_new[i, j, k]


@jit(nopython=True, parallel=True)
def compute_shift_amount_kernel(
    vx_med: np.ndarray,
    nshift: np.ndarray,
    zone_size_x: np.ndarray,
    dt: float,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for computing shift amounts with the exact
    FARGO3D rounding rule: floor(ntilde + 0.5).
    """
    for j in prange(ny):
        for k in range(nz):
            ntilde = vx_med[j, k] * dt / zone_size_x[j, k]
            nshift[j, k] = int(np.floor(ntilde + 0.5))
