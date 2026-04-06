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
        """
        NumPy implementation of shift.
        
        CRITICAL: This now matches FARGO3D's advect_shift.c exactly:
        - Shift ALL cells in X (including ghost cells)
        - itarget wraps to [NGHX, NX+NGHX) range
        - nshift is applied per (j, k) across the full YZ domain
        """
        field_new = field.copy()
        size_x, size_y, size_z = field.shape
        nx = self.nx
        nghx = self.nghx

        if nshift.shape == field.shape[1:]:
            # nshift covers full YZ domain (including ghosts) - this is what FARGO3D uses
            ny_work, nz_work = nshift.shape
            j_offset = 0
            k_offset = 0
        elif nshift.shape == (self.ny, self.nz):
            # nshift covers only active YZ - extend to full domain by copying boundary values
            # This ensures ghost Y/Z cells get the same shift as their nearest active cell
            ny_work, nz_work = nshift.shape
            j_offset = self.nghy
            k_offset = self.nghz
        else:
            raise ValueError(
                f"nshift shape {nshift.shape} does not match field Y/Z shape {field.shape[1:]} "
                f"or active shape {(self.ny, self.nz)}"
            )

        # FARGO3D advect_shift.c: loop over ALL cells including ghosts
        for j in range(size_y):
            for k in range(size_z):
                # Get shift value for this (j, k)
                if nshift.shape == field.shape[1:]:
                    shift = nshift[j, k]
                else:
                    # Map to active YZ region
                    jj = min(max(j - j_offset, 0), ny_work - 1)
                    kk = min(max(k - k_offset, 0), nz_work - 1)
                    shift = nshift[jj, kk]

                if shift != 0:
                    # FARGO3D: for each i, compute itarget = i - nshift
                    # Then wrap itarget to [NGHX, NX+NGHX)
                    for i in range(size_x):
                        itarget = i - shift
                        # Wrap to active X range (this is FARGO3D's while loop logic)
                        while itarget < nghx:
                            itarget += nx
                        while itarget >= nx + nghx:
                            itarget -= nx
                        field_new[i, j, k] = field[itarget, j, k]

        np.copyto(field, field_new)
    
    def _shift_torch(self, field, nshift):
        """
        PyTorch implementation of shift.
        
        CRITICAL: This now matches FARGO3D's advect_shift.c exactly:
        - Shift ALL cells in X (including ghost cells)
        - itarget wraps to [NGHX, NX+NGHX) range
        - nshift is applied per (j, k) across the full YZ domain
        """
        field_new = field.clone()
        size_x, size_y, size_z = field.shape
        nx = self.nx
        nghx = self.nghx

        if tuple(nshift.shape) == tuple(field.shape[1:]):
            # nshift covers full YZ domain (including ghosts)
            ny_work, nz_work = nshift.shape
            j_offset = 0
            k_offset = 0
        elif tuple(nshift.shape) == (self.ny, self.nz):
            # nshift covers only active YZ
            ny_work, nz_work = nshift.shape
            j_offset = self.nghy
            k_offset = self.nghz
        else:
            raise ValueError(
                f"nshift shape {tuple(nshift.shape)} does not match field Y/Z shape {tuple(field.shape[1:])} "
                f"or active shape {(self.ny, self.nz)}"
            )

        # FARGO3D advect_shift.c: loop over ALL cells including ghosts
        for j in range(size_y):
            for k in range(size_z):
                # Get shift value for this (j, k)
                if tuple(nshift.shape) == tuple(field.shape[1:]):
                    shift = nshift[j, k].item()
                else:
                    # Map to active YZ region
                    jj = min(max(j - j_offset, 0), ny_work - 1)
                    kk = min(max(k - k_offset, 0), nz_work - 1)
                    shift = nshift[jj, kk].item()

                if shift != 0:
                    # FARGO3D: for each i, compute itarget = i - nshift
                    # Then wrap itarget to [NGHX, NX+NGHX)
                    for i in range(size_x):
                        itarget = i - shift
                        # Wrap to active X range
                        while itarget < nghx:
                            itarget += nx
                        while itarget >= nx + nghx:
                            itarget -= nx
                        field_new[i, j, k] = field[itarget, j, k]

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
            dx_full = torch.as_tensor(self.grid.dx, device=device, dtype=dtype).view(-1, 1, 1)
            nx = self.nx
            if len(self.grid.dx) >= getattr(self, 'nghx', 0) + nx:
                dx_full = dx_full[getattr(self, 'nghx', 0):getattr(self, 'nghx', 0) + nx]
            else:
                dx_full = dx_full[:nx]

            r = torch.as_tensor(ymed, device=device, dtype=dtype).view(-1, 1)
            if self.grid.coordsys.name == "SPHERICAL":
                theta = torch.as_tensor(zmed, device=device, dtype=dtype).view(1, -1)
                zone_size_x_yz = r * torch.sin(theta)
            elif self.grid.coordsys.name == "CYLINDRICAL":
                zone_size_x_yz = r
            else:
                zone_size_x_yz = torch.ones((ny_work, nz_work), device=device, dtype=dtype)

            zone_size_x_full = dx_full * zone_size_x_yz.view(1, ny_work, nz_work)
            ntilde_full = vx_med.view(1, ny_work, nz_work) * dt / zone_size_x_full
            nround_full = torch.floor(ntilde_full + 0.5)
            nshift.copy_(nround_full[0].to(torch.int32))
            return nshift

        nghx = getattr(self, 'nghx', 0)
        dx_full = np.asarray(self.grid.dx, dtype=np.float64)
        if len(dx_full) >= nghx + self.nx:
            dx_full = dx_full[nghx:nghx + self.nx]
        else:
            dx_full = dx_full[:self.nx]

        if self.grid.coordsys.name == "SPHERICAL":
            zone_size_x_yz = np.asarray(ymed, dtype=np.float64).reshape(-1, 1) * np.sin(np.asarray(zmed, dtype=np.float64).reshape(1, -1))
        elif self.grid.coordsys.name == "CYLINDRICAL":
            zone_size_x_yz = np.asarray(ymed, dtype=np.float64).reshape(-1, 1)
        else:
            zone_size_x_yz = np.ones((ny_work, nz_work), dtype=np.float64)

        zone_size_x_full = dx_full.reshape(self.nx, 1, 1) * zone_size_x_yz.reshape(1, ny_work, nz_work)
        ntilde_full = vx_med.reshape(1, ny_work, nz_work) * dt / zone_size_x_full
        nshift[...] = np.floor(ntilde_full[0] + 0.5).astype(np.int32)
        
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
