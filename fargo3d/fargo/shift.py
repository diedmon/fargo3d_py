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
        
        for j in range(self.ny):
            for k in range(self.nz):
                shift = nshift[j, k]
                
                if shift != 0:
                    # Roll in X direction (periodic)
                    field_new[:, j, k] = np.roll(field[:, j, k], -shift)
        
        np.copyto(field, field_new)
    
    def _shift_torch(self, field, nshift):
        """PyTorch implementation of shift."""
        field_new = field.clone()
        
        for j in range(self.ny):
            for k in range(self.nz):
                shift = nshift[j, k].item()
                
                if shift != 0:
                    field_new[:, j, k] = torch.roll(field[:, j, k], -shift)
        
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
        if HAS_TORCH and isinstance(vx_med, torch.Tensor):
            nshift = torch.zeros((self.ny, self.nz), dtype=torch.int32, device=vx_med.device)
        else:
            nshift = np.zeros((self.ny, self.nz), dtype=np.int32)
        
        dx = self.grid.dx[0]
        
        for j in range(self.ny):
            # Account for radial dependence
            if hasattr(self.grid, 'ymed'):
                r = self.grid.ymed[j]
                dx_physical = dx * r
            else:
                dx_physical = dx
            
            for k in range(self.nz):
                shift = int(vx_med[j, k] * dt / dx_physical)
                nshift[j, k] = shift
        
        return nshift


@jit(nopython=True, parallel=True)
def shift_field_kernel(
    field: np.ndarray,
    nshift: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for shift advection.
    
    This kernel shifts each (j, k) slice of the field by the
    specified number of cells in the X direction.
    """
    field_new = field.copy()
    
    for j in prange(ny):
        for k in range(nz):
            shift = nshift[j, k]
            
            if shift > 0:
                # Shift right (positive velocity)
                for i in range(nx):
                    i_src = (i + shift) % nx
                    field_new[i, j, k] = field[i_src, j, k]
            elif shift < 0:
                # Shift left (negative velocity)
                for i in range(nx):
                    i_src = (i + shift + nx) % nx
                    field_new[i, j, k] = field[i_src, j, k]
    
    # Copy back
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                field[i, j, k] = field_new[i, j, k]


@jit(nopython=True, parallel=True)
def compute_shift_amount_kernel(
    vx_med: np.ndarray,
    nshift: np.ndarray,
    dx: float,
    dt: float,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for computing shift amounts.
    """
    for j in prange(ny):
        for k in range(nz):
            shift = int(vx_med[j, k] * dt / dx)
            nshift[j, k] = shift