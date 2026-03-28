"""
Azimuthal averaging module for FARGO3D Python.

Translated from: compute_vmed.c, Compute_Mean.c

This module handles the computation of azimuthal averages, which is
essential for the FARGO algorithm.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class ComputeVmed:
    """
    Class for computing azimuthal averages.
    
    Translated from compute_vmed.c.
    """
    
    def __init__(self, grid: 'Grid'):
        """
        Initialize the azimuthal averaging.
        
        Args:
            grid: Grid object
        """
        self.grid = grid
    
    def __call__(self, field: np.ndarray) -> np.ndarray:
        """
        Compute azimuthal average of a field.
        
        Args:
            field: 3D field array
        
        Returns:
            2D array of azimuthal averages
        """
        return self.compute(field)
    
    def compute(self, field: np.ndarray) -> np.ndarray:
        """
        Compute azimuthal average.
        
        Args:
            field: 3D field array
        
        Returns:
            2D array of azimuthal averages
        """
        nx, ny, nz = field.shape
        
        if HAS_TORCH and isinstance(field, torch.Tensor):
            return torch.mean(field, dim=0)
        else:
            return np.mean(field, axis=0)
    
    def compute_weighted(
        self,
        field: np.ndarray,
        weight: np.ndarray,
    ) -> np.ndarray:
        """
        Compute weighted azimuthal average.
        
        Args:
            field: 3D field array
            weight: 3D weight array (e.g., density)
        
        Returns:
            2D array of weighted averages
        """
        if HAS_TORCH and isinstance(field, torch.Tensor):
            numerator = torch.sum(weight * field, dim=0)
            denominator = torch.sum(weight, dim=0) + 1e-30
            return numerator / denominator
        else:
            numerator = np.sum(weight * field, axis=0)
            denominator = np.sum(weight, axis=0) + 1e-30
            return numerator / denominator


@jit(nopython=True, parallel=True)
def compute_mean_x_kernel(
    field: np.ndarray,
    result: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for computing mean in X direction.
    """
    for j in prange(ny):
        for k in range(nz):
            total = 0.0
            for i in range(nx):
                total += field[i, j, k]
            result[j, k] = total / nx


@jit(nopython=True, parallel=True)
def compute_weighted_mean_x_kernel(
    field: np.ndarray,
    weight: np.ndarray,
    result: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for computing weighted mean in X direction.
    """
    for j in prange(ny):
        for k in range(nz):
            numerator = 0.0
            denominator = 0.0
            for i in range(nx):
                w = weight[i, j, k]
                numerator += w * field[i, j, k]
                denominator += w
            if denominator > 1e-30:
                result[j, k] = numerator / denominator
            else:
                result[j, k] = 0.0