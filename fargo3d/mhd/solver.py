"""
MHD solver module for FARGO3D Python.

Translated from: mhd.c, fargo_mhd.c

This module implements the MHD solver for magnetohydrodynamic simulations.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from numba import jit, prange

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class MHDSolver:
    """
    MHD solver class.
    
    Translated from mhd.c.
    
    This class handles the evolution of magnetic fields in MHD simulations.
    """
    
    def __init__(self, grid: 'Grid', params: dict):
        """
        Initialize MHD solver.
        
        Args:
            grid: Grid object
            params: Simulation parameters
        """
        self.grid = grid
        self.params = params
        
        # MHD fields
        self.bx: Optional[np.ndarray] = None
        self.by: Optional[np.ndarray] = None
        self.bz: Optional[np.ndarray] = None
        
        # EMF fields
        self.emfx: Optional[np.ndarray] = None
        self.emfy: Optional[np.ndarray] = None
        self.emfz: Optional[np.ndarray] = None
        
        # Current density
        self.jx: Optional[np.ndarray] = None
        self.jy: Optional[np.ndarray] = None
        self.jz: Optional[np.ndarray] = None
        
        # Non-ideal MHD coefficients
        self.eta_ohm: float = params.get('ETAOHM', 0.0)
        self.eta_hall: float = params.get('ETAHALL', 0.0)
        self.eta_ad: float = params.get('ETAAD', 0.0)
        
        # Initialize fields
        self._init_fields()
    
    def _init_fields(self):
        """Initialize MHD fields."""
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        
        # Magnetic field components (face-centered)
        self.bx = np.zeros((nx + 1, ny, nz))
        self.by = np.zeros((nx, ny + 1, nz))
        self.bz = np.zeros((nx, ny, nz + 1))
        
        # EMF components (edge-centered)
        self.emfx = np.zeros((nx, ny + 1, nz + 1))
        self.emfy = np.zeros((nx + 1, ny, nz + 1))
        self.emfz = np.zeros((nx + 1, ny + 1, nz))
        
        # Current density
        self.jx = np.zeros((nx, ny + 1, nz + 1))
        self.jy = np.zeros((nx + 1, ny, nz + 1))
        self.jz = np.zeros((nx + 1, ny + 1, nz))
    
    def init_field(
        self,
        bx0: float = 0.0,
        by0: float = 0.0,
        bz0: float = 0.0,
        field_type: str = 'uniform',
    ):
        """
        Initialize magnetic field.
        
        Args:
            bx0: Initial Bx value
            by0: Initial By value
            bz0: Initial Bz value
            field_type: Type of field ('uniform', 'toroidal', 'poloidal')
        """
        if field_type == 'uniform':
            self.bx.fill(bx0)
            self.by.fill(by0)
            self.bz.fill(bz0)
        
        elif field_type == 'toroidal':
            # Toroidal field: B_phi = B0 * (r/r0)^(-q)
            for j in range(self.grid.ny):
                r = self.grid.ymed[j]
                bphi = by0 * r ** (-0.5)  # Standard scaling
                self.by[:, j, :] = bphi
        
        elif field_type == 'poloidal':
            # Poloidal field: vertical component
            self.bz.fill(bz0)
    
    def step(
        self,
        fluid: 'Fluid',
        dt: float,
    ):
        """
        Perform one MHD step.
        
        Translated from mhd.c - ComputeMHD function.
        
        Args:
            fluid: Fluid object
            dt: Time step
        """
        # Compute current density
        self._compute_current()
        
        # Compute EMF
        self._compute_emf(fluid)
        
        # Update magnetic field
        self._update_b(dt)
        
        # Compute Lorentz force
        self._compute_lorentz(fluid)
    
    def _compute_current(self):
        """Compute current density J = curl(B)."""
        from .current import compute_current_density
        
        compute_current_density(
            self.bx, self.by, self.bz,
            self.jx, self.jy, self.jz,
            self.grid,
        )
    
    def _compute_emf(self, fluid: 'Fluid'):
        """Compute electromotive force."""
        from .emf import compute_emf
        
        compute_emf(
            fluid.vx.data, fluid.vy.data, fluid.vz.data,
            self.bx, self.by, self.bz,
            self.emfx, self.emfy, self.emfz,
            self.grid,
        )
    
    def _update_b(self, dt: float):
        """Update magnetic field using Faraday's law."""
        from .emf import integrate_emf
        
        integrate_emf(
            self.bx, self.by, self.bz,
            self.emfx, self.emfy, self.emfz,
            self.grid,
            dt,
        )
    
    def _compute_lorentz(self, fluid: 'Fluid'):
        """Compute Lorentz force on fluid."""
        from .lorentz import compute_lorentz_force
        
        compute_lorentz_force(
            self.jx, self.jy, self.jz,
            self.bx, self.by, self.bz,
            fluid.vx.data, fluid.vy.data, fluid.vz.data,
            self.grid,
        )
    
    def get_divergence(self) -> np.ndarray:
        """
        Compute divergence of B.
        
        Returns:
            Divergence field
        """
        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        
        div_b = np.zeros((nx, ny, nz))
        
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # div(B) = dBx/dx + dBy/dy + dBz/dz
                    dbx = self.bx[i + 1, j, k] - self.bx[i, j, k]
                    dby = self.by[i, j + 1, k] - self.by[i, j, k]
                    dbz = self.bz[i, j, k + 1] - self.bz[i, j, k]
                    
                    dx = self.grid.dx[i]
                    dy = self.grid.dy[j]
                    dz = self.grid.dz[k]
                    
                    div_b[i, j, k] = dbx / dx + dby / dy + dbz / dz
        
        return div_b


def compute_mhd_step(
    fluid: 'Fluid',
    mhd_solver: MHDSolver,
    grid: 'Grid',
    dt: float,
):
    """
    Perform one MHD step.
    
    Args:
        fluid: Fluid object
        mhd_solver: MHDSolver object
        grid: Grid object
        dt: Time step
    """
    mhd_solver.step(fluid, dt)


@jit(nopython=True, parallel=True)
def compute_divergence_kernel(
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    div_b: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
):
    """
    JIT-compiled kernel for computing magnetic field divergence.
    """
    for i in prange(nx):
        for j in prange(ny):
            for k in prange(nz):
                dbx = bx[i + 1, j, k] - bx[i, j, k]
                dby = by[i, j + 1, k] - by[i, j, k]
                dbz = bz[i, j, k + 1] - bz[i, j, k]
                
                div_b[i, j, k] = dbx / dx[i] + dby / dy[j] + dbz / dz[k]