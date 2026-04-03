"""
Grid module for FARGO3D Python.

Translated from: mesh.c, define.h, structs.h (Grid structure)

This module defines the Grid class which handles:
- Coordinate system setup (Cartesian, Cylindrical, Spherical)
- Grid spacing and cell positions
- Surface and volume calculations
- Ghost cell parameters
"""

import numpy as np
from enum import Enum
from typing import Optional, Tuple


class CoordinateSystem(Enum):
    """Coordinate system types supported by FARGO3D."""
    CARTESIAN = "cartesian"
    CYLINDRICAL = "cylindrical"
    SPHERICAL = "spherical"


class Grid:
    """
    Grid class for FARGO3D simulations.
    
    Translated from struct grid in structs.h and mesh.c.
    
    The grid stores all relevant information about the computational mesh:
    - Dimensions (nx, ny, nz)
    - Cell positions (xmin, ymin, zmin, xmed, ymed, zmed)
    - Cell sizes and surfaces
    - Ghost cell parameters
    
    Attributes:
        nx: Number of cells in X direction (azimuthal in cylindrical/spherical)
        ny: Number of cells in Y direction (radial in cylindrical/spherical)
        nz: Number of cells in Z direction (vertical in cylindrical, polar in spherical)
        coordsys: Coordinate system type
        xmin: Array of X cell boundaries
        ymin: Array of Y cell boundaries
        zmin: Array of Z cell boundaries
        xmed: Array of X cell centers
        ymed: Array of Y cell centers
        zmed: Array of Z cell centers
    """
    
    def __init__(
        self,
        nx: int = 1,
        ny: int = 1,
        nz: int = 1,
        coordsys: CoordinateSystem = CoordinateSystem.CYLINDRICAL,
        xmin: Optional[np.ndarray] = None,
        ymin: Optional[np.ndarray] = None,
        zmin: Optional[np.ndarray] = None,
        xmin_val: Optional[float] = None,
        ymin_val: Optional[float] = None,
        zmin_val: Optional[float] = None,
        xmax: Optional[float] = None,
        ymax: Optional[float] = None,
        zmax: Optional[float] = None,
        spacing_x: str = "uniform",
        spacing_y: str = "uniform",
        spacing_z: str = "uniform",
        nghx: int = 0,
        nghy: int = 3,
        nghz: int = 3,
        log_grid: bool = False,
    ):
        """
        Initialize the grid.

        Args:
            nx: Number of cells in X direction
            ny: Number of cells in Y direction
            nz: Number of cells in Z direction
            coordsys: Coordinate system type
            xmin: Pre-defined X boundary array (optional)
            ymin: Pre-defined Y boundary array (optional)
            zmin: Pre-defined Z boundary array (optional)
            xmin_val: Minimum X value (if xmin array not provided)
            ymin_val: Minimum Y value (if ymin array not provided)
            zmin_val: Minimum Z value (if zmin array not provided)
            xmax: Maximum X value (if xmin not provided)
            ymax: Maximum Y value (if ymin not provided)
            zmax: Maximum Z value (if zmin not provided)
            spacing_x: Spacing type for X ('uniform', 'log')
            spacing_y: Spacing type for Y ('uniform', 'log')
            spacing_z: Spacing type for Z ('uniform', 'log')
            nghx: Number of ghost cells in X
            nghy: Number of ghost cells in Y
            nghz: Number of ghost cells in Z
            log_grid: Whether to use logarithmic spacing
        """
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.coordsys = coordsys
        self.spacing_x = spacing_x
        self.spacing_y = spacing_y
        self.spacing_z = spacing_z
        self.nghx = nghx
        self.nghy = nghy
        self.nghz = nghz
        self.log_grid = log_grid
        
        # Grid indices for domain decomposition (MPI)
        self.j = 0  # Global index in X
        self.k = 0  # Global index in Y
        self.stride = nx  # Stride for 2D slices
        self.pitch = nx   # Pitch for memory alignment
        
        # Initialize cell boundaries
        self._init_boundaries(xmin, ymin, zmin, xmin_val, ymin_val, zmin_val, xmax, ymax, zmax)
        
        # Initialize cell centers
        self._init_centers()
        
        # Initialize cell sizes and surfaces
        self._init_sizes()
        
        # Initialize volumes
        self._init_volumes()
    
    def _init_boundaries(
        self,
        xmin: Optional[np.ndarray],
        ymin: Optional[np.ndarray],
        zmin: Optional[np.ndarray],
        xmin_val: Optional[float],
        ymin_val: Optional[float],
        zmin_val: Optional[float],
        xmax: Optional[float],
        ymax: Optional[float],
        zmax: Optional[float],
    ):
        """Initialize cell boundary arrays."""
        # X boundaries (azimuthal angle in cylindrical/spherical)
        if xmin is not None:
            self.xmin = xmin.copy()
        else:
            # Use provided xmin_val, or appropriate defaults
            if self.coordsys == CoordinateSystem.CARTESIAN:
                x0 = xmin_val if xmin_val is not None else 0.0
                x1 = xmax if xmax is not None else 1.0
            else:
                # For cylindrical/spherical: default to -pi to pi for full disk
                x0 = xmin_val if xmin_val is not None else -np.pi
                x1 = xmax if xmax is not None else np.pi

            if self.spacing_x == "uniform":
                self.xmin = np.linspace(x0, x1, self.nx + 1)
            elif self.spacing_x == "log":
                self.xmin = np.logspace(np.log10(abs(x0) + 1e-10), np.log10(x1), self.nx + 1)

        # Y boundaries (radial in cylindrical/spherical)
        if ymin is not None:
            self.ymin = ymin.copy()
        else:
            y0 = ymin_val if ymin_val is not None else 0.1  # Default inner radius
            y1 = ymax if ymax is not None else 2.0

            if self.log_grid or self.spacing_y == "log":
                self.ymin = np.logspace(np.log10(y0), np.log10(y1), self.ny + 1)
            else:
                self.ymin = np.linspace(y0, y1, self.ny + 1)

        # Z boundaries (vertical in cylindrical, polar in spherical)
        if zmin is not None:
            self.zmin = zmin.copy()
        else:
            if self.coordsys == CoordinateSystem.SPHERICAL:
                z0 = zmin_val if zmin_val is not None else 0.0  # Polar angle
                z1 = zmax if zmax is not None else np.pi
            else:
                z0 = zmin_val if zmin_val is not None else -0.5  # Vertical extent
                z1 = zmax if zmax is not None else 0.5

            if self.spacing_z == "uniform":
                self.zmin = np.linspace(z0, z1, self.nz + 1)
            elif self.spacing_z == "log":
                self.zmin = np.logspace(np.log10(abs(z0) + 1e-10), np.log10(abs(z1)), self.nz + 1)
        
        # Include ghost cells
        # Ghost cells are on BOTH sides (left and right) for each dimension
        # Field arrays have shape (nx + 2*nghx, ny + 2*nghy, nz + 2*nghz)
        if self.nghx > 0:
            dx = self.xmin[1] - self.xmin[0]
            ghost_left = self.xmin[0] - dx * np.arange(self.nghx, 0, -1)
            ghost_right = self.xmin[-1] + dx * np.arange(1, self.nghx + 1)
            self.xmin = np.concatenate([ghost_left, self.xmin, ghost_right])
        
        if self.nghy > 0:
            dy = self.ymin[1] - self.ymin[0]
            ghost_left = self.ymin[0] - dy * np.arange(self.nghy, 0, -1)
            ghost_right = self.ymin[-1] + dy * np.arange(1, self.nghy + 1)
            self.ymin = np.concatenate([ghost_left, self.ymin, ghost_right])
        
        if self.nghz > 0:
            dz = self.zmin[1] - self.zmin[0]
            ghost_left = self.zmin[0] - dz * np.arange(self.nghz, 0, -1)
            ghost_right = self.zmin[-1] + dz * np.arange(1, self.nghz + 1)
            self.zmin = np.concatenate([ghost_left, self.zmin, ghost_right])
    
    def _init_centers(self):
        """Initialize cell center arrays."""
        # Cell centers are at the midpoint of boundaries
        self.xmed = 0.5 * (self.xmin[:-1] + self.xmin[1:])
        self.ymed = 0.5 * (self.ymin[:-1] + self.ymin[1:])
        self.zmed = 0.5 * (self.zmin[:-1] + self.zmin[1:])
        
        # Inverse of cell size differences (for derivatives)
        self.inv_diff_xmed = 1.0 / (self.xmin[1:] - self.xmin[:-1])
        self.inv_diff_ymed = 1.0 / (self.ymin[1:] - self.ymin[:-1])
        self.inv_diff_zmed = 1.0 / (self.zmin[1:] - self.zmin[:-1])
    
    def _init_sizes(self):
        """Initialize cell size arrays."""
        # Cell sizes in each direction
        self.dx = self.xmin[1:] - self.xmin[:-1]
        self.dy = self.ymin[1:] - self.ymin[:-1]
        self.dz = self.zmin[1:] - self.zmin[:-1]
        
        # Surface elements (Sxi, Sxj, Sxk, Syj, Syk, Szj, Szk)
        # These are used for flux calculations
        if self.coordsys == CoordinateSystem.CARTESIAN:
            self.sxi = self.dx  # X cell size
            self.sxj = np.ones_like(self.ymin)  # Y surface factor
            self.sxk = np.ones_like(self.zmin)  # Z surface factor
            self.syj = self.dy  # Y cell size
            self.syk = np.ones_like(self.zmin)  # Z surface factor for Y
            self.szj = np.ones_like(self.ymin)  # Y surface factor for Z
            self.szk = self.dz  # Z cell size
            
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            # In cylindrical: X = phi, Y = r, Z = z
            # sxi is arc length in phi direction: r * dphi
            # This is a 2D array: (nx, ny)
            self.sxi = self.dx[:, np.newaxis] * self.ymed[np.newaxis, :]
            self.sxj = np.ones_like(self.ymin)
            self.sxk = np.ones_like(self.zmin)
            self.syj = self.dy  # Radial size
            self.syk = np.ones_like(self.zmin)
            self.szj = np.ones_like(self.ymin)
            self.szk = self.dz  # Vertical size
            
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            # In spherical: X = phi, Y = r, Z = theta
            # sxi is arc length in phi direction: r * sin(theta) * dphi
            # This is a 3D array: (nx, ny, nz)
            self.sxi = self.dx[:, np.newaxis, np.newaxis] * \
                      self.ymed[np.newaxis, :, np.newaxis] * \
                      np.sin(self.zmed[np.newaxis, np.newaxis, :])
            self.sxj = np.ones_like(self.ymin)
            self.sxk = np.ones_like(self.zmin)
            self.syj = self.dy  # Radial size
            self.syk = np.ones_like(self.zmin)
            self.szj = np.ones_like(self.ymin)
            # szk is arc length in theta direction: r * dtheta
            self.szk = self.dz[:, np.newaxis] * self.ymed[np.newaxis, :]  # (ny, nz)
    
    def _init_volumes(self):
        """Initialize cell volume arrays."""
        # Inverse volumes for each cell
        if self.coordsys == CoordinateSystem.CARTESIAN:
            self.inv_vj = 1.0 / self.dy
            self.volume = self.dx[:, np.newaxis, np.newaxis] * \
                         self.dy[np.newaxis, :, np.newaxis] * \
                         self.dz[np.newaxis, np.newaxis, :]
            
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            # Volume = r * dr * dphi * dz
            # sxi already contains: r * dphi (shape: nx, ny)
            self.inv_vj = 1.0 / self.dy
            self.volume = self.sxi[:, :, np.newaxis] * \
                          self.dy[np.newaxis, :, np.newaxis] * \
                          self.dz[np.newaxis, np.newaxis, :]
            
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            # Volume = r^2 * sin(theta) * dr * dtheta * dphi
            # sxi already contains: dphi * r * sin(theta)
            # So volume = sxi * dr * (r * dtheta) = sxi * dy * szk_factor
            self.inv_vj = 1.0 / self.dy
            # szk_factor = r * dtheta for each (r, theta) combination
            szk_factor = self.dz[np.newaxis, :] * self.ymed[:, np.newaxis]  # (ny, nz)
            self.volume = self.sxi * \
                          self.dy[np.newaxis, :, np.newaxis] * \
                          szk_factor[np.newaxis, :, :]
        
        self.inv_volume = 1.0 / self.volume
    
    def get_cell_position(self, i: int, j: int, k: int) -> Tuple[float, float, float]:
        """
        Get the Cartesian position of a cell.
        
        Translated from XC, YC, ZC macros in define.h.
        
        Args:
            i: X index
            j: Y index
            k: Z index
            
        Returns:
            Tuple of (x, y, z) in Cartesian coordinates
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            x = self.xmed[i]
            y = self.ymed[j]
            z = self.zmed[k]
            
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            # X = phi, Y = r, Z = z
            x = self.ymed[j] * np.cos(self.xmed[i])
            y = self.ymed[j] * np.sin(self.xmed[i])
            z = self.zmed[k]
            
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            # X = phi, Y = r, Z = theta
            x = self.ymed[j] * np.cos(self.xmed[i]) * np.sin(self.zmed[k])
            y = self.ymed[j] * np.sin(self.xmed[i]) * np.sin(self.zmed[k])
            z = self.ymed[j] * np.cos(self.zmed[k])
        
        return (x, y, z)
    
    def get_zone_size_x(self, i: int, j: int, k: int) -> float:
        """
        Get the physical size of a cell in X direction.
        
        Translated from zone_size_x macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dx[i]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dx[i] * self.ymed[j]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dx[i] * self.ymed[j] * np.sin(self.zmed[k])
        return 0.0
    
    def get_zone_size_y(self, j: int, k: int) -> float:
        """
        Get the physical size of a cell in Y direction.
        
        Translated from zone_size_y macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dy[j]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dy[j]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dy[j]
        return 0.0
    
    def get_zone_size_z(self, j: int, k: int) -> float:
        """
        Get the physical size of a cell in Z direction.
        
        Translated from zone_size_z macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dz[k]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dz[k]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dz[k] * self.ymed[j]
        return 0.0
    
    def get_surface_x(self, j: int, k: int) -> float:
        """
        Get the surface area normal to X direction.
        
        Translated from SurfX macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dy[j] * self.dz[k]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dy[j] * self.dz[k]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dy[j] * self.dz[k] * self.ymed[j]
        return 0.0
    
    def get_surface_y(self, i: int, j: int, k: int) -> float:
        """
        Get the surface area normal to Y direction.
        
        Translated from SurfY macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dx[i] * self.dz[k]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dx[i] * self.ymed[j] * self.dz[k]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dx[i] * self.ymed[j] * np.sin(self.zmed[k]) * self.dz[k]
        return 0.0
    
    def get_surface_z(self, i: int, j: int, k: int) -> float:
        """
        Get the surface area normal to Z direction.
        
        Translated from SurfZ macro in define.h.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return self.dx[i] * self.dy[j]
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            return self.dx[i] * self.ymed[j] * self.dy[j]
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            return self.dx[i] * self.ymed[j] * np.sin(self.zmed[k]) * self.dy[j]
        return 0.0
    
    def get_volume(self, i: int, j: int, k: int) -> float:
        """
        Get the volume of a cell.
        
        Translated from Vol macro in define.h.
        """
        return self.volume[i % self.nx, j % self.ny, k % self.nz]
    
    def get_min_dx(self) -> float:
        """
        Get the minimum cell size in X direction.
        
        Used for CFL condition.
        """
        if self.coordsys == CoordinateSystem.CARTESIAN:
            return np.min(self.dx)
        elif self.coordsys == CoordinateSystem.CYLINDRICAL:
            # dx * ymed gives arc length in phi direction
            # Need to compute min over all combinations
            arc_lengths = self.dx[:, np.newaxis] * self.ymed[np.newaxis, :]  # (nx, ny)
            return np.min(arc_lengths)
        elif self.coordsys == CoordinateSystem.SPHERICAL:
            # dx * ymed * sin(zmed) gives arc length in phi direction
            # Need to compute min over all combinations
            arc_lengths = self.dx[:, np.newaxis, np.newaxis] * \
                         self.ymed[np.newaxis, :, np.newaxis] * \
                         np.sin(self.zmed[np.newaxis, np.newaxis, :])  # (nx, ny, nz)
            return np.min(arc_lengths)
        return 0.0
    
    def split_domain(self, ncpu_x: int, ncpu_y: int):
        """
        Split the domain for MPI parallelization.
        
        Translated from split.c.
        
        Args:
            ncpu_x: Number of CPUs in X direction
            ncpu_y: Number of CPUs in Y direction
        """
        self.ncpu_x = ncpu_x
        self.ncpu_y = ncpu_y
        self.nj = ncpu_y  # Number of processors in Y
        self.nk = ncpu_x  # Number of processors in X (actually Z in 3D)
        
        # Calculate local domain size
        self.local_nx = self.nx
        self.local_ny = self.ny // ncpu_y if ncpu_y > 0 else self.ny
        self.local_nz = self.nz // ncpu_x if ncpu_x > 0 else self.nz
    
    def __repr__(self) -> str:
        return f"Grid(nx={self.nx}, ny={self.ny}, nz={self.nz}, coordsys={self.coordsys.value})"