"""
Field module for FARGO3D Python.

Translated from: allocate.c, structs.h (Field, Field2D, FieldInt2D structures)

This module defines the Field classes which handle:
- 3D field arrays (density, velocity, energy, etc.)
- 2D field arrays (azimuthal averages)
- Field metadata and properties
- GPU/CPU memory management (optional)
"""

import numpy as np
from typing import Optional, Union, List
import warnings

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. GPU support disabled.")


class Field:
    """
    3D Field class for FARGO3D simulations.
    
    Translated from struct field in structs.h and allocate.c.
    
    A Field represents a 3D scalar array (like density, velocity components,
    energy, etc.) with associated metadata.
    
    Attributes:
        name: Field name (e.g., 'density', 'vx', 'vy')
        data: NumPy array containing field values
        grid: Reference to the Grid object
        fresh: Whether field has been updated
        owner: Reference to owning field (for aliases)
    """
    
    def __init__(
        self,
        name: str,
        nx: int,
        ny: int = 1,
        nz: int = 1,
        dtype: type = np.float64,
        data: Optional[np.ndarray] = None,
        grid: Optional['Grid'] = None,
        use_gpu: bool = False,
    ):
        """
        Initialize a 3D field.
        
        Args:
            name: Field name
            nx: Number of cells in X direction (ACTIVE cells, not including ghost)
            ny: Number of cells in Y direction (ACTIVE cells, not including ghost)
            nz: Number of cells in Z direction (ACTIVE cells, not including ghost)
            dtype: Data type (np.float32 or np.float64)
            data: Pre-existing data array (optional)
            grid: Reference to Grid object (optional, used to get ghost cell counts)
            use_gpu: Whether to use GPU (PyTorch)
        """
        self.name = name
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dtype = dtype
        self.grid = grid
        self.use_gpu = use_gpu and HAS_TORCH
        self.fresh = False
        self.owner = self  # Self-owned by default
        
        # Get ghost cell counts from grid if available
        if grid is not None:
            self.nghx = getattr(grid, 'nghx', 0)
            self.nghy = getattr(grid, 'nghy', 0)
            self.nghz = getattr(grid, 'nghz', 0)
        else:
            self.nghx = 0
            self.nghy = 0
            self.nghz = 0
        
        # Total array size including ghost cells
        self.nx_tot = nx + 2 * self.nghx
        self.ny_tot = ny + 2 * self.nghy
        self.nz_tot = nz + 2 * self.nghz
        
        # Initialize data array
        if data is not None:
            if self.use_gpu:
                self.data = torch.tensor(data, dtype=torch.float64 if dtype == np.float64 else torch.float32)
                if torch.cuda.is_available():
                    self.data = self.data.cuda()
            else:
                self.data = np.asarray(data, dtype=dtype)
        else:
            if self.use_gpu:
                torch_dtype = torch.float64 if dtype == np.float64 else torch.float32
                # Allocate with ghost cells
                self.data = torch.zeros((self.nx_tot, self.ny_tot, self.nz_tot), dtype=torch_dtype)
                if torch.cuda.is_available():
                    self.data = self.data.cuda()
            else:
                # Allocate with ghost cells
                self.data = np.zeros((self.nx_tot, self.ny_tot, self.nz_tot), dtype=dtype)
        
        # Backup arrays for debugging
        self.backup = None
        self.secondary_backup = None
        
        # For tracking field origin
        self.file_origin = ""
        self.line_origin = 0
        
        # Linked list pointer
        self.next = None
    
    @property
    def shape(self) -> tuple:
        """Return field shape."""
        return self.data.shape
    
    @property
    def size(self) -> int:
        """Return total number of elements."""
        return self.data.size
    
    def __getitem__(self, key):
        """Get item from field data."""
        return self.data[key]
    
    def __setitem__(self, key, value):
        """Set item in field data."""
        self.data[key] = value
        self.fresh = True
    
    def copy(self) -> 'Field':
        """
        Create a copy of the field.
        
        Translated from copy_field.c.
        """
        new_field = Field(
            name=f"{self.name}_copy",
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            dtype=self.dtype,
            data=self.data.copy() if not self.use_gpu else self.data.clone(),
            grid=self.grid,
            use_gpu=self.use_gpu,
        )
        return new_field
    
    def reset(self):
        """
        Reset field to zeros.
        
        Translated from resetfield.c.
        """
        if self.use_gpu:
            self.data.zero_()
        else:
            self.data.fill(0)
        self.fresh = False
    
    def fill(self, value: float):
        """Fill field with a constant value."""
        if self.use_gpu:
            self.data.fill_(value)
        else:
            self.data.fill(value)
        self.fresh = True
    
    def create_backup(self):
        """Create backup of current data for debugging."""
        if self.use_gpu:
            self.backup = self.data.clone()
        else:
            self.backup = self.data.copy()
    
    def restore_backup(self):
        """Restore from backup."""
        if self.backup is not None:
            if self.use_gpu:
                self.data = self.backup.clone()
            else:
                self.data = self.backup.copy()
    
    def to_cpu(self):
        """Move data to CPU."""
        if self.use_gpu and torch.cuda.is_available():
            self.data = self.data.cpu()
            self.use_gpu = False
    
    def to_gpu(self):
        """Move data to GPU."""
        if HAS_TORCH and torch.cuda.is_available():
            if not self.use_gpu:
                self.data = torch.tensor(self.data).cuda()
                self.use_gpu = True
    
    def numpy(self) -> np.ndarray:
        """Return data as NumPy array (always on CPU)."""
        if self.use_gpu:
            return self.data.cpu().numpy()
        return self.data
    
    def __repr__(self) -> str:
        return f"Field(name='{self.name}', shape={self.shape}, dtype={self.dtype})"


class Field2D:
    """
    2D Field class for FARGO3D simulations.
    
    Translated from struct field2D in structs.h.
    
    A Field2D represents a 2D array, typically used for azimuthal averages
    or other 2D projections.
    
    Attributes:
        name: Field name
        data: 2D NumPy array
        pitch: Memory pitch for alignment
        fresh: Whether field has been updated
    """
    
    def __init__(
        self,
        name: str,
        ny: int,
        nz: int = 1,
        dtype: type = np.float64,
        data: Optional[np.ndarray] = None,
        use_gpu: bool = False,
    ):
        """
        Initialize a 2D field.
        
        Args:
            name: Field name
            ny: Number of cells in Y direction
            nz: Number of cells in Z direction
            dtype: Data type
            data: Pre-existing data array (optional)
            use_gpu: Whether to use GPU
        """
        self.name = name
        self.ny = ny
        self.nz = nz
        self.dtype = dtype
        self.use_gpu = use_gpu and HAS_TORCH
        self.fresh = False
        self.pitch = ny  # Memory pitch
        
        # Initialize data array
        if data is not None:
            if self.use_gpu:
                self.data = torch.tensor(data, dtype=torch.float64 if dtype == np.float64 else torch.float32)
                if torch.cuda.is_available():
                    self.data = self.data.cuda()
            else:
                self.data = np.asarray(data, dtype=dtype)
        else:
            if self.use_gpu:
                self.data = torch.zeros((ny, nz),
                                        dtype=torch.float64 if dtype == np.float64 else torch.float32)
                if torch.cuda.is_available():
                    self.data = self.data.cuda()
            else:
                self.data = np.zeros((ny, nz), dtype=dtype)
        
        # Backup arrays
        self.backup = None
        self.secondary_backup = None
        
        # Linked list pointer
        self.next = None
    
    @property
    def shape(self) -> tuple:
        """Return field shape."""
        return self.data.shape
    
    def __getitem__(self, key):
        """Get item from field data."""
        return self.data[key]
    
    def __setitem__(self, key, value):
        """Set item in field data."""
        self.data[key] = value
        self.fresh = True
    
    def copy(self) -> 'Field2D':
        """Create a copy of the field."""
        new_field = Field2D(
            name=f"{self.name}_copy",
            ny=self.ny,
            nz=self.nz,
            dtype=self.dtype,
            data=self.data.copy() if not self.use_gpu else self.data.clone(),
            use_gpu=self.use_gpu,
        )
        return new_field
    
    def reset(self):
        """Reset field to zeros."""
        if self.use_gpu:
            self.data.zero_()
        else:
            self.data.fill(0)
        self.fresh = False
    
    def numpy(self) -> np.ndarray:
        """Return data as NumPy array."""
        if self.use_gpu:
            return self.data.cpu().numpy()
        return self.data
    
    def __repr__(self) -> str:
        return f"Field2D(name='{self.name}', shape={self.shape})"


class FieldInt2D:
    """
    2D Integer Field class for FARGO3D simulations.
    
    Translated from struct fieldint2D in structs.h.
    
    Used for integer data like shift counts in FARGO algorithm.
    
    Attributes:
        name: Field name
        data: 2D integer array
        fresh: Whether field has been updated
    """
    
    def __init__(
        self,
        name: str,
        ny: int,
        nz: int = 1,
        data: Optional[np.ndarray] = None,
    ):
        """
        Initialize a 2D integer field.
        
        Args:
            name: Field name
            ny: Number of cells in Y direction
            nz: Number of cells in Z direction
            data: Pre-existing data array (optional)
        """
        self.name = name
        self.ny = ny
        self.nz = nz
        self.fresh = False
        
        if data is not None:
            self.data = np.asarray(data, dtype=np.int32)
        else:
            self.data = np.zeros((ny, nz), dtype=np.int32)
        
        # Backup arrays
        self.backup = None
        self.secondary_backup = None
        
        # Linked list pointer
        self.next = None
    
    @property
    def shape(self) -> tuple:
        """Return field shape."""
        return self.data.shape
    
    def __getitem__(self, key):
        """Get item from field data."""
        return self.data[key]
    
    def __setitem__(self, key, value):
        """Set item in field data."""
        self.data[key] = value
        self.fresh = True
    
    def copy(self) -> 'FieldInt2D':
        """Create a copy of the field."""
        return FieldInt2D(
            name=f"{self.name}_copy",
            ny=self.ny,
            nz=self.nz,
            data=self.data.copy(),
        )
    
    def reset(self):
        """Reset field to zeros."""
        self.data.fill(0)
        self.fresh = False
    
    def __repr__(self) -> str:
        return f"FieldInt2D(name='{self.name}', shape={self.shape})"


def create_field_list() -> List[Field]:
    """
    Create a linked list of fields.
    
    Translated from allocate.c - CreateFields function.
    
    Returns:
        Empty list to hold field references
    """
    return []


def allocate_fields(
    grid: 'Grid',
    field_names: List[str],
    use_gpu: bool = False,
) -> List[Field]:
    """
    Allocate multiple fields based on grid dimensions.
    
    Translated from allocate.c.
    
    Args:
        grid: Grid object with dimensions
        field_names: List of field names to create
        use_gpu: Whether to use GPU
    
    Returns:
        List of Field objects
    """
    fields = []
    for name in field_names:
        field = Field(
            name=name,
            nx=grid.nx,
            ny=grid.ny,
            nz=grid.nz,
            grid=grid,
            use_gpu=use_gpu,
        )
        fields.append(field)
    return fields