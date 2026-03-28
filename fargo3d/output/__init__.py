"""
Output module for FARGO3D Python.

This module handles output writing:
- VTK format for visualization
- HDF5 format for large datasets
- Monitoring and diagnostics
"""

from .writer import OutputWriter, write_vtk_file, write_hdf5_file
from .monitor import Monitor, monitor_density, monitor_momentum

# Aliases for convenience
write_vtk = write_vtk_file
write_hdf5 = write_hdf5_file

__all__ = [
    "OutputWriter",
    "write_vtk",
    "write_hdf5",
    "write_vtk_file",
    "write_hdf5_file",
    "Monitor",
    "monitor_density",
    "monitor_momentum",
]