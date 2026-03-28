"""
Output writer module for FARGO3D Python.

Translated from: output.c, output_vtk.c, output2d.c

This module handles writing simulation output in various formats.
"""

import os
import numpy as np
from typing import Optional, List, TYPE_CHECKING
from datetime import datetime

if TYPE_CHECKING:
    from ..core.grid import Grid
    from ..core.fluid import Fluid
    from ..core.field import Field

# Try to import h5py for HDF5 support
try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False


class OutputWriter:
    """
    Class for writing simulation outputs.
    
    Translated from output.c.
    """
    
    def __init__(self, output_dir: str, grid: 'Grid'):
        """
        Initialize output writer.
        
        Args:
            output_dir: Output directory path
            grid: Grid object
        """
        self.output_dir = output_dir
        self.grid = grid
        self.output_number = 0
        self.vtk_position = 0  # For appending to VTK files
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def write_output(
        self,
        fluids: List['Fluid'],
        output_number: int,
        physical_time: float,
        write_vtk: bool = True,
        write_hdf5: bool = False,
    ):
        """
        Write all outputs for a given time step.
        
        Args:
            fluids: List of Fluid objects
            output_number: Output number
            physical_time: Current simulation time
            write_vtk: Whether to write VTK files
            write_hdf5: Whether to write HDF5 files
        """
        self.output_number = output_number
        
        # Create output subdirectory
        output_path = os.path.join(self.output_dir, f"output{output_number:05d}")
        os.makedirs(output_path, exist_ok=True)
        
        # Write each fluid
        for fluid in fluids:
            fluid_path = os.path.join(output_path, fluid.name)
            os.makedirs(fluid_path, exist_ok=True)
            
            # Write density
            self._write_field(
                fluid.density,
                os.path.join(fluid_path, f"{fluid.name}_density"),
                write_vtk,
                write_hdf5,
            )
            
            # Write velocities
            self._write_field(
                fluid.vx,
                os.path.join(fluid_path, f"{fluid.name}_vx"),
                write_vtk,
                write_hdf5,
            )
            self._write_field(
                fluid.vy,
                os.path.join(fluid_path, f"{fluid.name}_vy"),
                write_vtk,
                write_hdf5,
            )
            self._write_field(
                fluid.vz,
                os.path.join(fluid_path, f"{fluid.name}_vz"),
                write_vtk,
                write_hdf5,
            )
            
            # Write energy if present
            if fluid.energy is not None:
                self._write_field(
                    fluid.energy,
                    os.path.join(fluid_path, f"{fluid.name}_energy"),
                    write_vtk,
                    write_hdf5,
                )
        
        # Write summary file
        self._write_summary(output_path, fluids, physical_time)
    
    def _write_field(
        self,
        field: 'Field',
        filepath: str,
        write_vtk: bool,
        write_hdf5: bool,
    ):
        """Write a single field to file(s)."""
        if write_vtk:
            write_vtk_file(filepath + ".vtk", field, self.grid)
        
        if write_hdf5 and HAS_HDF5:
            write_hdf5_file(filepath + ".h5", field, self.grid)
    
    def _write_summary(
        self,
        output_path: str,
        fluids: List['Fluid'],
        physical_time: float,
    ):
        """Write summary file for this output."""
        summary_file = os.path.join(output_path, "summary.txt")
        
        with open(summary_file, 'w') as f:
            f.write(f"# FARGO3D Python Output Summary\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"#\n")
            f.write(f"OutputNumber: {self.output_number}\n")
            f.write(f"PhysicalTime: {physical_time}\n")
            f.write(f"Grid: nx={self.grid.nx}, ny={self.grid.ny}, nz={self.grid.nz}\n")
            f.write(f"CoordinateSystem: {self.grid.coordsys.value}\n")
            f.write(f"NFluids: {len(fluids)}\n")
            
            for fluid in fluids:
                f.write(f"\n# Fluid: {fluid.name}\n")
                f.write(f"  TotalMass: {np.sum(fluid.density.data) * np.sum(self.grid.volume):.6e}\n")
                f.write(f"  MaxDensity: {np.max(fluid.density.data):.6e}\n")
                f.write(f"  MinDensity: {np.min(fluid.density.data):.6e}\n")


def write_vtk_file(
    filepath: str,
    field: 'Field',
    grid: 'Grid',
    binary: bool = False,
):
    """
    Write a field to VTK format.
    
    Translated from output_vtk.c.
    
    Args:
        filepath: Output file path
        field: Field object to write
        grid: Grid object
        binary: Whether to write binary format
    """
    nx, ny, nz = field.shape
    data = field.numpy()
    
    with open(filepath, 'w') as f:
        # VTK header
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"FARGO3D Python - {field.name}\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        
        # Dimensions
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        
        # Origin
        f.write("ORIGIN 0 0 0\n")
        
        # Spacing (simplified - assumes uniform)
        dx = grid.dx[0] if hasattr(grid, 'dx') else 1.0
        dy = grid.dy[0] if hasattr(grid, 'dy') else 1.0
        dz = grid.dz[0] if hasattr(grid, 'dz') else 1.0
        f.write(f"SPACING {dx} {dy} {dz}\n")
        
        # Point data
        f.write(f"POINT_DATA {nx * ny * nz}\n")
        
        # Scalar data
        f.write(f"SCALARS {field.name} double 1\n")
        f.write("LOOKUP_TABLE default\n")
        
        # Write data values
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f"{data[i, j, k]:.10e}\n")


def write_vtk_binary(
    filepath: str,
    field: 'Field',
    grid: 'Grid',
):
    """
    Write a field to binary VTK format.
    
    Args:
        filepath: Output file path
        field: Field object to write
        grid: Grid object
    """
    nx, ny, nz = field.shape
    data = field.numpy().astype(np.float64)
    
    with open(filepath, 'wb') as f:
        # VTK header
        header = f"# vtk DataFile Version 3.0\nFARGO3D Python - {field.name}\nBINARY\nDATASET STRUCTURED_POINTS\n"
        f.write(header.encode('ascii'))
        
        # Dimensions
        dims = f"DIMENSIONS {nx} {ny} {nz}\n"
        f.write(dims.encode('ascii'))
        
        # Origin and spacing
        origin = "ORIGIN 0 0 0\n"
        f.write(origin.encode('ascii'))
        
        dx = grid.dx[0] if hasattr(grid, 'dx') else 1.0
        dy = grid.dy[0] if hasattr(grid, 'dy') else 1.0
        dz = grid.dz[0] if hasattr(grid, 'dz') else 1.0
        spacing = f"SPACING {dx} {dy} {dz}\n"
        f.write(spacing.encode('ascii'))
        
        # Point data
        point_data = f"POINT_DATA {nx * ny * nz}\n"
        f.write(point_data.encode('ascii'))
        
        # Scalars
        scalars = f"SCALARS {field.name} double 1\nLOOKUP_TABLE default\n"
        f.write(scalars.encode('ascii'))
        
        # Write binary data (Fortran order for VTK)
        data_f = np.asfortranarray(data)
        f.write(data_f.tobytes())


def write_hdf5_file(
    filepath: str,
    field: 'Field',
    grid: 'Grid',
):
    """
    Write a field to HDF5 format.
    
    Args:
        filepath: Output file path
        field: Field object to write
        grid: Grid object
    """
    if not HAS_HDF5:
        raise ImportError("h5py is required for HDF5 output")
    
    with h5py.File(filepath, 'w') as f:
        # Write field data
        f.create_dataset('data', data=field.numpy(), compression='gzip')
        
        # Write metadata
        f.attrs['name'] = field.name
        f.attrs['nx'] = field.nx
        f.attrs['ny'] = field.ny
        f.attrs['nz'] = field.nz
        
        # Write grid information
        grid_group = f.create_group('grid')
        grid_group.create_dataset('xmed', data=grid.xmed)
        grid_group.create_dataset('ymed', data=grid.ymed)
        grid_group.create_dataset('zmed', data=grid.zmed)
        grid_group.attrs['coordsys'] = grid.coordsys.value


def write_2d_slice(
    filepath: str,
    field: 'Field',
    grid: 'Grid',
    slice_type: str = 'z',
    slice_index: int = 0,
):
    """
    Write a 2D slice of a field.
    
    Translated from output2d.c.
    
    Args:
        filepath: Output file path
        field: Field object
        grid: Grid object
        slice_type: Type of slice ('x', 'y', 'z')
        slice_index: Index of slice
    """
    data = field.numpy()
    
    if slice_type == 'x':
        slice_data = data[slice_index, :, :]
        xlabel, ylabel = 'Y', 'Z'
    elif slice_type == 'y':
        slice_data = data[:, slice_index, :]
        xlabel, ylabel = 'X', 'Z'
    elif slice_type == 'z':
        slice_data = data[:, :, slice_index]
        xlabel, ylabel = 'X', 'Y'
    else:
        raise ValueError(f"Unknown slice type: {slice_type}")
    
    # Write as simple text file
    with open(filepath, 'w') as f:
        f.write(f"# 2D slice of {field.name}\n")
        f.write(f"# Slice type: {slice_type}, index: {slice_index}\n")
        f.write(f"# {xlabel} {ylabel} value\n")
        
        if slice_type == 'z':
            for i in range(field.nx):
                for j in range(field.ny):
                    f.write(f"{grid.xmed[i]:.6e} {grid.ymed[j]:.6e} {slice_data[i, j]:.6e}\n")
                f.write("\n")  # Blank line for gnuplot


def write_diagnostics(
    filepath: str,
    fluids: List['Fluid'],
    grid: 'Grid',
    physical_time: float,
    append: bool = True,
):
    """
    Write diagnostic information.
    
    Args:
        filepath: Output file path
        fluids: List of Fluid objects
        grid: Grid object
        physical_time: Current simulation time
        append: Whether to append to existing file
    """
    mode = 'a' if append else 'w'
    file_exists = os.path.exists(filepath)
    
    with open(filepath, mode) as f:
        # Write header if new file
        if not file_exists or not append:
            f.write("# Time")
            for i, fluid in enumerate(fluids):
                f.write(f" Mass_{fluid.name} MaxRho_{fluid.name}")
            f.write("\n")
        
        # Write data
        f.write(f"{physical_time:.6e}")
        for fluid in fluids:
            total_mass = np.sum(fluid.density.data) * np.sum(grid.volume)
            max_rho = np.max(fluid.density.data)
            f.write(f" {total_mass:.6e} {max_rho:.6e}")
        f.write("\n")