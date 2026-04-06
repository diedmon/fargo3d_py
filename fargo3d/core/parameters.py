"""
Parameters module for FARGO3D Python.

Translated from: param.c, par.py (scripts), structs.h (Param structure)

This module defines the Parameters class which handles:
- Parameter file parsing (.par files)
- Parameter storage and retrieval
- Default values and validation
"""

import os
import re
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field


# Parameter type constants
INT = 0
REAL = 1
STRING = 2
BOOL = 3


@dataclass
class ParamDefinition:
    """Definition of a single parameter."""
    name: str
    type: int
    default: Any = None
    required: bool = False
    description: str = ""
    value: Any = None
    read: bool = False


class Parameters:
    """
    Parameters class for FARGO3D simulations.
    
    Translated from param.c and structs.h.
    
    Handles reading and storing simulation parameters from .par files.
    
    Attributes:
        params: Dictionary of parameter definitions
        values: Dictionary of parameter values
    """
    
    # Default parameter definitions (from various .par files)
    DEFAULT_PARAMS = {
        # Grid parameters
        "NX": ParamDefinition("NX", INT, 64, True, "Number of cells in X direction"),
        "NY": ParamDefinition("NY", INT, 64, True, "Number of cells in Y direction"),
        "NZ": ParamDefinition("NZ", INT, 64, True, "Number of cells in Z direction"),
        "XMIN": ParamDefinition("XMIN", REAL, 0.0, True, "Minimum X coordinate"),
        "XMAX": ParamDefinition("XMAX", REAL, 1.0, True, "Maximum X coordinate"),
        "YMIN": ParamDefinition("YMIN", REAL, 0.1, True, "Minimum Y coordinate"),
        "YMAX": ParamDefinition("YMAX", REAL, 2.0, True, "Maximum Y coordinate"),
        "ZMIN": ParamDefinition("ZMIN", REAL, -0.5, True, "Minimum Z coordinate"),
        "ZMAX": ParamDefinition("ZMAX", REAL, 0.5, True, "Maximum Z coordinate"),
        
        # Time parameters
        "NTOT": ParamDefinition("NTOT", INT, 100, True, "Total number of time steps"),
        "DT": ParamDefinition("DT", REAL, 0.01, True, "Time step interval for outputs"),
        "NINTERM": ParamDefinition("NINTERM", INT, 10, True, "Number of outputs"),
        "NSNAP": ParamDefinition("NSNAP", INT, 0, False, "Number of snapshots"),
        
        # Physics parameters
        "ASPECTRATIO": ParamDefinition("ASPECTRATIO", REAL, 0.05, True, "Disk aspect ratio"),
        "FLARINGINDEX": ParamDefinition("FLARINGINDEX", REAL, 0.0, False, "Flaring index"),
        "SIGMA0": ParamDefinition("SIGMA0", REAL, 1.0, True, "Reference surface density"),
        "SIGMASLOPE": ParamDefinition("SIGMASLOPE", REAL, 0.0, False, "Density slope"),
        "VISCOSITY": ParamDefinition("VISCOSITY", REAL, 0.0, False, "Kinematic viscosity"),
        "ALPHAVISCOSITY": ParamDefinition("ALPHAVISCOSITY", REAL, 0.0, False, "Alpha viscosity parameter"),
        "CS": ParamDefinition("CS", REAL, 1.0, False, "Sound speed (isothermal)"),
        "GAMMA": ParamDefinition("GAMMA", REAL, 1.4, False, "Adiabatic index"),
        "MU": ParamDefinition("MU", REAL, 2.35, False, "Mean molecular weight"),
        "MOLECULARMASS": ParamDefinition("MOLECULARMASS", REAL, 2.35, False, "Molecular mass"),
        
        # Frame parameters
        "OMEGAFRAME": ParamDefinition("OMEGAFRAME", REAL, 0.0, False, "Frame rotation rate"),
        "ORBITALRADIUS": ParamDefinition("ORBITALRADIUS", REAL, 1.0, False, "Orbital radius scaling"),
        
        # Planet parameters
        "PLANETCONFIG": ParamDefinition("PLANETCONFIG", STRING, "NONE", False, "Planet configuration file"),
        "NPLANETS": ParamDefinition("NPLANETS", INT, 0, False, "Number of planets"),
        
        # Output parameters
        "OUTPUTDIR": ParamDefinition("OUTPUTDIR", STRING, "output", True, "Output directory"),
        "OUTPUTFORMAT": ParamDefinition("OUTPUTFORMAT", STRING, "vtk", False, "Output format"),
        "WRITEVTK": ParamDefinition("WRITEVTK", BOOL, True, False, "Write VTK files"),
        "WRITEDAT": ParamDefinition("WRITEDAT", BOOL, False, False, "Write DAT files"),
        
        # MHD parameters
        "BX0": ParamDefinition("BX0", REAL, 0.0, False, "Initial Bx field"),
        "BY0": ParamDefinition("BY0", REAL, 0.0, False, "Initial By field"),
        "BZ0": ParamDefinition("BZ0", REAL, 0.0, False, "Initial Bz field"),
        
        # Dust parameters
        "NFLUIDS": ParamDefinition("NFLUIDS", INT, 1, False, "Number of fluids"),
        "DUSTTOGAS": ParamDefinition("DUSTTOGAS", REAL, 0.01, False, "Dust to gas ratio"),
        "STOKESNUMBER": ParamDefinition("STOKESNUMBER", REAL, 0.01, False, "Stokes number"),
        
        # Boundary parameters
        "BOUNDARYCONDITION": ParamDefinition("BOUNDARYCONDITION", STRING, "periodic", False, "Boundary condition type"),
        "INNERBOUNDARY": ParamDefinition("INNERBOUNDARY", STRING, "open", False, "Inner boundary type (radial)"),
        "OUTERBOUNDARY": ParamDefinition("OUTERBOUNDARY", STRING, "open", False, "Outer boundary type (radial)"),
        "ZMINBOUNDARY": ParamDefinition("ZMINBOUNDARY", STRING, "periodic", False, "Lower Z boundary type (vertical/colatitude)"),
        "ZMAXBOUNDARY": ParamDefinition("ZMAXBOUNDARY", STRING, "periodic", False, "Upper Z boundary type (vertical/colatitude)"),
        "NGHY": ParamDefinition("NGHY", INT, 3, False, "Number of ghost cells in Y"),
        "NGHZ": ParamDefinition("NGHZ", INT, 3, False, "Number of ghost cells in Z"),
        
        # CFL parameters
        "CFL": ParamDefinition("CFL", REAL, 0.44, False, "CFL safety factor (FARGO3D default)"),
        "CFLVARIATION": ParamDefinition("CFLVARIATION", REAL, 0.1, False, "CFL variation limit"),
        
        # Miscellaneous
        "MERGE": ParamDefinition("MERGE", BOOL, True, False, "Merge output files"),
        "VERBOSE": ParamDefinition("VERBOSE", BOOL, False, False, "Verbose output"),
        "SPACING": ParamDefinition("SPACING", STRING, "Lin", False, "Grid spacing type"),
    }
    
    def __init__(self, param_file: Optional[str] = None):
        """
        Initialize parameters.
        
        Args:
            param_file: Path to parameter file (.par)
        """
        self.params: Dict[str, ParamDefinition] = {}
        self.values: Dict[str, Any] = {}
        
        # Initialize with default parameters
        for name, defn in self.DEFAULT_PARAMS.items():
            self.params[name] = ParamDefinition(
                name=defn.name,
                type=defn.type,
                default=defn.default,
                required=defn.required,
                description=defn.description,
                value=defn.default,
                read=False,
            )
        
        # Read parameter file if provided
        if param_file is not None:
            self.read_file(param_file)
    
    def read_file(self, param_file: str):
        """
        Read parameters from a .par file.
        
        Translated from param.c - ReadVarFile function.
        
        Args:
            param_file: Path to parameter file
        """
        if not os.path.exists(param_file):
            raise FileNotFoundError(f"Parameter file not found: {param_file}")
        
        with open(param_file, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse parameter line
                self._parse_line(line)
    
    def _parse_line(self, line: str):
        """
        Parse a single parameter line.
        
        Format: PARAM_NAME VALUE [optional comment]
        """
        # Split line into parts
        parts = line.split()
        if len(parts) < 2:
            return
        
        param_name = parts[0].upper()
        value_str = parts[1]
        
        # Check if parameter is defined
        if param_name not in self.params:
            # Create new parameter definition
            self._add_unknown_param(param_name, value_str)
            return
        
        # Parse value based on type
        param_def = self.params[param_name]
        param_def.value = self._parse_value(value_str, param_def.type)
        param_def.read = True
        self.values[param_name] = param_def.value
    
    def _parse_value(self, value_str: str, param_type: int) -> Any:
        """
        Parse a value string based on parameter type.
        
        Args:
            value_str: Value string to parse
            param_type: Parameter type (INT, REAL, STRING, BOOL)
        
        Returns:
            Parsed value
        """
        if param_type == INT:
            return int(float(value_str))  # Handle "1.0" -> 1
        elif param_type == REAL:
            return float(value_str)
        elif param_type == STRING:
            return value_str
        elif param_type == BOOL:
            if value_str.lower() in ('yes', 'true', '1', 'y'):
                return True
            elif value_str.lower() in ('no', 'false', '0', 'n'):
                return False
            else:
                return bool(int(value_str))
        else:
            return value_str
    
    def _add_unknown_param(self, name: str, value_str: str):
        """
        Add an unknown parameter (not in defaults).
        
        Try to infer type from value.
        """
        # First, check for boolean values (case-insensitive)
        if value_str.lower() in ('yes', 'no', 'true', 'false', 'y', 'n'):
            param_type = BOOL
            value = value_str.lower() in ('yes', 'true', 'y')
        # Then check if it looks like a float (contains decimal point or scientific notation)
        elif '.' in value_str or 'e' in value_str.lower():
            try:
                value = float(value_str)
                param_type = REAL
            except ValueError:
                param_type = STRING
                value = value_str
        else:
            # Try integer first
            try:
                value = int(value_str)
                param_type = INT
            except ValueError:
                try:
                    value = float(value_str)
                    param_type = REAL
                except ValueError:
                    param_type = STRING
                    value = value_str
        
        self.params[name] = ParamDefinition(
            name=name,
            type=param_type,
            default=value,
            required=False,
            description="Unknown parameter",
            value=value,
            read=True,
        )
        self.values[name] = value
    
    def get(self, name: str, default: Any = None) -> Any:
        """
        Get a parameter value.
        
        Args:
            name: Parameter name
            default: Default value if not found
        
        Returns:
            Parameter value
        """
        name = name.upper()
        if name in self.values:
            return self.values[name]
        elif name in self.params:
            return self.params[name].value
        else:
            return default
    
    def set(self, name: str, value: Any):
        """
        Set a parameter value.
        
        Args:
            name: Parameter name
            value: Parameter value
        """
        name = name.upper()
        if name in self.params:
            self.params[name].value = value
            self.params[name].read = True
        else:
            # Infer type
            if isinstance(value, int):
                param_type = INT
            elif isinstance(value, float):
                param_type = REAL
            elif isinstance(value, bool):
                param_type = BOOL
            else:
                param_type = STRING
            
            self.params[name] = ParamDefinition(
                name=name,
                type=param_type,
                default=value,
                required=False,
                description="User-defined parameter",
                value=value,
                read=True,
            )
        self.values[name] = value
    
    def validate(self) -> List[str]:
        """
        Validate that all required parameters are set.
        
        Returns:
            List of missing required parameters
        """
        missing = []
        for name, defn in self.params.items():
            if defn.required and not defn.read:
                missing.append(name)
        return missing
    
    def write_file(self, output_file: str):
        """
        Write parameters to a file.
        
        Args:
            output_file: Output file path
        """
        with open(output_file, 'w') as f:
            f.write("# FARGO3D Python Parameter File\n")
            f.write("# Auto-generated\n\n")
            
            for name, defn in sorted(self.params.items()):
                if defn.value is not None:
                    f.write(f"{name} {defn.value}  # {defn.description}\n")
    
    def __getitem__(self, name: str) -> Any:
        """Get parameter value using bracket notation."""
        return self.get(name)
    
    def __setitem__(self, name: str, value: Any):
        """Set parameter value using bracket notation."""
        self.set(name, value)
    
    def __contains__(self, name: str) -> bool:
        """Check if parameter exists."""
        return name.upper() in self.params
    
    def __repr__(self) -> str:
        return f"Parameters(nparams={len(self.params)}, nvalues={len(self.values)})"


def read_parameter_file(param_file: str) -> Dict[str, Any]:
    """
    Simple function to read a parameter file and return values.
    
    Args:
        param_file: Path to parameter file
    
    Returns:
        Dictionary of parameter values
    """
    params = Parameters(param_file)
    return params.values
