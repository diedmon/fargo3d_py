"""Check if potential computation uses correct ymed coordinates."""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fargo3d.core.grid import Grid, CoordinateSystem

# Create grid matching p3diso
grid = Grid(
    nx=100, ny=80, nz=20,
    coordsys=CoordinateSystem.SPHERICAL,
    xmin_val=-np.pi, xmax=np.pi,
    ymin_val=0.6, ymax=1.5,
    zmin_val=1.4207963267949, zmax=np.pi/2,
    spacing_x="uniform",
    spacing_y="uniform",
    spacing_z="uniform",
    nghx=0,
    nghy=3,
    nghz=3,
)

print("Grid ymed shape:", grid.ymed.shape)
print("Grid ymed first 5:", grid.ymed[:5])
print("Grid ymed last 5:", grid.ymed[-5:])
print("Grid ymed[3:5]:", grid.ymed[3:6])  # ghost to active boundary

# Check potential computation
potential = -1.0 / grid.ymed  # -GM/r

print("\nGrid ymin shape:", grid.ymin.shape)
print("Grid ymin:", grid.ymin)
print("\nGrid ymed:", grid.ymed)

# Active cell y range
print(f"\nActive cell y index range: {grid.nghy} to {grid.nghy + grid.ny - 1}")
print(f"Active ymed range: {grid.ymed[grid.nghy]} to {grid.ymed[grid.nghy + grid.ny - 1]}")