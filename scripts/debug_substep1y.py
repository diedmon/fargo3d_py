"""Debug substep1_y path for SPHERICAL."""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
from fargo3d.hydro.pressure import compute_pressure_iso
from fargo3d.hydro.sources import substep1_y
from examples.p3diso import init_p3diso_conditions, HDF5Simulation, get_p3diso_config, apply_boundary_config


def debug_substep1_y():
    config = get_p3diso_config()
    config['NTOT'] = 1
    config['NINTERM'] = 1
    
    sim = HDF5Simulation(
        config=config,
        setup_name='p3diso',
        use_gpu=torch.cuda.is_available(),
        output_dir=config.get('OUTPUTDIR', 'outputs/p3diso'),
    )
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    apply_boundary_config(sim)
    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic=False)
    
    sim.init_conditions()
    sim._prepare_initial_boundaries_and_damping()
    
    grid = sim.grid
    fluid = sim.fluids[0]
    dt = 0.314159265359
    
    # Compute pressure
    pressure = compute_pressure_iso(fluid.density.data, fluid.energy.data)
    
    # Compute potential
    device = fluid.density.data.device
    dtype = fluid.density.data.dtype
    r = torch.tensor(grid.ymed, device=device, dtype=dtype).view(1, -1, 1)
    potential = -1.0 / r
    
    print("Fluid field shapes:")
    print(f"  density.data: {fluid.density.data.shape}")
    print(f"  vx.data: {fluid.vx.data.shape}")
    print(f"  vy.data: {fluid.vy.data.shape}")
    print(f"  vy_temp.data: {fluid.vy_temp.data.shape}")
    print(f"  vz.data: {fluid.vz.data.shape}")
    print(f"  Grid: nx={grid.nx}, ny={grid.ny}, nz={grid.nz}")
    print(f"  Ghost: nghx={grid.nghx}, nghy={grid.nghy}, nghz={grid.nghz}")
    print(f"  ymed shape: {grid.ymed.shape}")
    print(f"  ymin shape: {grid.ymin.shape}")
    
    print(f"\nCoordinate system: {grid.coordsys.name}")
    
    # Check pressure shape
    print(f"  pressure shape: {pressure.shape}")
    print(f"  potential shape: {potential.shape}")
    
    # Check coordsys comparison
    print(f"\nGrid coordsys.name: '{grid.coordsys.name}'")
    print(f"  == 'SPHERICAL': {grid.coordsys.name == 'SPHERICAL'}")
    
    nghy = grid.nghy
    nghz = grid.nghz
    
    # Check what _extract_active_cells would return
    density_a, has_ghost, slices = substep1_y.__globals__['_extract_active_cells'](
        fluid.density.data, grid
    )
    print(f"\nExtract active cells:")
    print(f"  density_a shape: {density_a.shape}, has_ghost: {has_ghost}, slices: {slices}")
    
    # Before substep1_y
    print(f"\nBefore substep1_y:")
    print(f"  vy.min: {fluid.vy.data.min():.6e}")
    print(f"  vy.max: {fluid.vy.data.max():.6e}")
    print(f"  vy_temp.min: {fluid.vy_temp.data.min():.6e}")
    print(f"  vy_temp.max: {fluid.vy_temp.data.max():.6e}")
    
    # Run substep1_y
    substep1_y(
        fluid.density.data, fluid.vx.data, fluid.vy.data, fluid.vz.data,
        fluid.vy_temp.data, grid, dt,
        G=1.0, MSTAR=1.0, omega_frame=1.0,
        pressure=pressure, potential=potential,
    )
    
    print(f"\nAfter substep1_y:")
    print(f"  vy.min: {fluid.vy.data.min():.6e}")
    print(f"  vy.max: {fluid.vy.data.max():.6e}")
    print(f"  vy_temp.min: {fluid.vy_temp.data.min():.6e}")
    print(f"  vy_temp.max: {fluid.vy_temp.data.max():.6e}")
    
    # Check active cells
    vy_temp_active = fluid.vy_temp.data[nghy:nghy+grid.ny, nghz:nghz+grid.nz]
    print(f"\n  vy_temp active cell stats:")
    print(f"    mean: {vy_temp_active.mean():.6e}")
    print(f"    min: {vy_temp_active.min():.6e}")
    print(f"    max: {vy_temp_active.max():.6e}")
    
    # Check if shape mismatch
    print(f"\n  vy_temp.data shape: {fluid.vy_temp.data.shape}")
    print(f"  Expected: ({grid.nx + 2*grid.nghx}, {grid.ny + 2*grid.nghy}, {grid.nz + 2*grid.nghz})")
    print(f"    = ({grid.nx}, {grid.ny + 2*grid.nghy}, {grid.nz + 2*grid.nghz})")


if __name__ == "__main__":
    debug_substep1_y()