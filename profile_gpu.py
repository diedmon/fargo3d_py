"""
GPU Profiling Script for FARGO3D Python

This script profiles the transport and source operations to identify
GPU bottlenecks using PyTorch profiler and CUDA events.

Usage:
    python profile_gpu.py
"""

import torch
import numpy as np
from torch.profiler import profile, record_function, ProfilerActivity

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")

# Import simulation components
import sys
sys.path.insert(0, 'E:/Python environment/experiment/fargo3d_py')

from fargo3d.core.grid import Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, create_fluids, GAS
from fargo3d.core.parameters import Parameters
from fargo3d.hydro.sources import Sources
from fargo3d.hydro.transport_new import Transport
from fargo3d.hydro.momenta import compute_all_momenta
from fargo3d.fargo.algorithm import fargo_step, fargo_shift, compute_vmed


def create_test_simulation(nx=128, ny=64, nz=32, use_gpu=True):
    """Create a test simulation with given grid size."""
    params = Parameters()
    params.set("NX", nx)
    params.set("NY", ny)
    params.set("NZ", nz)
    params.set("COORDINATESYSTEM", "spherical")
    params.set("XMIN", 0.0)
    params.set("XMAX", 2.0 * np.pi)
    params.set("YMIN", 0.4)
    params.set("YMAX", 2.5)
    params.set("ZMIN", np.pi/2 - 0.3)
    params.set("ZMAX", np.pi/2 + 0.3)
    params.set("OMEGAFRAME", 1.0)
    params.set("CFL", 0.5)
    params.set("CS", 0.05)
    
    grid = Grid(
        nx=nx, ny=ny, nz=nz,
        coordsys=CoordinateSystem.SPHERICAL,
        xmin_val=0.0, xmax=2.0 * np.pi,
        ymin_val=0.4, ymax=2.5,
        zmin_val=np.pi/2 - 0.3, zmax=np.pi/2 + 0.3,
    )
    
    fluids = create_fluids(
        nfluids=1,
        fluid_types=[GAS],
        fluid_names=["gas"],
        nx=nx, ny=ny, nz=nz,
        grid=grid,
        use_gpu=use_gpu,
    )
    
    # Initialize with Keplerian disk
    fluid = fluids[0]
    nghy = grid.nghy
    nghz = grid.nghz
    
    for j in range(nghy, nghy + ny):
        r = grid.ymed[j]
        sigma = 1.0 / r  # Surface density ∝ 1/r
        omega_k = 1.0 / (r ** 1.5)  # Keplerian frequency
        v_phi = r * omega_k - r * 1.0  # Subtract frame velocity
        
        fluid.density.data[:, j, :] = sigma
        fluid.vx.data[:, j, :] = v_phi
    
    fluid.vy.data.fill_(0.0)
    fluid.vz.data.fill_(0.0)
    
    if use_gpu and torch.cuda.is_available():
        fluid.density.data = fluid.density.data.cuda()
        fluid.vx.data = fluid.vx.data.cuda()
        fluid.vy.data = fluid.vy.data.cuda()
        fluid.vz.data = fluid.vz.data.cuda()
    
    return grid, fluid, params


def profile_with_cuda_events(func, args, kwargs, warmup=3, repeat=10, name="Function"):
    """
    Profile a function using CUDA events for accurate GPU timing.
    
    Args:
        func: Function to profile
        args: Positional arguments
        kwargs: Keyword arguments
        warmup: Number of warmup iterations
        repeat: Number of timed iterations
        name: Function name for output
    
    Returns:
        Mean time in milliseconds
    """
    device = args[0].density.data.device if hasattr(args[0], 'density') else torch.device('cpu')
    
    if device.type != 'cuda':
        # CPU timing
        import time
        for _ in range(warmup):
            func(*args, **kwargs)
        
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            func(*args, **kwargs)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        mean_time = np.mean(times)
        std_time = np.std(times)
        print(f"{name}: {mean_time:.2f} ± {std_time:.2f} ms (CPU)")
        return mean_time
    
    # GPU timing with CUDA events
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    # Warmup
    for _ in range(warmup):
        func(*args, **kwargs)
    torch.cuda.synchronize()
    
    # Timed runs
    times = []
    for _ in range(repeat):
        start_event.record()
        func(*args, **kwargs)
        end_event.record()
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))
    
    mean_time = np.mean(times)
    std_time = np.std(times)
    print(f"{name}: {mean_time:.2f} ± {std_time:.2f} ms (GPU)")
    return mean_time


def profile_with_torch_profiler(func, args, kwargs, name="Function"):
    """
    Profile using PyTorch profiler to get detailed kernel breakdown.
    
    Returns the profiler table for analysis.
    """
    print(f"\n{'='*60}")
    print(f"PyTorch Profiler Results for {name}")
    print('='*60)
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        with record_function(name):
            func(*args, **kwargs)
    
    # Print summary
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    
    # Export for TensorBoard
    # prof.export_chrome_trace(f"{name.replace(' ', '_')}.json")
    
    return prof


def main():
    """Run profiling tests."""
    print("="*60)
    print("GPU Profiling for FARGO3D Python")
    print("="*60)
    
    # Create test simulation
    print("\nCreating test simulation...")
    grid, fluid, params = create_test_simulation(nx=128, ny=64, nz=32, use_gpu=True)
    print(f"Grid: {grid.nx} × {grid.ny} × {grid.nz} = {grid.nx * grid.ny * grid.nz:,} cells")
    
    # Initialize handlers
    sources = Sources(grid, params)
    transport = Transport(grid, params)
    omega_frame = params.get("OMEGAFRAME", 1.0)
    dt = 0.001  # Fixed timestep for profiling
    
    # Warmup
    print("\nWarming up...")
    for _ in range(3):
        sources(fluid, dt)
        compute_all_momenta(fluid, grid, omega_frame)
        transport(fluid, dt, isothermal=True)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    print("\n" + "="*60)
    print("TIMING RESULTS")
    print("="*60)
    
    # Profile individual components
    results = {}
    
    # 1. Sources
    results['sources'] = profile_with_cuda_events(
        sources, [fluid, dt], {},
        warmup=3, repeat=10, name="Sources"
    )
    
    # 2. Momenta computation
    results['momenta'] = profile_with_cuda_events(
        compute_all_momenta, [fluid, grid, omega_frame], {},
        warmup=3, repeat=10, name="Compute Momenta"
    )
    
    # 3. Z Transport
    from fargo3d.hydro.transport_new import transport_z_momentum
    results['transport_z'] = profile_with_cuda_events(
        transport_z_momentum, [fluid, grid, dt], {},
        warmup=3, repeat=10, name="Z Transport"
    )
    
    # 4. Y Transport
    from fargo3d.hydro.transport_new import transport_y_momentum
    results['transport_y'] = profile_with_cuda_events(
        transport_y_momentum, [fluid, grid, dt], {},
        warmup=3, repeat=10, name="Y Transport"
    )
    
    # 5. FARGO step (residual computation)
    results['fargo_step'] = profile_with_cuda_events(
        fargo_step, [fluid, grid, dt, omega_frame, True], {},
        warmup=3, repeat=10, name="FARGO Step"
    )
    
    # 6. X Transport
    from fargo3d.hydro.transport_new import transport_x_momentum
    results['transport_x'] = profile_with_cuda_events(
        transport_x_momentum, [fluid, grid, dt], {},
        warmup=3, repeat=10, name="X Transport"
    )
    
    # 7. FARGO shift
    results['fargo_shift'] = profile_with_cuda_events(
        fargo_shift, [fluid, grid, omega_frame, True], {},
        warmup=3, repeat=10, name="FARGO Shift"
    )
    
    # Total per-step time
    total = sum(results.values())
    
    print("\n" + "="*60)
    print("BREAKDOWN")
    print("="*60)
    for name, time in sorted(results.items(), key=lambda x: -x[1]):
        pct = 100.0 * time / total
        print(f"{name:20s}: {time:6.2f} ms ({pct:5.1f}%)")
    
    print("-"*60)
    print(f"{'TOTAL':20s}: {total:6.2f} ms")
    
    # Detailed profiler run for the worst component
    worst_component = max(results, key=results.get)
    print(f"\n{'='*60}")
    print(f"DETAILED PROFILE FOR WORST COMPONENT: {worst_component}")
    print("="*60)
    
    if worst_component == 'sources':
        profile_with_torch_profiler(sources, [fluid, dt], {}, name="Sources")
    elif worst_component == 'momenta':
        profile_with_torch_profiler(compute_all_momenta, [fluid, grid, omega_frame], {}, name="Momenta")
    elif worst_component == 'transport_z':
        profile_with_torch_profiler(transport_z_momentum, [fluid, grid, dt], {}, name="Z Transport")
    elif worst_component == 'transport_y':
        profile_with_torch_profiler(transport_y_momentum, [fluid, grid, dt], {}, name="Y Transport")
    elif worst_component == 'transport_x':
        profile_with_torch_profiler(transport_x_momentum, [fluid, grid, dt], {}, name="X Transport")
    elif worst_component == 'fargo_step':
        profile_with_torch_profiler(fargo_step, [fluid, grid, dt, omega_frame, True], {}, name="FARGO Step")
    elif worst_component == 'fargo_shift':
        profile_with_torch_profiler(fargo_shift, [fluid, grid, omega_frame, True], {}, name="FARGO Shift")
    
    # Memory usage
    if torch.cuda.is_available():
        print("\n" + "="*60)
        print("GPU MEMORY USAGE")
        print("="*60)
        print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        print(f"Cached: {torch.cuda.memory_reserved() / 1024**2:.1f} MB")
        print(f"Max Allocated: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()