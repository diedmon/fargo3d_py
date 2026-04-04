"""
Run p3diso for 10 steps and compare with FARGO3D output.
Tests the Van Leer slope limiter fix.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch

from examples.p3diso import (
    get_p3diso_config, get_p3diso_test_config,
    HDF5Simulation, init_p3diso_conditions, apply_boundary_config,
)
from fargo3d.core.grid import CoordinateSystem

# Try to load FARGO3D output as reference
def load_fargo3d_binary(path):
    """Load FARGO3D binary output."""
    return np.fromfile(path, dtype=np.float64)


def compare_with_fargo3d(output_base, step):
    """Compare Python output with FARGO3D binary output."""
    fargo_base = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    results = {}
    for field_name in ['Density', 'Vx', 'Vy', 'Vz']:
        python_field_path = os.path.join(output_base, f"gas_{field_name.lower()}_step{step:04d}.npy")
        fargo_field_path = os.path.join(fargo_base, f"{field_name}{step+1}.bin")
        
        if os.path.exists(python_field_path):
            python_data = np.load(python_field_path)
        else:
            print(f"  Missing: {python_field_path}")
            continue
        
        if os.path.exists(fargo_field_path):
            fargo_raw = np.fromfile(fargo_field_path, dtype=np.float64)
            # FARGO3D stores active cells only: nx*ny*nz
            fargo_data = fargo_raw.reshape((100, 80, 20))  # active cells
        else:
            print(f"  Missing: {fargo_field_path}")
            continue
        
        # Extract Python active cells
        nghy, nghz = 3, 3
        py_active = python_data[:, nghy:nghy+80, nghz:nghz+20]
        
        # Compare
        fargo_abs = np.abs(fargo_data).max()
        rel_err = np.abs(py_active - fargo_data).max() / (fargo_abs + 1e-30) * 100
        rms_rel = np.sqrt(np.mean((py_active - fargo_data)**2)) / (fargo_abs + 1e-30) * 100
        
        results[field_name] = {
            'max_rel_pct': rel_err,
            'rms_rel_pct': rms_rel,
            'py_max': py_active.max(),
            'py_min': py_active.min(),
            'fargo_max': fargo_data.max(),
            'fargo_min': fargo_data.min(),
        }
    
    return results


def main():
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True
    
    np.random.seed(42)
    torch.manual_seed(42)

    print("=" * 60)
    print("Testing Van Leer slope limiter fix - p3diso 10 steps")
    print("=" * 60)

    use_gpu = torch.cuda.is_available()
    print(f"\nGPU: {torch.cuda.get_device_name(0) if use_gpu else 'N/A'}")
    print(f"PyTorch: {torch.__version__}")

    config = get_p3diso_config()
    
    # Ensure no planets for direct comparison
    config['PLANETS'] = []
    
    output_dir = "outputs/p3diso_vanleer_test"
    config['OUTPUTDIR'] = output_dir
    config['NTOT'] = 10
    config['DT'] = 0.04   # Total time
    config['NINTERM'] = 10  # Output at step 10

    # Create simulation
    sim = HDF5Simulation(
        config=config,
        setup_name='p3diso',
        use_gpu=use_gpu,
        resume_from=None,
        output_dir=output_dir,
    )
    sim.coordinate_system = CoordinateSystem.SPHERICAL
    
    apply_boundary_config(sim)
    sim.init_conditions = lambda: init_p3diso_conditions(sim, adiabatic=False)

    # Run
    print("\nRunning 10 steps...")
    sim.run()

    # Compare
    print("\n" + "=" * 60)
    print("Comparison with FARGO3D (Step 10)")
    print("=" * 60)
    
    results = compare_with_fargo3d(output_dir, 10)
    
    if results:
        print(f"\n{'Field':<10} {'Max Rel%':<12} {'RMS Rel%':<12} {'Py Range':<30} {'FARGO Range':<30}")
        print("-" * 100)
        for name, data in results.items():
            print(f"{name:<10} {data['max_rel_pct']:>10.4f}% {data['rms_rel_pct']:>10.4f}%  "
                  f"[{data['py_min']:+.4e}, {data['py_max']:+.4e}]    "
                  f"[{data['fargo_min']:+.4e}, {data['fargo_max']:+.4e}]")
    else:
        print("No comparison data available")


if __name__ == "__main__":
    main()
