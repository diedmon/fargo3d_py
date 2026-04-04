"""
Diagnostic script to trace vy/vz divergence between Python and FARGO3D.

This script compares outputs at each step to identify where the divergence starts.
"""

import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def read_fargo3d_output(output_dir, output_num, field_name):
    """Read FARGO3D binary output file."""
    filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
    if not os.path.exists(filename):
        return None
    
    # FARGO3D outputs are float64, Fortran ordering
    data = np.fromfile(filename, dtype=np.float64)
    
    # Grid dimensions from p3diso
    nx, ny, nz = 100, 80, 20
    data = data.reshape(nx, ny, nz, order='F')
    
    return data


def read_python_output(output_dir, output_num):
    """Read Python HDF5 output file."""
    try:
        import h5py
    except ImportError:
        return None
    
    filename = os.path.join(output_dir, f"output{output_num:05d}.h5")
    if not os.path.exists(filename):
        return None
    
    result = {}
    with h5py.File(filename, 'r') as f:
        if 'gas' in f:
            fluid = f['gas']
        else:
            fluid = f
        
        result['density'] = fluid['density'][()]
        result['vx'] = fluid['vx'][()]
        result['vy'] = fluid['vy'][()]
        result['vz'] = fluid['vz'][()]
        result['timestep'] = f.attrs.get('timestep', output_num * 10)
        result['physical_time'] = f.attrs.get('physical_time', 0.0)
    
    return result


def compare_fields(py_data, c_data, field_name):
    """Compare Python and C fields, returning relative error statistics."""
    if py_data is None or c_data is None:
        return None
    
    # Handle CUDA tensors
    if hasattr(py_data, 'cpu'):
        py_data = py_data.cpu().numpy()
    elif hasattr(py_data, 'numpy'):
        py_data = py_data.numpy()
    
    # Compute statistics
    abs_diff = np.abs(py_data - c_data)
    rel_diff = abs_diff / (np.abs(c_data) + 1e-30)
    
    # Compute correlation (handle NaN)
    py_flat = py_data.flatten()
    c_flat = c_data.flatten()
    
    # Check for zero variance
    if np.std(py_flat) < 1e-20 or np.std(c_flat) < 1e-20:
        correlation = 1.0 if np.allclose(py_flat, c_flat) else 0.0
    else:
        correlation = np.corrcoef(py_flat, c_flat)[0, 1]
    
    return {
        'field': field_name,
        'max_abs_diff': np.max(abs_diff),
        'mean_abs_diff': np.mean(abs_diff),
        'max_rel_diff': np.max(rel_diff),
        'mean_rel_diff': np.mean(rel_diff),
        'correlation': correlation,
        'py_min': np.min(py_data),
        'py_max': np.max(py_data),
        'py_mean': np.mean(py_data),
        'c_min': np.min(c_data),
        'c_max': np.max(c_data),
        'c_mean': np.mean(c_data),
    }


def run_comparison():
    """Compare existing outputs between Python and FARGO3D."""
    print("=" * 70)
    print("Comparing Python and FARGO3D outputs")
    print("=" * 70)
    
    # Paths
    fargo3d_output_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    python_output_dir = r"E:\Python environment\experiment\fargo3d_py\examples\outputs\p3diso"
    
    # Check if directories exist
    if not os.path.exists(fargo3d_output_dir):
        print(f"ERROR: FARGO3D output directory not found: {fargo3d_output_dir}")
        return
    
    if not os.path.exists(python_output_dir):
        print(f"ERROR: Python output directory not found: {python_output_dir}")
        print("Run the Python simulation first.")
        return
    
    # Check available outputs
    fargo3d_outputs = []
    for i in range(20):
        if os.path.exists(os.path.join(fargo3d_output_dir, f"gasdens{i}.dat")):
            fargo3d_outputs.append(i)
    
    python_outputs = []
    for i in range(20):
        if os.path.exists(os.path.join(python_output_dir, f"output{i:05d}.h5")):
            python_outputs.append(i)
    
    print(f"FARGO3D outputs found: {fargo3d_outputs}")
    print(f"Python outputs found: {python_outputs}")
    
    # Compare each output
    results_by_step = {}
    
    for output_num in fargo3d_outputs:
        if output_num not in python_outputs:
            continue
        
        print(f"\n--- Output {output_num} ---")
        
        # Read FARGO3D data
        c_density = read_fargo3d_output(fargo3d_output_dir, output_num, "dens")
        c_vx = read_fargo3d_output(fargo3d_output_dir, output_num, "vx")
        c_vy = read_fargo3d_output(fargo3d_output_dir, output_num, "vy")
        c_vz = read_fargo3d_output(fargo3d_output_dir, output_num, "vz")
        
        # Read Python data
        py_data = read_python_output(python_output_dir, output_num)
        if py_data is None:
            print(f"  Could not read Python output {output_num}")
            continue
        
        # Compare all fields
        results = {}
        results['density'] = compare_fields(py_data['density'], c_density, 'density')
        results['vx'] = compare_fields(py_data['vx'], c_vx, 'vx')
        results['vy'] = compare_fields(py_data['vy'], c_vy, 'vy')
        results['vz'] = compare_fields(py_data['vz'], c_vz, 'vz')
        
        results_by_step[output_num] = results
        
        # Print summary
        for field in ['density', 'vx', 'vy', 'vz']:
            stats = results[field]
            if stats:
                rel_diff_pct = stats['mean_rel_diff'] * 100
                print(f"  {field}: rel_diff={rel_diff_pct:.4f}%, corr={stats['correlation']:.6f}")
    
    # Print divergence analysis
    print("\n" + "=" * 70)
    print("DIVERGENCE ANALYSIS")
    print("=" * 70)
    
    print("\nMean relative difference by field and step:")
    print("-" * 70)
    print(f"{'Step':<8} {'density':<15} {'vx':<15} {'vy':<15} {'vz':<15}")
    print("-" * 70)
    
    for output_num in sorted(results_by_step.keys()):
        results = results_by_step[output_num]
        dens = results['density']['mean_rel_diff'] * 100 if results['density'] else 0
        vx = results['vx']['mean_rel_diff'] * 100 if results['vx'] else 0
        vy = results['vy']['mean_rel_diff'] * 100 if results['vy'] else 0
        vz = results['vz']['mean_rel_diff'] * 100 if results['vz'] else 0
        print(f"{output_num:<8} {dens:<15.4f} {vx:<15.4f} {vy:<15.4f} {vz:<15.4f}")
    
    # Detailed comparison for worst step
    if results_by_step:
        worst_step = max(results_by_step.keys(), key=lambda x: results_by_step[x]['vy']['mean_rel_diff'] if results_by_step[x]['vy'] else 0)
        
        print(f"\n" + "=" * 70)
        print(f"DETAILED ANALYSIS FOR OUTPUT {worst_step}")
        print("=" * 70)
        
        results = results_by_step[worst_step]
        for field in ['density', 'vx', 'vy', 'vz']:
            stats = results[field]
            if stats:
                print(f"\n{field}:")
                print(f"  Python: min={stats['py_min']:.6e}, max={stats['py_max']:.6e}, mean={stats['py_mean']:.6e}")
                print(f"  FARGO3D: min={stats['c_min']:.6e}, max={stats['c_max']:.6e}, mean={stats['c_mean']:.6e}")
                print(f"  Max rel diff: {stats['max_rel_diff']*100:.2f}%")
                print(f"  Mean rel diff: {stats['mean_rel_diff']*100:.2f}%")


if __name__ == "__main__":
    run_comparison()