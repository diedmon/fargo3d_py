"""
Compare outputs between FARGO3D (C) and fargo3d_py (Python).

This script reads binary .dat files from FARGO3D and HDF5 files from fargo3d_py
and compares them to identify logic mismatches.
"""

import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, 'E:/Python environment/experiment/fargo3d_py')

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False
    print("ERROR: h5py is required")


def read_fargo3d_binary(filepath, shape=None):
    """
    Read a FARGO3D binary .dat file.
    
    FARGO3D binary format:
    - Data is stored as Fortran-style (column-major) binary
    - Single precision floats (4 bytes)
    """
    if not os.path.exists(filepath):
        return None
    
    # Read binary data
    data = np.fromfile(filepath, dtype=np.float32)
    
    # Reshape if shape is provided
    if shape is not None:
        # FARGO3D uses Fortran ordering (column-major)
        data = data.reshape(shape, order='F')
    
    return data


def read_fargo3d_py_hdf5(filepath, field_name):
    """
    Read a field from fargo3d_py HDF5 file.
    """
    if not os.path.exists(filepath):
        return None
    
    with h5py.File(filepath, 'r') as f:
        if 'gas' in f:
            gas = f['gas']
            if field_name in gas:
                return gas[field_name][()]
    return None


def compare_field(field_name, output_idx, fargo3d_dir, fargo3d_py_dir, shape, verbose=True):
    """
    Compare a single field between FARGO3D and fargo3d_py.
    
    Args:
        field_name: Field name (e.g., 'dens', 'vx', 'vy', 'vz')
        output_idx: Output index (0, 1, 2, ...)
        fargo3d_dir: FARGO3D output directory
        fargo3d_py_dir: fargo3d_py output directory
        shape: Grid shape (nx, ny, nz)
        verbose: Print details
    
    Returns:
        Dictionary with comparison results
    """
    results = {
        'field': field_name,
        'output_idx': output_idx,
        'exists_c': False,
        'exists_py': False,
        'shape_match': False,
        'max_diff': None,
        'mean_diff': None,
        'rel_diff': None,
        'correlation': None,
    }
    
    # Read FARGO3D data
    c_file = os.path.join(fargo3d_dir, f'gas{field_name}{output_idx}.dat')
    if os.path.exists(c_file):
        results['exists_c'] = True
        data_c = read_fargo3d_binary(c_file, shape)
    else:
        if verbose:
            print(f"  WARNING: FARGO3D file not found: {c_file}")
        return results
    
    # Read fargo3d_py data
    py_file = os.path.join(fargo3d_py_dir, f'output{output_idx:05d}.h5')
    if os.path.exists(py_file):
        results['exists_py'] = True
        data_py = read_fargo3d_py_hdf5(py_file, field_name)
    else:
        if verbose:
            print(f"  WARNING: fargo3d_py file not found: {py_file}")
        return results
    
    if data_c is None or data_py is None:
        return results
    
    # Check shapes
    if verbose:
        print(f"  FARGO3D shape: {data_c.shape}")
        print(f"  fargo3d_py shape: {data_py.shape}")
    
    results['shape_match'] = data_c.shape == data_py.shape
    
    if not results['shape_match']:
        # Try to reshape or transpose
        if verbose:
            print(f"  Shape mismatch! Trying to compare anyway...")
        
        # Flatten and compare
        data_c_flat = data_c.flatten()
        data_py_flat = data_py.flatten()
        
        min_len = min(len(data_c_flat), len(data_py_flat))
        data_c_flat = data_c_flat[:min_len]
        data_py_flat = data_py_flat[:min_len]
    else:
        data_c_flat = data_c.flatten()
        data_py_flat = data_py.flatten()
    
    # Compute differences
    diff = data_c_flat - data_py_flat
    results['max_diff'] = float(np.max(np.abs(diff)))
    results['mean_diff'] = float(np.mean(np.abs(diff)))
    
    # Relative difference (avoid division by zero)
    abs_c = np.abs(data_c_flat)
    abs_py = np.abs(data_py_flat)
    max_abs = np.maximum(abs_c, abs_py)
    max_abs = np.where(max_abs > 1e-30, max_abs, 1e-30)
    rel_diff = np.abs(diff) / max_abs
    results['rel_diff'] = float(np.mean(rel_diff))
    
    # Correlation
    if len(data_c_flat) > 1:
        results['correlation'] = float(np.corrcoef(data_c_flat, data_py_flat)[0, 1])
    
    if verbose:
        print(f"  Max difference: {results['max_diff']:.6e}")
        print(f"  Mean difference: {results['mean_diff']:.6e}")
        print(f"  Mean relative diff: {results['rel_diff']:.6e}")
        print(f"  Correlation: {results['correlation']:.6f}")
    
    return results


def compare_outputs(fargo3d_dir, fargo3d_py_dir, nx=100, ny=80, nz=20, num_outputs=10):
    """
    Compare all outputs between FARGO3D and fargo3d_py.
    
    Args:
        fargo3d_dir: FARGO3D output directory
        fargo3d_py_dir: fargo3d_py output directory
        nx, ny, nz: Grid dimensions
        num_outputs: Number of outputs to compare
    """
    print("=" * 70)
    print("Comparing FARGO3D and fargo3d_py outputs")
    print("=" * 70)
    print(f"FARGO3D directory: {fargo3d_dir}")
    print(f"fargo3d_py directory: {fargo3d_py_dir}")
    print(f"Grid: {nx} x {ny} x {nz}")
    print("=" * 70)
    
    shape = (nx, ny, nz)
    fields = ['dens', 'vx', 'vy', 'vz', 'energy']
    
    all_results = []
    
    for output_idx in range(num_outputs):
        print(f"\n{'='*70}")
        print(f"Output {output_idx}")
        print("=" * 70)
        
        for field_name in fields:
            print(f"\nField: {field_name}")
            results = compare_field(
                field_name, output_idx, 
                fargo3d_dir, fargo3d_py_dir, 
                shape
            )
            results['output_idx'] = output_idx
            all_results.append(results)
            
            if results['max_diff'] is not None:
                # Check if difference is significant
                if results['rel_diff'] > 0.01:  # 1% relative difference
                    print(f"  *** SIGNIFICANT DIFFERENCE DETECTED ***")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    for field_name in fields:
        field_results = [r for r in all_results if r['field'] == field_name]
        if field_results:
            max_diffs = [r['max_diff'] for r in field_results if r['max_diff'] is not None]
            rel_diffs = [r['rel_diff'] for r in field_results if r['rel_diff'] is not None]
            
            if max_diffs:
                print(f"\n{field_name}:")
                print(f"  Max absolute diff across outputs: {max(max_diffs):.6e}")
                print(f"  Mean relative diff across outputs: {np.mean(rel_diffs):.6e}")
    
    return all_results


def detailed_comparison(fargo3d_dir, fargo3d_py_dir, output_idx=0, nx=100, ny=80, nz=20):
    """
    Detailed comparison of a single output.
    
    This analyzes where the differences are largest.
    """
    print("=" * 70)
    print(f"Detailed comparison for output {output_idx}")
    print("=" * 70)
    
    shape = (nx, ny, nz)
    
    # Read density from both
    dens_c = read_fargo3d_binary(os.path.join(fargo3d_dir, f'gasdens{output_idx}.dat'), shape)
    dens_py = read_fargo3d_py_hdf5(os.path.join(fargo3d_py_dir, f'output{output_idx:05d}.h5'), 'dens')
    
    if dens_c is None or dens_py is None:
        print("ERROR: Could not read density data")
        return
    
    print(f"\nDensity statistics:")
    print(f"  FARGO3D: min={dens_c.min():.6e}, max={dens_c.max():.6e}, mean={dens_c.mean():.6e}")
    print(f"  fargo3d_py: min={dens_py.min():.6e}, max={dens_py.max():.6e}, mean={dens_py.mean():.6e}")
    
    # Compute difference map
    diff = dens_c - dens_py
    
    print(f"\nDifference statistics:")
    print(f"  Min: {diff.min():.6e}")
    print(f"  Max: {diff.max():.6e}")
    print(f"  Mean: {diff.mean():.6e}")
    print(f"  Std: {diff.std():.6e}")
    
    # Find where differences are largest
    abs_diff = np.abs(diff)
    max_idx = np.unravel_index(np.argmax(abs_diff), abs_diff.shape)
    print(f"\nLargest difference at index: {max_idx}")
    print(f"  FARGO3D value: {dens_c[max_idx]:.6e}")
    print(f"  fargo3d_py value: {dens_py[max_idx]:.6e}")
    print(f"  Difference: {diff[max_idx]:.6e}")
    
    # Compare velocity fields
    for vfield in ['vx', 'vy', 'vz']:
        v_c = read_fargo3d_binary(os.path.join(fargo3d_dir, f'gas{vfield}{output_idx}.dat'), shape)
        v_py = read_fargo3d_py_hdf5(os.path.join(fargo3d_py_dir, f'output{output_idx:05d}.h5'), vfield)
        
        if v_c is not None and v_py is not None:
            v_diff = v_c - v_py
            print(f"\n{vfield} statistics:")
            print(f"  FARGO3D: min={v_c.min():.6e}, max={v_c.max():.6e}, mean={v_c.mean():.6e}")
            print(f"  fargo3d_py: min={v_py.min():.6e}, max={v_py.max():.6e}, mean={v_py.mean():.6e}")
            print(f"  Diff: min={v_diff.min():.6e}, max={v_diff.max():.6e}, mean={v_diff.mean():.6e}")
    
    # Check if the difference is systematic (e.g., rotation, transposition)
    print("\n" + "=" * 70)
    print("Checking for systematic differences...")
    print("=" * 70)
    
    # Check if transposed
    diff_transposed = dens_c - dens_py.T
    if np.mean(np.abs(diff_transposed)) < np.mean(np.abs(diff)):
        print("  Data might be TRANSPOSED!")
        print(f"  Original diff mean: {np.mean(np.abs(diff)):.6e}")
        print(f"  Transposed diff mean: {np.mean(np.abs(diff_transposed)):.6e}")
    
    # Check different axis orderings
    for order in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        try:
            dens_py_reordered = np.transpose(dens_py, order)
            diff_reordered = dens_c - dens_py_reordered
            mean_diff = np.mean(np.abs(diff_reordered))
            if mean_diff < np.mean(np.abs(diff)) * 0.1:
                print(f"  Data order might be: {order}")
                print(f"  Diff mean with this order: {mean_diff:.6e}")
        except:
            pass


def check_grid_alignment(fargo3d_dir, fargo3d_py_dir):
    """
    Check if the grids are aligned correctly.
    """
    print("\n" + "=" * 70)
    print("Checking grid alignment")
    print("=" * 70)
    
    # Read domain files from FARGO3D
    domain_x = np.fromfile(os.path.join(fargo3d_dir, 'domain_x.dat'), dtype=np.float64)
    domain_y = np.fromfile(os.path.join(fargo3d_dir, 'domain_y.dat'), dtype=np.float64)
    domain_z = np.fromfile(os.path.join(fargo3d_dir, 'domain_z.dat'), dtype=np.float64)
    
    print(f"\nFARGO3D grid:")
    print(f"  X: {len(domain_x)} points, min={domain_x.min():.6f}, max={domain_x.max():.6f}")
    print(f"  Y: {len(domain_y)} points, min={domain_y.min():.6f}, max={domain_y.max():.6f}")
    print(f"  Z: {len(domain_z)} points, min={domain_z.min():.6f}, max={domain_z.max():.6f}")
    
    # Read grid from fargo3d_py
    py_file = os.path.join(fargo3d_py_dir, 'output00000.h5')
    if os.path.exists(py_file):
        with h5py.File(py_file, 'r') as f:
            if 'grid' in f:
                grid = f['grid']
                xmed = grid['xmed'][()]
                ymed = grid['ymed'][()]
                zmed = grid['zmed'][()]
                
                print(f"\nfargo3d_py grid:")
                print(f"  X: {len(xmed)} points, min={xmed.min():.6f}, max={xmed.max():.6f}")
                print(f"  Y: {len(ymed)} points, min={ymed.min():.6f}, max={ymed.max():.6f}")
                print(f"  Z: {len(zmed)} points, min={zmed.min():.6f}, max={zmed.max():.6f}")
                
                # Compare grid coordinates
                print(f"\nGrid coordinate differences:")
                
                # Domain files contain boundaries, not cell centers
                # Let's check if the boundaries match
                print(f"  X boundaries: FARGO3D has {len(domain_x)} points")
                print(f"  Y boundaries: FARGO3D has {len(domain_y)} points")
                print(f"  Z boundaries: FARGO3D has {len(domain_z)} points")
                
                # Check if nx, ny, nz match
                nx_fargo3d = len(domain_x) - 1
                ny_fargo3d = len(domain_y) - 1
                nz_fargo3d = len(domain_z) - 1
                
                print(f"\n  FARGO3D cell counts: nx={nx_fargo3d}, ny={ny_fargo3d}, nz={nz_fargo3d}")
                print(f"  fargo3d_py cell counts: nx={len(xmed)}, ny={len(ymed)}, nz={len(zmed)}")


if __name__ == "__main__":
    fargo3d_dir = "E:/Python environment/experiment/fargo3d/outputs/p3diso"
    fargo3d_py_dir = "E:/Python environment/experiment/fargo3d_py/examples/outputs/p3diso"
    
    # Check if directories exist
    if not os.path.exists(fargo3d_dir):
        print(f"ERROR: FARGO3D output directory not found: {fargo3d_dir}")
        sys.exit(1)
    
    if not os.path.exists(fargo3d_py_dir):
        print(f"ERROR: fargo3d_py output directory not found: {fargo3d_py_dir}")
        sys.exit(1)
    
    # First check grid alignment
    check_grid_alignment(fargo3d_dir, fargo3d_py_dir)
    
    # Detailed comparison for first output
    detailed_comparison(fargo3d_dir, fargo3d_py_dir, output_idx=0, nx=100, ny=80, nz=20)
    
    # Compare multiple outputs
    compare_outputs(fargo3d_dir, fargo3d_py_dir, nx=100, ny=80, nz=20, num_outputs=10)