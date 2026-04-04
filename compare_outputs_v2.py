"""
Compare FARGO3D and fargo3d_py outputs at t=0 (initial conditions).
"""

import numpy as np
import h5py
import os
import sys

# Paths
fargo3d_dir = 'E:/Python environment/experiment/fargo3d/outputs/p3diso'
py_dir = 'E:/Python environment/experiment/fargo3d_py/examples/outputs/p3diso'

# Grid dimensions (no ghost cells in output)
NX, NY, NZ = 100, 80, 20

print("=" * 70)
print("Comparing FARGO3D vs fargo3d_py Outputs")
print("=" * 70)
print(f"Grid: NX={NX}, NY={NY}, NZ={NZ}")
print(f"Total cells: {NX*NY*NZ:,}")
print()

# Read FARGO3D data (double precision, Fortran ordering)
def read_fargo3d_field(name, idx=0):
    """Read a FARGO3D binary output file."""
    filepath = os.path.join(fargo3d_dir, f'{name}{idx}.dat')
    if not os.path.exists(filepath):
        return None
    data = np.fromfile(filepath, dtype=np.float64)
    return data.reshape(NX, NY, NZ, order='F')

# Read fargo3d_py data
def read_py_field(field_name, idx=0):
    """Read a field from fargo3d_py HDF5 file."""
    filepath = os.path.join(py_dir, f'output{idx:05d}.h5')
    if not os.path.exists(filepath):
        return None
    with h5py.File(filepath, 'r') as f:
        if 'gas' in f and field_name in f['gas']:
            return f['gas'][field_name][()]
    return None

# Map field names between FARGO3D and fargo3d_py
FIELD_MAP = {
    'density': 'dens',
    'vx': 'vx',
    'vy': 'vy', 
    'vz': 'vz',
    'energy': 'energy',
}

def compare_field(name, idx=0):
    """Compare a single field between FARGO3D and fargo3d_py."""
    # Get FARGO3D field name
    c_name = FIELD_MAP.get(name, name)
    
    # Read data
    c_data = read_fargo3d_field(f'gas{c_name}', idx)
    py_data = read_py_field(name, idx)
    
    if c_data is None:
        print(f"{name}: FARGO3D file not found")
        return
    if py_data is None:
        print(f"{name}: fargo3d_py file not found")
        return
    
    # Statistics
    print(f"\n{name}:")
    print(f"  FARGO3D:    min={c_data.min():.6e}, max={c_data.max():.6e}, mean={c_data.mean():.6e}")
    print(f"  fargo3d_py: min={py_data.min():.6e}, max={py_data.max():.6e}, mean={py_data.mean():.6e}")
    
    # Difference
    diff = c_data - py_data
    max_abs_diff = np.max(np.abs(diff))
    mean_abs_diff = np.mean(np.abs(diff))
    
    # Relative difference
    rel_diff = np.mean(np.abs(diff) / (np.abs(c_data) + 1e-30))
    
    # Correlation
    corr = np.corrcoef(c_data.flatten(), py_data.flatten())[0, 1]
    
    print(f"  Max abs diff: {max_abs_diff:.6e}")
    print(f"  Mean abs diff: {mean_abs_diff:.6e}")
    print(f"  Mean relative diff: {rel_diff:.6e}")
    print(f"  Correlation: {corr:.10f}")
    
    if rel_diff < 1e-4:
        print(f"  [OK] EXCELLENT match (< 0.01% difference)")
    elif rel_diff < 1e-2:
        print(f"  [OK] GOOD match (< 1% difference)")
    else:
        print(f"  [!!] SIGNIFICANT difference (> 1%)")
    
    return {
        'name': name,
        'max_diff': max_abs_diff,
        'rel_diff': rel_diff,
        'correlation': corr
    }

# Compare all fields at output 0 (initial conditions)
print("Output 0 (Initial Conditions)")
print("-" * 70)

results = []
for field in ['density', 'vx', 'vy', 'vz', 'energy']:
    result = compare_field(field, idx=0)
    if result:
        results.append(result)

# Summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
for r in results:
    status = "OK" if r['rel_diff'] < 1e-4 else ("??" if r['rel_diff'] < 1e-2 else "!!")
    print(f"[{status}] {r['name']:8s}: rel_diff={r['rel_diff']:.2e}, corr={r['correlation']:.6f}")

# Compare a later output (output 9)
print("\n" + "=" * 70)
print("Output 9 (After 90 steps)")
print("-" * 70)

results_9 = []
for field in ['density', 'vx', 'vy', 'vz', 'energy']:
    result = compare_field(field, idx=9)
    if result:
        results_9.append(result)

print("\n" + "=" * 70)
print("SUMMARY (Output 9)")
print("=" * 70)
for r in results_9:
    status = "OK" if r['rel_diff'] < 1e-4 else ("??" if r['rel_diff'] < 1e-2 else "!!")
    print(f"[{status}] {r['name']:8s}: rel_diff={r['rel_diff']:.2e}, corr={r['correlation']:.6f}")