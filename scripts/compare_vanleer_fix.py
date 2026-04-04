"""
Compare Python HDF5 output with FARGO3D .dat output files.
FARGO3D .dat files are ASCII text, one value per line, active cells only.
"""
import os
import numpy as np
import h5py

python_h5 = r"E:\Python environment\experiment\fargo3d_py\outputs\p3diso_vanleer_test\output00001.h5"
fargo_base = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"

NX, NY, NZ = 100, 80, 20
NGHY, NGHZ = 3, 3

# Load Python HDF5
print("Loading Python HDF5 output...")
with h5py.File(python_h5, 'r') as f:
    py_density = f['gas/density'][:]
    py_vx = f['gas/vx'][:]
    py_vy = f['gas/vy'][:]
    py_vz = f['gas/vz'][:]

print(f"Python shapes (active cells): density={py_density.shape}")

# Load FARGO3D .dat files
def load_fargo_dat(filename):
    """Load FARGO3D ASCII .dat file."""
    filepath = os.path.join(fargo_base, filename)
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        lines = f.read().split()
    data = np.array(lines, dtype=np.float64)
    return data.reshape((NX, NY, NZ))

# Compare step 10 (10th output)
fargo_step = 10
print(f"\nComparing with FARGO3D step {fargo_step}...")

field_map = {
    'Density': ('gasdens', py_density),
    'Vx': ('gasvx', py_vx),
    'Vy': ('gasvy', py_vy),
    'Vz': ('gasvz', py_vz),
}

results = {}
for field_name, (prefix, py_data) in field_map.items():
    # FARGO3D step 10: gasdens10.dat
    fargo_file = f"{prefix}{fargo_step}.dat"
    fargo_data = load_fargo_dat(fargo_file)
    
    if fargo_data is None:
        print(f"  Missing FARGO3D: {fargo_file}")
        continue
    
    # Python HDF5 already contains active cells only (nx, ny, nz)
    py_active = py_data  # Already (100, 80, 20)
    fargo_active = fargo_data  # Already (100, 80, 20)
    
    fargo_abs_max = np.abs(fargo_active).max()
    diff = np.abs(py_active - fargo_active)
    max_abs_diff = diff.max()
    max_rel_pct = max_abs_diff / (fargo_abs_max + 1e-30) * 100
    rms_rel_pct = np.sqrt(np.mean(diff**2)) / (fargo_abs_max + 1e-30) * 100
    
    results[field_name] = {
        'max_rel_pct': max_rel_pct,
        'rms_rel_pct': rms_rel_pct,
        'max_abs_diff': max_abs_diff,
        'py_range': (py_active.min(), py_active.max()),
        'fargo_range': (fargo_active.min(), fargo_active.max()),
    }
    
    print(f"\n{field_name} (Step {fargo_step}):")
    print(f"  Max rel error: {max_rel_pct:.6f}%")
    print(f"  RMS rel error: {rms_rel_pct:.6f}%")
    print(f"  Max abs diff:  {max_abs_diff:.6e}")
    print(f"  Python range:  [{py_active.min():+.6e}, {py_active.max():+.6e}]")
    print(f"  FARGO3D range: [{fargo_active.min():+.6e}, {fargo_active.max():+.6e}]")

print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(f"{'Field':<12} {'Max Rel%':<14} {'RMS Rel%':<14} {'Max Abs Diff':<18}")
print("-" * 60)
for name, data in results.items():
    print(f"{name:<12} {data['max_rel_pct']:>11.6f}% {data['rms_rel_pct']:>11.6f}% {data['max_abs_diff']:>16.6e}")

print("\n" + "=" * 80)
print("VERDICT")
print("=" * 80)
all_good = True
for name, data in results.items():
    if data['max_rel_pct'] < 0.1:
        print(f"  {name}: MATCH (<0.1%% error, {data['max_rel_pct']:.6f}%)")
    elif data['max_rel_pct'] < 1.0:
        print(f"  {name}: CLOSE ({data['max_rel_pct']:.4f}% error)")
    else:
        print(f"  {name}: DIVERGED ({data['max_rel_pct']:.2f}% error)")
        all_good = False

if all_good:
    print("\nAll fields match FARGO3D within tolerance! Van Leer fix is working.")
