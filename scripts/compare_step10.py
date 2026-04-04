"""
Compare Python output (HDF5) with FARGO3D binary output.
"""
import sys
import os
import numpy as np
import h5py

python_output = r"E:\Python environment\experiment\fargo3d_py\outputs\p3diso_vanleer_test\output00001.h5"
fargo_base = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"

# Load Python data
print(f"Loading Python output: {python_output}")
with h5py.File(python_output, 'r') as f:
    py_density = f['gas/density'][:]  # [nx, ny, nz]
    py_vx = f['gas/vx'][:]
    py_vy = f['gas/vy'][:]
    py_vz = f['gas/vz'][:]

print(f"Python shapes: density={py_density.shape}, vx={py_vx.shape}, vy={py_vy.shape}, vz={py_vz.shape}")

# FARGO3D stores: Density, Vx, Vy, Vz, Energy as binary files with (NX+2*NGHX)*(NY+2*NGHY)*(NZ+2*NGHZ) double values
NX, NY, NZ = 100, 80, 20
NGHX, NGHY, NGHZ = 3, 3, 3
tot_x, tot_y, tot_z = NX + 2*NGHX, NY + 2*NGHY, NZ + 2*NGHZ
print(f"FARGO3D total cells: ({tot_x}, {tot_y}, {tot_z})")

nghy, nghz = 3, 3

results = {}
for field_name, py_data in [('Density', py_density), ('Vx', py_vx), ('Vy', py_vy), ('Vz', py_vz)]:
    fargo_file = os.path.join(fargo_base, f"{field_name}1.bin")
    
    if not os.path.exists(fargo_file):
        print(f"  Missing FARGO3D: {fargo_file}")
        continue
    
    fargo_raw = np.fromfile(fargo_file, dtype=np.float64)
    fargo_data = fargo_raw.reshape((tot_x, tot_y, tot_z))
    
    # Extract active cells from both
    fargo_active = fargo_data[:, nghy:nghy+NY, nghz:nghz+NZ]
    py_active = py_data[:, nghy:nghy+NY, nghz:nghz+NZ]
    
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
    
    print(f"\n{field_name}:")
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

# Verdict
print("\n" + "=" * 80)
print("VERDICT")
print("=" * 80)
all_good = True
for name, data in results.items():
    if data['max_rel_pct'] < 0.1:
        print(f"  {name}: ✅ MATCH (< 0.1% error)")
    elif data['max_rel_pct'] < 1.0:
        print(f"  {name}: ⚠️  CLOSE ({data['max_rel_pct']:.4f}% error)")
    else:
        print(f"  {name}: ❌ DIVERGED ({data['max_rel_pct']:.2f}% error)")
        all_good = False

if all_good:
    print("\n🎉 All fields match FARGO3D within tolerance!")
