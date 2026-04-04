"""Check domain file format."""
import numpy as np

domain_y_path = r"E:\Python environment\experiment\fargo3d\outputs\p3diso\domain_y.dat"
domain_z_path = r"E:\Python environment\experiment\fargo3d\outputs\p3diso\domain_z.dat"
domain_x_path = r"E:\Python environment\experiment\fargo3d\outputs\p3diso\domain_x.dat"

# Read as raw bytes first
with open(domain_y_path, 'rb') as f:
    raw_bytes = f.read(100)
    print("First 100 bytes (hex):")
    print(' '.join(f'{b:02x}' for b in raw_bytes))
    
# Try different interpretations
print("\n\nTrying float64 (little endian):")
data = np.fromfile(domain_y_path, dtype='<f8')  # Little endian float64
print(f"Length: {len(data)}")
print(f"First 10: {data[:10]}")
print(f"Last 10: {data[-10:]}")

print("\n\nTrying float64 (big endian):")
data = np.fromfile(domain_y_path, dtype='>f8')  # Big endian float64
print(f"Length: {len(data)}")
print(f"First 10: {data[:10]}")

print("\n\nTrying float32:")
data = np.fromfile(domain_y_path, dtype='<f4')
print(f"Length: {len(data)}")
print(f"First 10: {data[:10]}")

# Check if there's a header
print("\n\nChecking for text header:")
with open(domain_y_path, 'rb') as f:
    header = f.read(20)
    if header.startswith(b'#') or header.startswith(b' ') or header.startswith(b'0') or header.startswith(b'1'):
        print("Text file detected, reading as text")
        with open(domain_y_path, 'r') as f2:
            lines = f2.readlines()
            print(f"Number of lines: {len(lines)}")
            print(f"First 5 lines: {lines[:5]}")
    else:
        print("Binary file")

# Also check domain_z
print("\n\nDomain Z file:")
data_z = np.fromfile(domain_z_path, dtype='<f8')
print(f"Length: {len(data_z)}")
print(f"First 10: {data_z[:10]}")
print(f"Last 10: {data_z[-10:]}")