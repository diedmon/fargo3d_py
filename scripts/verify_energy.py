"""Verify that FARGO3D's energy field IS the sound speed, not internal energy."""
import numpy as np
import os

def read_fargo3d_field(output_dir, output_num, field_name):
    filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
    if not os.path.exists(filename):
        return None
    data = np.fromfile(filename, dtype=np.float64)
    nx, ny, nz = 100, 80, 20
    return data.reshape(nx, ny, nz, order='F')

def read_domain_text(output_dir):
    domain_y_path = os.path.join(output_dir, "domain_y.dat")
    domain_z_path = os.path.join(output_dir, "domain_z.dat")
    
    domain_y = []
    with open(domain_y_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                domain_y.append(float(line))
    
    domain_z = []
    with open(domain_z_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                domain_z.append(float(line))
    
    return np.array(domain_y), np.array(domain_z)

def verify():
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    dens0 = read_fargo3d_field(fargo3d_dir, 0, "dens")
    vx0 = read_fargo3d_field(fargo3d_dir, 0, "vx")
    vy0 = read_fargo3d_field(fargo3d_dir, 0, "vy")
    vy1 = read_fargo3d_field(fargo3d_dir, 1, "vy")
    energy0 = read_fargo3d_field(fargo3d_dir, 0, "energy")
    
    domain_y, domain_z = read_domain_text(fargo3d_dir)
    ymed = (domain_y[1:] + domain_y[:-1]) / 2
    zmed = (domain_z[1:] + domain_z[:-1]) / 2
    
    print("=" * 70)
    print("VERIFYING ENERGY IS SOUND SPEED")
    print("=" * 70)
    
    # Parameters
    aspect_ratio = 0.05
    flaring_index = 0.5
    R0 = 1.0  # Default
    GM = 1.0  # G = 1, MSTAR = 1
    dt = 0.314159265359
    omega_frame = 1.0
    
    nghy = 3
    nghz = 3
    
    print("\nChecking energy field = h * sqrt(G*MSTAR/r)")
    print(f"{'j':>5} {'r':>8} {'cs_expected':>12} {'energy_field':>12} {'diff':>12}")
    print("-" * 60)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        r = ymed[j_full]
        
        # Expected sound speed: h * sqrt(GM/r)
        # h = ASPECTRATIO * r^flaring_index = 0.05 * r^0.5
        h = aspect_ratio * (r ** flaring_index)
        cs_expected = h * np.sqrt(GM / r)
        
        energy_val = energy0[50, j_test, 10]
        
        print(f"{j_test:>5} {r:>8.4f} {cs_expected:>12.6e} {energy_val:>12.6e} {cs_expected - energy_val:>12.6e}")
    
    # Check if pressure gradient balances geometric term
    print("\n" + "=" * 70)
    print("PRESSURE GRADIENT VS GEOMETRIC TERM BALANCE CHECK")
    print("=" * 70)
    
    # If FARGO3D uses pressure = rho * cs^2 where cs = h*sqrt(GM/r)
    # Then at midplane: cs = aspect_ratio * r^flaring * 1/r^1.5 = aspect_ratio * r^(0.5-1.5) = 0.05/r
    # Wait, let me recalculate:
    # h = 0.05 * r^0.5
    # cs = h * sqrt(GM/r) = 0.05 * r^0.5 * r^-0.5 = 0.05 (constant!)
    # So cs IS constant, and P = rho * 0.05^2 = rho * 0.0025
    
    # But the pressure gradient is tiny (1e-03) vs geometric term (0.28)
    # Let me check if FARGO3D uses cs differently
    
    # Actually the energy field IS cs, NOT internal energy
    # In isothermal FARGO3D: Pressure = density * cs^2
    # The energy field stores cs (sound speed), not P or U
    
    print("\nUsing energy0 as sound speed: P = rho * energy0^2")
    print(f"{'j':>5} {'r':>8} {'cs':>12} {'rho':>12} {'P':>12}")
    print("-" * 60)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        k_test = 10
        
        r = ymed[j_full]
        cs = energy0[50, j_test, k_test]
        rho = dens0[50, j_test, k_test]
        P = rho * cs**2
        
        print(f"{j_test:>5} {r:>8.4f} {cs:>12.6e} {rho:>12.6e} {P:>12.6e}")
    
    # Now compute pressure gradient with this P
    print("\n" + "=" * 70)
    print("CORRECTED vy CHANGE WITH ENERGY AS SOUND SPEED")
    print("=" * 70)
    
    # Actually FARGO3D stores e = cs (sound speed), not internal energy
    # In the ISOTHERMAL code path:
    # line 48: e[l] = h*sqrt(G*MSTAR/r) 
    # This is the sound speed cs
    
    # But wait - let me check what FARGO3D actually uses for pressure in the source terms
    # The issue might be that FARGO3D is NOT computing pressure this way during the simulation
    
    # Let me compute the pressure gradient using the energy field values
    print(f"\n{'j':>5} {'r':>8} {'P[j]':>12} {'P[j-1]':>12} {'dp':>12} {'dy':>12} {'1/rho*dP/dr':>12}")
    print("-" * 85)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        k_test = 10
        
        r = ymed[j_full]
        r_jm1 = ymed[j_full - 1]
        ymin_j = domain_y[j_full]
        ymin_jp1 = domain_y[j_full + 1]
        dy_j = ymin_jp1 - r  # ymin[j+1] - ymin[j] = dy
        
        rho_j = dens0[50, j_test, k_test]
        rho_jm1 = dens0[50, max(0, j_test-1), k_test]
        
        cs_j = energy0[50, j_test, k_test]
        
        # P = rho * cs^2 where cs is the energy field
        P_j = rho_j * cs_j**2
        if j_test > 0:
            P_jm1 = rho_jm1 * cs_j**2  # same cs at this j level
        else:
            P_jm1 = P_j
        
        dp = P_j - P_jm1
        dr = r - r_jm1
        
        # dP/dr
        dP_dr = dp / dr if dr != 0 else 0
        
        # acceleration from pressure: -(1/rho) * dP/dr
        accel_P = -dP_dr / rho_j if rho_j > 0 else 0
        
        print(f"{j_test:>5} {r:>8.4f} {P_j:>12.6e} {P_jm1:>12.6e} {dp:>12.6e} {dy_j:>12.6e} {accel_P:>12.6e}")
    
    # Compare with the actual vy change per unit time
    vy_change = vy1[50, 40, 10] - vy0[50, 40, 10]
    print(f"\nActual vy change per unit time (vy1 - vy0): {vy_change:.6e}")
    print(f"Divided by dt: {vy_change / dt:.6e}")
    
    # Geometric term (centrifugal/r) = vphi^2 / r
    r = ymed[40 + nghy]
    vx = vx0[50, 40, 10]
    vphi = vx + r * np.sin(zmed[10 + nghz]) * omega_frame
    geometric_per_s = vphi**2 / r
    
    print(f"\nGeometric term (vphi^2/r): {geometric_per_s:.6e}")
    print(f"Pressure acceleration: {accel_P * dt:.6e} (after dt)")
    print(f"Geometric * dt: {geometric_per_s * dt:.6e}")

if __name__ == "__main__":
    verify()