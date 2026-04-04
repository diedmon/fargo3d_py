"""
Check if pressure in FARGO3D isothermal is derived from density, not energy output.
"""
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

def check_pressure():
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
    print("CHECKING PRESSURE DERIVATION")
    print("=" * 70)
    
    # p3diso parameters
    aspect_ratio = 0.05
    flaring_index = 0.5
    sigma_slope = 1.0
    gamma = 1.66666667
    
    nghy = 3
    nghz = 3
    
    # Check at several radial positions (midplane)
    print("\nPressure analysis at midplane (k=10):")
    print(f"{'j':>5} {'r':>8} {'rho':>12} {'energy':>12} {'P_from_E':>12} {'cs':>12} {'P_from_rho':>12}")
    print("-" * 80)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        k_test = 10
        k_full = k_test + nghz
        
        r = ymed[j_full]
        theta = zmed[k_full]
        
        rho = dens0[50, j_test, k_test]
        energy = energy0[50, j_test, k_test]
        
        # P from energy (what I was using)
        p_from_energy = energy * (gamma - 1)
        
        # Sound speed: cs = H * omega_k
        # H = aspect_ratio * r * r^flaring_index = 0.05 * r^1.5
        # omega_k = sqrt(GM/r^3) = 1/r^1.5 (with GM=1)
        # cs = H * omega_k = 0.05 * r^1.5 / r^1.5 = 0.05 (constant!)
        # But wait, let me check the actual cs from the setup
        
        # For isothermal: P = rho * cs^2
        # The cs varies with r as: cs = aspect_ratio * r^flaring_index * omega_k * r
        # Let me derive this more carefully from the FARGO3D setup
        
        # From the setup, cs = aspect_ratio * r^flaring_index * v_kep
        # v_kep = r * omega_k = r / r^1.5 = 1/sqrt(r)
        # So cs = aspect_ratio * r^flaring_index * sqrt(1/r) = aspect_ratio * r^(flaring_index - 0.5)
        # With flaring_index = 0.5: cs = aspect_ratio * r^0 = aspect_ratio = 0.05 (constant!)
        
        cs = aspect_ratio  # Constant for flaring_index = 0.5
        
        # Pressure from density and cs
        p_from_rho = rho * cs**2
        
        print(f"{j_test:>5} {r:>8.4f} {rho:>12.6e} {energy:>12.6e} {p_from_energy:>12.6e} {cs:>12.6e} {p_from_rho:>12.6e}")
    
    # Now compute the expected pressure gradient
    print("\n" + "=" * 70)
    print("PRESSURE GRADIENT ANALYSIS (using P = rho * cs^2)")
    print("=" * 70)
    
    dt = 0.314159265359
    omega_frame = 1.0
    
    print(f"\n{'j':>5} {'r':>8} {'P[j]':>12} {'P[j-1]':>12} {'dP':>12} {'p_grad_term':>12}")
    print("-" * 80)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        k_test = 10
        
        r = ymed[j_full]
        r_jm1 = ymed[j_full - 1]
        ymin_j = domain_y[j_full]
        ymin_jm1 = domain_y[j_full - 1]
        ymin_jp1 = domain_y[j_full + 1]
        
        rho_j = dens0[50, j_test, k_test]
        rho_jm1 = dens0[50, j_test - 1, k_test] if j_test > 0 else rho_j
        
        # Pressure from density
        cs = aspect_ratio  # constant
        p_j = rho_j * cs**2
        p_jm1 = rho_jm1 * cs**2
        dp = p_j - p_jm1
        
        # Cell sizes
        dy_j = ymin_jp1 - ymin_j
        dy_jm1 = ymin_j - ymin_jm1
        dymed_j = r - r_jm1
        
        # Pressure gradient term
        dt_over_rhom = 2.0 * dt / (rho_j * dy_j + rho_jm1 * dy_jm1) * dymed_j
        p_grad_term = dt_over_rhom * dp / dymed_j
        
        print(f"{j_test:>5} {r:>8.4f} {p_j:>12.6e} {p_jm1:>12.6e} {dp:>12.6e} {p_grad_term:>12.6e}")
    
    # Now compute the full vy change estimate with correct pressure
    print("\n" + "=" * 70)
    print("CORRECTED vy CHANGE ESTIMATE")
    print("=" * 70)
    
    print(f"\n{'j':>5} {'r':>8} {'p_grad':>12} {'geometric':>12} {'vy_est':>12} {'vy_actual':>12} {'diff':>12}")
    print("-" * 90)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full = j_test + nghy
        k_test = 10
        k_full = k_test + nghz
        
        r = ymed[j_full]
        r_jm1 = ymed[j_full - 1]
        ymin_j = domain_y[j_full]
        ymin_jm1 = domain_y[j_full - 1]
        ymin_jp1 = domain_y[j_full + 1]
        zmed_k = zmed[k_full]
        
        # Density and pressure
        rho_j = dens0[50, j_test, k_test]
        rho_jm1 = dens0[50, max(0, j_test-1), k_test]
        
        cs = aspect_ratio
        p_j = rho_j * cs**2
        p_jm1 = rho_jm1 * cs**2
        dp = p_j - p_jm1
        
        # Cell sizes
        dy_j = ymin_jp1 - ymin_j
        dy_jm1 = ymin_j - ymin_jm1
        dymed_j = r - r_jm1
        
        # Pressure gradient term
        dt_over_rhom = 2.0 * dt / (rho_j * dy_j + rho_jm1 * dy_jm1) * dymed_j
        p_grad_term = dt_over_rhom * dp / dymed_j
        
        # Geometric term
        vx_j = vx0[50, j_test, k_test]
        vx_jm1 = vx0[50, max(0, j_test-1), k_test]
        vx_ip = vx0[51, j_test, k_test]
        vx_ipjm1 = vx0[51, max(0, j_test-1), k_test]
        
        vphi_base = 0.25 * (vx_j + vx_ip + vx_jm1 + vx_ipjm1)
        vphi = vphi_base + ymin_j * np.sin(zmed_k) * omega_frame
        geometric = vphi**2 / ymin_j * dt
        
        # Total vy change
        vy_est = -p_grad_term + geometric
        vy_actual = vy1[50, j_test, k_test] - vy0[50, j_test, k_test]
        
        print(f"{j_test:>5} {r:>8.4f} {p_grad_term:>12.6e} {geometric:>12.6e} {vy_est:>12.6e} {vy_actual:>12.6e} {vy_est - vy_actual:>12.6e}")

if __name__ == "__main__":
    check_pressure()