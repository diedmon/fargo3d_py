"""Analyze FARGO3D initial fields and source terms with correct domain file reading."""
import numpy as np
import os

def read_fargo3d_field(output_dir, output_num, field_name):
    """Read FARGO3D binary output."""
    filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
    if not os.path.exists(filename):
        return None
    data = np.fromfile(filename, dtype=np.float64)
    nx, ny, nz = 100, 80, 20
    return data.reshape(nx, ny, nz, order='F')

def read_fargo3d_domain_text(output_dir):
    """Read FARGO3D domain files as TEXT."""
    domain_y_path = os.path.join(output_dir, "domain_y.dat")
    domain_z_path = os.path.join(output_dir, "domain_z.dat")
    domain_x_path = os.path.join(output_dir, "domain_x.dat")
    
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
    
    domain_x = []
    with open(domain_x_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                domain_x.append(float(line))
    
    return np.array(domain_x), np.array(domain_y), np.array(domain_z)

def analyze():
    """Main analysis."""
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    # Read fields
    dens0 = read_fargo3d_field(fargo3d_dir, 0, "dens")
    vx0 = read_fargo3d_field(fargo3d_dir, 0, "vx")
    vy0 = read_fargo3d_field(fargo3d_dir, 0, "vy")
    vy1 = read_fargo3d_field(fargo3d_dir, 1, "vy")
    vz0 = read_fargo3d_field(fargo3d_dir, 0, "vz")
    vz1 = read_fargo3d_field(fargo3d_dir, 1, "vz")
    energy0 = read_fargo3d_field(fargo3d_dir, 0, "energy")
    
    # Read domain
    domain_x, domain_y, domain_z = read_fargo3d_domain_text(fargo3d_dir)
    
    print("=" * 70)
    print("DOMAIN ANALYSIS")
    print("=" * 70)
    
    print(f"\nDomain Y: {len(domain_y)} values")
    print(f"  Range: [{domain_y[0]:.6f}, {domain_y[-1]:.6f}]")
    
    # Cell centers
    ymed = (domain_y[1:] + domain_y[:-1]) / 2
    zmed = (domain_z[1:] + domain_z[:-1]) / 2
    
    print(f"\nYmed: {len(ymed)} values")
    print(f"  Range: [{ymed[0]:.6f}, {ymed[-1]:.6f}]")
    
    # Ghost cells: NGHY = 3
    nghy = 3
    nghz = 3
    ny = 80
    nz = 20
    
    # Parameters
    dt = 0.314159265359
    omega_frame = 1.0
    gamma = 1.66666667
    pressure0 = energy0 * (gamma - 1)
    
    print("\n" + "=" * 70)
    print("PRESSURE AND GEOMETRIC TERM ANALYSIS")
    print("=" * 70)
    
    # Analyze cell (i=50, j_active=40, k_active=10)
    i = 50
    j_active = 40
    k_active = 10
    
    # Full grid indices
    j_full = j_active + nghy
    k_full = k_active + nghz
    
    # Coordinates
    ymed_j = ymed[j_full]
    ymed_jm1 = ymed[j_full - 1]
    ymin_j = domain_y[j_full]
    ymin_jm1 = domain_y[j_full - 1]
    ymin_jp1 = domain_y[j_full + 1]
    zmed_k = zmed[k_full]
    zmed_km1 = zmed[k_full - 1]
    
    dy_j = ymin_jp1 - ymin_j
    dy_jm1 = ymin_j - ymin_jm1
    dymed_j = ymed_j - ymed_jm1
    
    print(f"\nCell (i={i}, j={j_active}, k={k_active}) coordinates:")
    print(f"  ymed[j] = {ymed_j:.6f}")
    print(f"  ymin[j] = {ymin_j:.6f}")
    print(f"  dy[j] = {dy_j:.6f}")
    print(f"  dymed[j] = {dymed_j:.6f}")
    print(f"  zmed[k] = {zmed_k:.6f}")
    
    # Field values
    rho_j = dens0[i, j_active, k_active]
    rho_jm1 = dens0[i, j_active - 1, k_active]
    p_j = pressure0[i, j_active, k_active]
    p_jm1 = pressure0[i, j_active - 1, k_active]
    vx_j = vx0[i, j_active, k_active]
    vx_jm1 = vx0[i, j_active - 1, k_active]
    vx_ip = vx0[(i + 1) % 100, j_active, k_active]
    vx_ipjm1 = vx0[(i + 1) % 100, j_active - 1, k_active]
    
    print(f"\nField values:")
    print(f"  rho[j] = {rho_j:.6e}")
    print(f"  rho[j-1] = {rho_jm1:.6e}")
    print(f"  p[j] = {p_j:.6e}")
    print(f"  p[j-1] = {p_jm1:.6e}")
    print(f"  vx[j] = {vx_j:.6e}")
    
    # Pressure gradient term
    dp = p_j - p_jm1
    dt_over_rhom = 2.0 * dt / (rho_j * dy_j + rho_jm1 * dy_jm1) * dymed_j
    pressure_grad = dt_over_rhom * dp / dymed_j
    
    print(f"\nPressure gradient term:")
    print(f"  dp = {dp:.6e}")
    print(f"  dt_over_rhom = {dt_over_rhom:.6e}")
    print(f"  pressure_gradient = {pressure_grad:.6e}")
    
    # Geometric term
    vphi_base = 0.25 * (vx_j + vx_ip + vx_jm1 + vx_ipjm1)
    sin_zmed = np.sin(zmed_k)
    vphi = vphi_base + ymin_j * sin_zmed * omega_frame
    geometric = vphi**2 / ymin_j * dt
    
    print(f"\nGeometric term:")
    print(f"  vphi_base = {vphi_base:.6e}")
    print(f"  sin(zmed[k]) = {sin_zmed:.6e}")
    print(f"  vphi = {vphi:.6e}")
    print(f"  geometric = {geometric:.6e}")
    
    # Total vy change
    vy_est = -pressure_grad + geometric
    vy_actual = vy1[i, j_active, k_active] - vy0[i, j_active, k_active]
    
    print(f"\nTotal vy change:")
    print(f"  Estimated: {vy_est:.6e}")
    print(f"  Actual FARGO3D: {vy_actual:.6e}")
    print(f"  Difference: {vy_est - vy_actual:.6e}")
    
    # Multiple cells
    print("\n" + "=" * 70)
    print("MULTI-CELL ANALYSIS")
    print("=" * 70)
    
    header = f"{'j':>5} {'r':>8} {'vx':>12} {'vphi':>12} {'p_grad':>12} {'geometric':>12} {'vy_est':>12} {'vy_actual':>12}"
    print(header)
    print("-" * 95)
    
    for j_test in [5, 20, 40, 60, 75]:
        j_full_test = j_test + nghy
        k_test = 10
        
        ymed_test = ymed[j_full_test]
        ymin_test = domain_y[j_full_test]
        dy_test = domain_y[j_full_test + 1] - ymin_test
        dy_jm1_test = ymin_test - domain_y[j_full_test - 1]
        dymed_test = ymed_test - ymed[j_full_test - 1]
        zmed_test = zmed[k_test + nghz]
        
        rho_j_test = dens0[50, j_test, k_test]
        rho_jm1_test = dens0[50, max(0, j_test-1), k_test]
        p_j_test = pressure0[50, j_test, k_test]
        p_jm1_test = pressure0[50, max(0, j_test-1), k_test]
        vx_j_test = vx0[50, j_test, k_test]
        vx_jm1_test = vx0[50, max(0, j_test-1), k_test]
        vx_ip_test = vx0[51, j_test, k_test]
        vx_ipjm1_test = vx0[51, max(0, j_test-1), k_test]
        
        dp_test = p_j_test - p_jm1_test
        dt_over_rhom_test = 2.0 * dt / (rho_j_test * dy_test + rho_jm1_test * dy_jm1_test) * dymed_test
        p_grad_test = dt_over_rhom_test * dp_test / dymed_test
        
        vphi_base_test = 0.25 * (vx_j_test + vx_ip_test + vx_jm1_test + vx_ipjm1_test)
        vphi_test = vphi_base_test + ymin_test * np.sin(zmed_test) * omega_frame
        geom_test = vphi_test**2 / ymin_test * dt
        
        vy_est_test = -p_grad_test + geom_test
        vy_actual_test = vy1[50, j_test, k_test] - vy0[50, j_test, k_test]
        
        print(f"{j_test:>5} {ymed_test:>8.4f} {vx_j_test:>12.6e} {vphi_test:>12.6e} {p_grad_test:>12.6e} {geom_test:>12.6e} {vy_est_test:>12.6e} {vy_actual_test:>12.6e}")
    
    # Z source term
    print("\n" + "=" * 70)
    print("Z MOMENTUM ANALYSIS")
    print("=" * 70)
    
    print(f"\nvz1 range: min={np.min(vz1):.6e}, max={np.max(vz1):.6e}")
    
    # FARGO3D uses zmin, not zmed for the sin factor in vphi!
    zmin_k = domain_z[k_full]
    sin_zmin = np.sin(zmin_k)
    cos_zmin = np.cos(zmin_k)
    
    print(f"\nZ geometric term (FARGO3D uses zmin, not zmed):")
    print(f"  zmin[k] = {zmin_k:.6f}")
    print(f"  sin(zmin[k]) = {sin_zmin:.6f}")
    print(f"  cos(zmin[k]) = {cos_zmin:.6f}")
    
    # vphi for z uses zmin
    vx_km1 = vx0[50, j_active, max(0, k_active-1)]
    vx_ipkm1 = vx0[51, j_active, max(0, k_active-1)]
    
    vphi_z_base = 0.25 * (vx_j + vx_ip + vx_km1 + vx_ipkm1)
    vphi_z = vphi_z_base + ymed_j * sin_zmin * omega_frame
    
    vz_geom = vphi_z**2 * cos_zmin / (sin_zmin * ymed_j) * dt
    
    print(f"  vphi (for z) = {vphi_z:.6e}")
    print(f"  vz geometric = {vz_geom:.6e}")
    print(f"  vz change actual = {vz1[i, j_active, k_active] - vz0[i, j_active, k_active]:.6e}")

if __name__ == "__main__":
    analyze()