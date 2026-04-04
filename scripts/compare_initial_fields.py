"""
Compare initial field values between Python initialization and FARGO3D outputs.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def read_fargo3d_field(output_dir, output_num, field_name):
    """Read FARGO3D binary output."""
    filename = os.path.join(output_dir, f"gas{field_name}{output_num}.dat")
    if not os.path.exists(filename):
        return None
    data = np.fromfile(filename, dtype=np.float64)
    nx, ny, nz = 100, 80, 20
    return data.reshape(nx, ny, nz, order='F')


def read_fargo3d_domain(output_dir):
    """Read FARGO3D domain files for grid coordinates."""
    domain_x = np.fromfile(os.path.join(output_dir, "domain_x.dat"), dtype=np.float64)
    domain_y = np.fromfile(os.path.join(output_dir, "domain_y.dat"), dtype=np.float64)
    domain_z = np.fromfile(os.path.join(output_dir, "domain_z.dat"), dtype=np.float64)
    return domain_x, domain_y, domain_z


def analyze_initial_fields():
    """Compare initial field values."""
    fargo3d_dir = r"E:\Python environment\experiment\fargo3d\outputs\p3diso"
    
    # Read FARGO3D initial fields
    dens0 = read_fargo3d_field(fargo3d_dir, 0, "dens")
    vx0 = read_fargo3d_field(fargo3d_dir, 0, "vx")
    vy0 = read_fargo3d_field(fargo3d_dir, 0, "vy")
    vz0 = read_fargo3d_field(fargo3d_dir, 0, "vz")
    energy0 = read_fargo3d_field(fargo3d_dir, 0, "energy")
    
    # Read domain coordinates
    domain_x, domain_y, domain_z = read_fargo3d_domain(fargo3d_dir)
    
    print("=" * 70)
    print("FARGO3D DOMAIN ANALYSIS")
    print("=" * 70)
    
    print(f"\nDomain X: {len(domain_x)} elements")
    print(f"  X boundaries: [{domain_x[0]:.6f}, {domain_x[-1]:.6f}]")
    print(f"  X centers (sample): {domain_x[1:5]}")
    
    print(f"\nDomain Y: {len(domain_y)} elements")
    print(f"  Y boundaries: [{domain_y[0]:.6f}, {domain_y[-1]:.6f}]")
    print(f"  Y centers (sample): {domain_y[1:5]}")
    
    print(f"\nDomain Z: {len(domain_z)} elements")
    print(f"  Z boundaries: [{domain_z[0]:.6f}, {domain_z[-1]:.6f}]")
    print(f"  Z centers (sample): {domain_z[1:5]}")
    
    print("\n" + "=" * 70)
    print("FARGO3D INITIAL FIELD VALUES")
    print("=" * 70)
    
    print(f"\nDensity:")
    print(f"  shape: {dens0.shape}")
    print(f"  min: {np.min(dens0):.6e}")
    print(f"  max: {np.max(dens0):.6e}")
    print(f"  mean: {np.mean(dens0):.6e}")
    
    # Sample at midplane (k=10, theta ~ pi/2)
    print(f"\n  Density at midplane (k=10):")
    print(f"    j=5 (inner): {dens0[50, 5, 10]:.6e}")
    print(f"    j=40 (mid): {dens0[50, 40, 10]:.6e}")
    print(f"    j=75 (outer): {dens0[50, 75, 10]:.6e}")
    
    print(f"\nVx (azimuthal velocity):")
    print(f"  min: {np.min(vx0):.6e}")
    print(f"  max: {np.max(vx0):.6e}")
    print(f"  mean: {np.mean(vx0):.6e}")
    
    print(f"\n  Vx at midplane (k=10):")
    print(f"    j=5: {vx0[50, 5, 10]:.6e}")
    print(f"    j=40: {vx0[50, 40, 10]:.6e}")
    print(f"    j=75: {vx0[50, 75, 10]:.6e}")
    
    # Check if vx matches Keplerian minus frame rotation
    # vx should be approximately -(v_kep - omega_frame * r) in rotating frame
    # For spherical with OMEGAFRAME=1:
    # v_kep = sqrt(GM/r) = 1/sqrt(r)
    # vx in rotating frame = -(v_kep - omega*r)
    
    print("\n  Expected vx (Keplerian minus frame):")
    for j in [5, 40, 75]:
        # y coordinate at j (radial)
        # domain_y contains boundaries, compute center
        r = domain_y[j+1]  # Approximate cell center
        v_kep = 1.0 / np.sqrt(r) if r > 0 else 0
        vx_expected = -(v_kep - 1.0 * r)
        print(f"    j={j}: r={r:.4f}, v_kep={v_kep:.4f}, vx_expected={vx_expected:.4f}, actual={vx0[50,j,10]:.4f}")
    
    print(f"\nVy (radial velocity):")
    print(f"  min: {np.min(vy0):.6e}")
    print(f"  max: {np.max(vy0):.6e}")
    print(f"  mean: {np.mean(vy0):.6e}")
    
    print(f"\nVz (polar velocity):")
    print(f"  min: {np.min(vz0):.6e}")
    print(f"  max: {np.max(vz0):.6e}")
    print(f"  mean: {np.mean(vz0):.6e}")
    
    if energy0 is not None:
        print(f"\nEnergy:")
        print(f"  min: {np.min(energy0):.6e}")
        print(f"  max: {np.max(energy0):.6e}")
        print(f"  mean: {np.mean(energy0):.6e}")
        
        # For isothermal: P = rho * cs^2, E = P/(gamma-1)
        gamma = 1.66666667
        pressure = energy0 * (gamma - 1)
        cs2 = pressure / dens0
        print(f"\n  Derived sound speed squared:")
        print(f"    min: {np.min(cs2):.6e}")
        print(f"    max: {np.max(cs2):.6e}")
        print(f"    at j=40, k=10: {cs2[50, 40, 10]:.6e}")
        
        # Expected cs = H * omega_k = aspect_ratio * r * r^flaring_index * omega_k
        # aspect_ratio = 0.05, flaring_index = 0.5
        r = domain_y[41]
        H = 0.05 * r * r**0.5
        omega_k = 1.0 / r**1.5  # sqrt(GM/r^3) with GM=1
        cs_expected = H * omega_k
        cs2_expected = cs_expected**2
        print(f"\n    Expected cs2 at j=40:")
        print(f"      r={r:.4f}, H={H:.4f}, omega_k={omega_k:.4f}")
        print(f"      cs_expected={cs_expected:.6e}, cs2_expected={cs2_expected:.6e}")
    
    print("\n" + "=" * 70)
    print("PRESSURE GRADIENT ANALYSIS")
    print("=" * 70)
    
    if energy0 is not None:
        gamma = 1.66666667
        pressure = energy0 * (gamma - 1)
        
        # Check pressure gradient at j=40
        p_j = pressure[50, 40, 10]
        p_jm1 = pressure[50, 39, 10]
        dp = p_j - p_jm1
        
        # ymed and ymin from domain
        ymed_j = domain_y[41]  # Approximate center
        ymed_jm1 = domain_y[40]
        dymed = ymed_j - ymed_jm1
        
        ymin_j = domain_y[41]
        ymin_jm1 = domain_y[40]
        ymin_jp1 = domain_y[42]
        
        dy_j = ymin_jp1 - ymin_j
        dy_jm1 = ymin_j - ymin_jm1
        
        rho_j = dens0[50, 40, 10]
        rho_jm1 = dens0[50, 39, 10]
        
        dt = 0.314159265359
        
        # FARGO3D dtOVERrhom formula
        dt_over_rhom = 2.0 * dt / (rho_j * dy_j + rho_jm1 * dy_jm1) * dymed
        
        pressure_gradient_term = dt_over_rhom * dp / dymed
        
        print(f"\nAt cell (50, 40, 10):")
        print(f"  rho[j] = {rho_j:.6e}")
        print(f"  rho[j-1] = {rho_jm1:.6e}")
        print(f"  dy[j] = {dy_j:.6f}")
        print(f"  dy[j-1] = {dy_jm1:.6f}")
        print(f"  dymed = {dymed:.6f}")
        print(f"  p[j] = {p_j:.6e}")
        print(f"  p[j-1] = {p_jm1:.6e}")
        print(f"  dp = {dp:.6e}")
        print(f"\n  dt_over_rhom = {dt_over_rhom:.6e}")
        print(f"  pressure_gradient_term = {pressure_gradient_term:.6e}")
        
        # Geometric term
        vx_val = vx0[50, 40, 10]
        vx_xp = vx0[51, 40, 10] if 51 < 100 else vx0[0, 40, 10]
        vx_ym = vx0[50, 39, 10]
        vx_xpym = vx0[51, 39, 10] if 51 < 100 else vx0[0, 39, 10]
        
        vphi = 0.25 * (vx_val + vx_xp + vx_ym + vx_xpym)
        omega_frame = 1.0
        sin_theta = np.sin(domain_z[11])  # zmed at k=10
        
        vphi = vphi + ymin_j * sin_theta * omega_frame
        
        geometric_term = vphi**2 / ymin_j * dt
        
        print(f"\n  vx values:")
        print(f"    vx[j] = {vx_val:.6e}")
        print(f"    vx[i+1,j] = {vx_xp:.6e}")
        print(f"    vx[j-1] = {vx_ym:.6e}")
        print(f"    vx[i+1,j-1] = {vx_xpym:.6e}")
        print(f"\n  vphi (average + frame) = {vphi:.6e}")
        print(f"  geometric_term = {geometric_term:.6e}")
        
        print(f"\n  Total vy change estimate:")
        vy_change = -pressure_gradient_term + geometric_term
        print(f"    vy_change = -pressure_grad + geometric = {vy_change:.6e}")
        
        # Compare with actual FARGO3D output
        vy1 = read_fargo3d_field(fargo3d_dir, 1, "vy")
        vy_change_actual = vy1[50, 40, 10] - vy0[50, 40, 10]
        print(f"\n  Actual FARGO3D vy change at (50,40,10): {vy_change_actual:.6e}")


if __name__ == "__main__":
    analyze_initial_fields()