"""
Spiral arm analysis for the Miranda & Rafikov (2019) Figure 6 benchmark.

Reads fargo3d_py HDF5 snapshots produced by examples/miranda2019_fig6.py
and extracts the observables used in the paper:

  - Azimuthal surface-density perturbation profiles at selected radii
  - Primary, secondary, and tertiary spiral arm positions
  - Arm-to-arm angular separation as a function of radius
  - Pass/fail table for the six key Miranda & Rafikov (2019) claims

Usage
-----
  python analyze_miranda2019_spirals.py outputs/miranda2019_test
  python analyze_miranda2019_spirals.py outputs/miranda2019_full --snap -1
  python analyze_miranda2019_spirals.py outputs/miranda2019_full --all
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive; safe on headless systems
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    print("ERROR: h5py is required.  pip install h5py")
    sys.exit(1)

# ── radii at which to show azimuthal profiles ──────────────────────────────
PROFILE_RADII_RP = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1]
TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def list_snapshots(output_dir: str):
    return sorted(Path(output_dir).glob("output*.h5"))


def load_snapshot(h5_file):
    """
    Return  phi [rad], r [r_p], density (nx, ny), physical_time [code units].

    HDF5 outputs store only active cells (ghost cells already stripped).
    The density has shape (NX, NY, NZ); for NZ=1 we squeeze the Z axis.
    """
    with h5py.File(h5_file, "r") as f:
        t   = float(f.attrs.get("physical_time", 0.0))
        phi = f["grid/xmed"][:]          # (NX,)  azimuthal cell centres
        r   = f["grid/ymed"][:]          # (NY,)  radial cell centres
        dens = f["gas/density"][:]       # (NX, NY, NZ)
    # Collapse the Z axis (2D simulation, NZ=1)
    if dens.ndim == 3 and dens.shape[2] == 1:
        dens = dens[:, :, 0]            # → (NX, NY)
    return phi, r, dens, t


# ---------------------------------------------------------------------------
# Perturbation analysis
# ---------------------------------------------------------------------------

def azimuthal_background(density_2d):
    """
    Azimuthal mean  Sigma_0(r).

    density_2d shape: (NX, NY)  i.e.  (N_phi, N_r).
    Returns shape (NY,).
    """
    return density_2d.mean(axis=0)


def relative_perturbation(density_2d, sigma0):
    """
    delta_rho = (Sigma - Sigma_0) / Sigma_0

    Returns shape (NX, NY).
    """
    return (density_2d - sigma0[np.newaxis, :]) / (sigma0[np.newaxis, :] + 1.0e-30)


# ---------------------------------------------------------------------------
# Peak finding
# ---------------------------------------------------------------------------

def arm_peaks(profile_1d, phi, n_peaks=3, min_sep_deg=15.0):
    """
    Find up to n_peaks local maxima in a 1-D azimuthal perturbation profile.

    Returns sorted list of phi values [rad] for the largest peaks.
    """
    dphi_deg  = np.degrees(phi[1] - phi[0]) if len(phi) > 1 else 1.0
    min_sep_i = max(1, int(min_sep_deg / dphi_deg))

    peaks, props = find_peaks(profile_1d, distance=min_sep_i, height=0.0)
    if len(peaks) == 0:
        return np.array([])

    # Keep strongest n_peaks
    heights = props["peak_heights"]
    order   = np.argsort(-heights)[:n_peaks]
    idx     = np.sort(peaks[order])          # sort by phi position
    return phi[idx]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_radial_profiles(
    phi, r, delta_rho, physical_time,
    output_path,
    radii=PROFILE_RADII_RP,
):
    """
    Figure 6-style panel plot: azimuthal delta_rho at several radii.
    """
    radii_in_domain = [rp for rp in radii if r[0] <= rp <= r[-1]]
    if not radii_in_domain:
        print("  WARNING: none of the requested radii are inside the grid.")
        return

    n = len(radii_in_domain)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.2 * n), sharex=True)
    if n == 1:
        axes = [axes]

    orbits = physical_time / TWO_PI
    colours = [f"C{k}" for k in range(5)]

    for ax, r_target in zip(axes, radii_in_domain):
        j       = int(np.argmin(np.abs(r - r_target)))
        r_act   = r[j]
        profile = delta_rho[:, j]

        ax.plot(np.degrees(phi), profile, "k-", linewidth=0.8)
        ax.axhline(0, color="0.6", linewidth=0.4, linestyle="--")
        ax.set_ylabel(r"$\delta\Sigma/\Sigma_0$", fontsize=8)
        ax.set_title(f"$r/r_p = {r_act:.2f}$", fontsize=8, pad=2)
        ax.set_xlim(-180, 180)

        peaks_phi = arm_peaks(profile, phi)
        for k, pphi in enumerate(peaks_phi):
            ax.axvline(np.degrees(pphi), color=colours[k % len(colours)],
                       linewidth=1.0, linestyle=":", alpha=0.85,
                       label=f"arm {k+1}  ({np.degrees(pphi):.1f}°)")
        if len(peaks_phi) > 0:
            ax.legend(fontsize=6, loc="upper right", framealpha=0.6)

    axes[-1].set_xlabel("Azimuthal angle  [deg]", fontsize=8)
    fig.suptitle(
        f"Miranda & Rafikov (2019) Fig 6  |  t = {physical_time:.2f} = {orbits:.2f} orbits",
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=130)
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_arm_separation(r_vals, sep_vals, output_path, physical_time):
    """
    Plot primary–secondary arm separation (deg) as a function of r/r_p.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    valid = [(rv, sv) for rv, sv in zip(r_vals, sep_vals) if sv is not None]
    if valid:
        rv, sv = zip(*valid)
        ax.plot(rv, sv, "o-", color="C0")
    ax.axhline(60, color="C1", linestyle="--", linewidth=0.9, label="60° (paper Fig 7)")
    ax.set_xlabel(r"$r / r_p$")
    ax.set_ylabel("Primary–secondary separation  [deg]")
    ax.set_title(f"Arm separation  |  t = {physical_time/TWO_PI:.2f} orbits")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=130)
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_density_map(phi, r, density_2d, physical_time, output_path):
    """
    2-D polar surface-density map (log colour scale, restricted to inner disk).
    """
    # Show inner disk  r < 1.1 r_p
    mask_r = r <= 1.1
    if not np.any(mask_r):
        mask_r = np.ones_like(r, dtype=bool)

    r_plot   = r[mask_r]
    den_plot = density_2d[:, mask_r]     # (NX, NY_inner)
    sigma0   = azimuthal_background(density_2d[:, mask_r])
    delta    = relative_perturbation(den_plot, sigma0)

    PHI, R = np.meshgrid(phi, r_plot, indexing="ij")
    X = R * np.cos(PHI)
    Y = R * np.sin(PHI)

    vmax = max(np.nanpercentile(np.abs(delta), 99), 1e-6)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.pcolormesh(X, Y, delta,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x / r_p$")
    ax.set_ylabel(r"$y / r_p$")
    ax.set_title(
        f"$\\delta\\Sigma/\\Sigma_0$  (inner disk)  |  "
        f"t = {physical_time/TWO_PI:.2f} orbits"
    )
    plt.colorbar(im, ax=ax, label=r"$\delta\Sigma/\Sigma_0$")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130)
    plt.close()
    print(f"  Saved figure: {output_path}")


# ---------------------------------------------------------------------------
# Arm separation table
# ---------------------------------------------------------------------------

def compute_arm_separations(phi, r, delta_rho, radii=PROFILE_RADII_RP):
    """
    For each radius in radii, find the primary and secondary arm phi positions
    and return their angular separation [deg].

    Returns
    -------
    r_vals  : list of actual radii used
    sep_vals: list of separations in deg (None if fewer than 2 arms found)
    phi_prim, phi_sec : lists of primary / secondary arm phi [deg]
    """
    r_vals, sep_vals, phi_prim_list, phi_sec_list = [], [], [], []

    for r_target in radii:
        if r_target < r[0] or r_target > r[-1]:
            continue
        j       = int(np.argmin(np.abs(r - r_target)))
        profile = delta_rho[:, j]
        peaks   = arm_peaks(profile, phi, n_peaks=2)

        r_vals.append(r[j])
        if len(peaks) >= 2:
            pp = np.degrees(peaks[0])
            ps = np.degrees(peaks[1])
            sep = abs(ps - pp)
            if sep > 180:
                sep = 360 - sep
            sep_vals.append(sep)
            phi_prim_list.append(pp)
            phi_sec_list.append(ps)
        elif len(peaks) == 1:
            sep_vals.append(None)
            phi_prim_list.append(np.degrees(peaks[0]))
            phi_sec_list.append(None)
        else:
            sep_vals.append(None)
            phi_prim_list.append(None)
            phi_sec_list.append(None)

    return r_vals, sep_vals, phi_prim_list, phi_sec_list


def print_arm_table(r_vals, sep_vals, phi_prim, phi_sec, physical_time):
    orbits = physical_time / TWO_PI
    print(f"\nArm positions and separations  (t = {orbits:.2f} orbits)")
    print(f"{'r/r_p':>7} | {'phi_prim (deg)':>13} | {'phi_sec (deg)':>13} | {'sep (deg)':>9}")
    print("-" * 47)
    for r_, sep, pp, ps in zip(r_vals, sep_vals, phi_prim, phi_sec):
        pp_s  = f"{pp:+.1f}" if pp  is not None else "n/a"
        ps_s  = f"{ps:+.1f}" if ps  is not None else "n/a"
        sep_s = f"{sep:.1f}" if sep is not None else "n/a"
        print(f"{r_:7.3f} | {pp_s:>11} | {ps_s:>10} | {sep_s:>8}")


# ---------------------------------------------------------------------------
# Paper claim validation
# ---------------------------------------------------------------------------

def validate_paper_claims(phi, r, delta_rho, physical_time):
    """
    Test each Miranda & Rafikov (2019) qualitative claim.

    Returns a list of (claim_label, status, detail) tuples where status is
    one of  "PASS", "FAIL", "SKIP".
    """
    orbits = physical_time / TWO_PI
    results = []

    def _check(label, r_target, n_expected, extra=None):
        if r_target < r[0] or r_target > r[-1]:
            results.append((label, "SKIP", f"r={r_target} outside grid [{r[0]:.3f},{r[-1]:.3f}]"))
            return None, None
        j       = int(np.argmin(np.abs(r - r_target)))
        profile = delta_rho[:, j]
        peaks   = arm_peaks(profile, phi, n_peaks=n_expected)
        ok      = len(peaks) >= n_expected
        detail  = f"{len(peaks)} arm(s) found at r={r[j]:.3f}"
        if extra:
            detail += "  " + extra
        results.append((label, "PASS" if ok else "FAIL", detail))
        return peaks, j

    # Claim 1 — secondary arm apparent near r ~ 0.5 r_p
    _check("secondary_arm_at_0.5rp", 0.5, 2)

    # Claim 2 — tertiary arm apparent near r ~ 0.1 r_p
    _check("tertiary_arm_at_0.1rp", 0.1, 3)

    # Claim 3 — secondary arm is ahead of (larger φ) primary at r ~ 0.5 r_p
    if 0.5 < r[0] or 0.5 > r[-1]:
        results.append(("secondary_ahead_of_primary", "SKIP", "r=0.5 outside grid"))
    else:
        j05       = int(np.argmin(np.abs(r - 0.5)))
        profile05 = delta_rho[:, j05]
        p05       = arm_peaks(profile05, phi, n_peaks=2)
        if len(p05) >= 2:
            ahead = bool(p05[1] > p05[0])
            results.append((
                "secondary_ahead_of_primary",
                "PASS" if ahead else "FAIL",
                f"phi_prim={np.degrees(p05[0]):.1f}deg  phi_sec={np.degrees(p05[1]):.1f}deg",
            ))
        else:
            results.append(("secondary_ahead_of_primary", "SKIP",
                            f"only {len(p05)} arm(s) found at r~0.5"))

    # Claim 4 — outer disk single-armed (only 1 arm at r ~ 1.5 r_p) for h_p = 0.1
    j15 = int(np.argmin(np.abs(r - 1.5))) if 1.5 >= r[0] and 1.5 <= r[-1] else None
    if j15 is not None:
        profile15 = delta_rho[:, j15]
        p15 = arm_peaks(profile15, phi, n_peaks=3)
        single = len(p15) <= 1
        results.append((
            "outer_disk_single_armed",
            "PASS" if single else "FAIL",
            f"{len(p15)} arm(s) found at r~1.5",
        ))
    else:
        results.append(("outer_disk_single_armed", "SKIP", "r=1.5 outside grid"))

    # Claim 5 — initial secondary-primary separation ~ 60° at 10 orbits
    if orbits >= 9.5:
        j04 = int(np.argmin(np.abs(r - 0.4))) if 0.4 >= r[0] and 0.4 <= r[-1] else None
        if j04 is not None:
            profile04 = delta_rho[:, j04]
            p04 = arm_peaks(profile04, phi, n_peaks=2)
            if len(p04) >= 2:
                sep = abs(np.degrees(p04[1] - p04[0]))
                if sep > 180:
                    sep = 360 - sep
                ok = abs(sep - 60) <= 25   # within 25° is a pass
                results.append((
                    "60deg_sep_at_10orbits",
                    "PASS" if ok else "FAIL",
                    f"separation = {sep:.1f}deg  (paper ~60deg)",
                ))
            else:
                results.append(("60deg_sep_at_10orbits", "SKIP", "< 2 arms at r~0.4"))
        else:
            results.append(("60deg_sep_at_10orbits", "SKIP", "r=0.4 outside grid"))
    else:
        results.append((
            "60deg_sep_at_10orbits", "SKIP",
            f"only {orbits:.1f} orbits run (need >= 9.5)",
        ))

    # Claim 6 — secondary arm strengthens inward (larger amplitude at r=0.3 vs 0.5)
    j03 = int(np.argmin(np.abs(r - 0.3))) if 0.3 >= r[0] and 0.3 <= r[-1] else None
    j05 = int(np.argmin(np.abs(r - 0.5))) if 0.5 >= r[0] and 0.5 <= r[-1] else None
    if j03 is not None and j05 is not None:
        peaks03 = arm_peaks(delta_rho[:, j03], phi, n_peaks=2)
        peaks05 = arm_peaks(delta_rho[:, j05], phi, n_peaks=2)
        if len(peaks03) >= 2 and len(peaks05) >= 2:
            amp03 = float(delta_rho[
                int(np.argmin(np.abs(phi - peaks03[1]))), j03
            ])
            amp05 = float(delta_rho[
                int(np.argmin(np.abs(phi - peaks05[1]))), j05
            ])
            ok = amp03 > amp05
            results.append((
                "secondary_strengthens_inward",
                "PASS" if ok else "FAIL",
                f"amp(r=0.3)={amp03:.3f}  amp(r=0.5)={amp05:.3f}",
            ))
        else:
            results.append(("secondary_strengthens_inward", "SKIP",
                            "< 2 arms at r=0.3 or r=0.5"))
    else:
        results.append(("secondary_strengthens_inward", "SKIP",
                        "r=0.3 or r=0.5 outside grid"))

    return results


def print_claims_table(results, physical_time):
    orbits = physical_time / TWO_PI
    print(f"\nPaper claim validation  (t = {orbits:.2f} orbits)")
    print("-" * 70)
    for label, status, detail in results:
        marker = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "SKIP"}[status]
        print(f"  [{marker}]  {label}")
        print(f"            {detail}")
    print("-" * 70)
    n_pass = sum(1 for _, s, _ in results if s == "PASS")
    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    n_skip = sum(1 for _, s, _ in results if s == "SKIP")
    print(f"  Summary: {n_pass} PASS, {n_fail} FAIL, {n_skip} SKIP")


# ---------------------------------------------------------------------------
# Main analysis routine
# ---------------------------------------------------------------------------

def analyze_snapshot(h5_file, output_dir_figs=None):
    """Analyse one HDF5 snapshot and produce all figures + tables."""
    h5_path = Path(h5_file)
    if output_dir_figs is None:
        output_dir_figs = h5_path.parent

    fig_base = str(output_dir_figs / h5_path.stem)

    print(f"\nAnalysing: {h5_path.name}")
    phi, r, density, t = load_snapshot(str(h5_file))
    print(f"  Grid: Nphi={len(phi)}, Nr={len(r)}")
    print(f"  Physical time: {t:.3f} code units = {t/TWO_PI:.3f} orbits")

    sigma0   = azimuthal_background(density)
    delta    = relative_perturbation(density, sigma0)

    # ── Radial profile panel plot ─────────────────────────────────────────
    plot_radial_profiles(phi, r, delta, t,
                         output_path=fig_base + "_profiles.png")

    # ── 2D density map (inner disk) ───────────────────────────────────────
    plot_density_map(phi, r, density, t,
                     output_path=fig_base + "_densmap.png")

    # ── Arm separation vs radius ──────────────────────────────────────────
    r_vals, sep_vals, phi_prim, phi_sec = compute_arm_separations(phi, r, delta)
    print_arm_table(r_vals, sep_vals, phi_prim, phi_sec, t)
    plot_arm_separation(r_vals, sep_vals,
                        output_path=fig_base + "_arm_separation.png",
                        physical_time=t)

    # ── Paper claim validation ────────────────────────────────────────────
    claims = validate_paper_claims(phi, r, delta, t)
    print_claims_table(claims, t)


def analyze_directory(output_dir: str, snap_index: int = -1, all_snaps: bool = False):
    """Analyse one or all snapshots in an output directory."""
    snaps = list_snapshots(output_dir)
    if not snaps:
        print(f"No HDF5 files found in: {output_dir}")
        return

    print(f"Found {len(snaps)} snapshot(s) in {output_dir}")

    if all_snaps:
        for f in snaps:
            analyze_snapshot(f, output_dir_figs=Path(output_dir))
    else:
        h5 = snaps[snap_index]
        analyze_snapshot(h5, output_dir_figs=Path(output_dir))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Spiral arm analysis for Miranda & Rafikov (2019) Fig 6 benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("output_dir",
                        help="Directory containing HDF5 snapshots from miranda2019_fig6.py")
    parser.add_argument("--snap", type=int, default=-1,
                        help="Snapshot index to analyse (-1 = last, default)")
    parser.add_argument("--all",  action="store_true",
                        help="Analyse all snapshots (may be slow for many files)")
    args = parser.parse_args()

    analyze_directory(args.output_dir, snap_index=args.snap, all_snaps=args.all)
