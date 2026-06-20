"""
Miranda & Rafikov (2019) Figure 6 benchmark for fargo3d_py.

Reproduces the fiducial low-mass planet spiral arm morphology from
Miranda & Rafikov (2019), DOI 10.3847/1538-4357/ab0f9e, Section 3.4 / Figure 6.

Physical setup
--------------
- 2D cylindrical planet-disk (NZ=1)
- h_p = 0.1, p = 1 (Sigma ~ r^{-1}), q = 1 (T ~ r^{-1}, flat h)
- Planet mass  M_p = 1e-5 M_star  (linear regime)
- Softening    epsilon = 0.6 H_p   (THICKNESSSMOOTHING = 0.6)
- gamma = 1.001 (nearly isothermal adiabatic)
- No explicit viscosity
- Radial domain  r/r_p in [0.05, 5.0], logarithmic radial spacing
- Damping zones near inner/outer boundaries (STOCKHOLM, DAMPINGZONE = 1.15)
  → Y_inf ≈ 0.055 r_p, Y_sup ≈ 4.56 r_p  (close to paper's 0.06 / 4.5)

Resolution ladder (select with --test / --dev / --full)
--------------------------------------------------------
  test : Nr=128,  Nphi=256,  1 orbit  (smoke test)
  dev  : Nr=512,  Nphi=1024, 5 orbits
  full : Nr=1024, Nphi=2048, 10 orbits (paper-like)

Usage
-----
  python miranda2019_fig6.py --test
  python miranda2019_fig6.py --dev
  python miranda2019_fig6.py --full
  python miranda2019_fig6.py --full --resume outputs/miranda2019_full
"""

import sys
import os
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional

# Add fargo3d_py/ root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add examples/ to path so we can import the HDF5Simulation from p3diso
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fargo3d import Simulation, Parameters, Grid, CoordinateSystem
from fargo3d.core.fluid import Fluid, GAS
from p3diso import HDF5Simulation  # reuse HDF5 output infrastructure

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False

# Code units: G = M_star = r_p = 1  →  Omega_K(r_p) = 1
G = 1.0
MSTAR = 1.0
R0 = 1.0          # planet orbital radius (reference radius)
TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def get_miranda2019_config(resolution: str = "test") -> Dict[str, Any]:
    """
    Return the Miranda & Rafikov (2019) Fig 6 fiducial simulation config.

    resolution: "test" | "dev" | "full"
    """
    presets = {
        # (Nphi, Nr, n_outer_steps, DT)
        # 1 orbit = 2*pi; DT = output interval in code time units
        "test":  dict(NX=256,  NY=128,  NTOT=10,  DT=TWO_PI / 10),   # 1 orbit, 10 snaps
        "10orb": dict(NX=256,  NY=128,  NTOT=100, DT=TWO_PI / 10),   # 10 orbits, 100 snaps (test res)
        "dev":   dict(NX=1024, NY=512,  NTOT=50,  DT=TWO_PI / 5),    # 5 orbits, 25 snaps
        "full":  dict(NX=2048, NY=1024, NTOT=100, DT=TWO_PI / 10),   # 10 orbits, 100 snaps
    }
    if resolution not in presets:
        raise ValueError(f"resolution must be one of {list(presets)}")
    res = presets[resolution]

    config: Dict[str, Any] = {
        "SETUP": f"miranda2019_{resolution}",

        # ── Disk physics (Miranda 2019 fiducial) ─────────────────────────────
        "ASPECTRATIO":       0.1,     # h_p = 0.1
        "SIGMASLOPE":        1.0,     # Sigma ~ r^{-1}  (p = 1)
        "FLARINGINDEX":      0.0,     # flat h  (q = 1)
        "SIGMA0":            1.0,     # surface density normalisation
        "NU":                0.0,     # no viscosity
        "SUBSTEP2":          False,   # no artificial viscosity

        # Nearly isothermal adiabatic: gamma = 1.001
        "ADIABATIC":         True,
        "GAMMA":             1.001,

        # ── Planet ───────────────────────────────────────────────────────────
        "PLANETS": [{
            "name":          "Miranda2019Planet",
            "distance":      1.0,     # r_p = 1 (code units)
            "mass":          1.0e-5,  # M_p / M_star  (linear regime)
            "accretion":     0.0,
            "feels_disk":    False,
            "feels_others":  False,
            "eccentricity":  0.0,
            "inclination":   0.0,
        }],
        # Softening  epsilon = 0.6 H_p
        # _planet_softening = ASPECTRATIO * (r/R0)^FLARINGINDEX * r * THICKNESSSMOOTHING
        #                   = 0.1 * 1 * 1 * 0.6 = 0.06  (at r_p = 1)
        "THICKNESSSMOOTHING": 0.6,

        # ── Rotating frame ───────────────────────────────────────────────────
        "OMEGAFRAME":        1.0,     # Omega_K(r_p=1) with GM=1
        "FRAME":             "F",
        "INDIRECTTERM":      False,

        # ── Stockholm damping ────────────────────────────────────────────────
        # DAMPINGZONE = 1.15:
        #   Y_inf = YMIN * 1.15^(2/3) ≈ 0.05 * 1.097 ≈ 0.0548
        #   Y_sup = YMAX * 1.15^(-2/3) ≈ 5.0 / 1.097 ≈ 4.56
        # Paper damping zones: r < 0.06, r > 4.5 — close match.
        "STOCKHOLM":         True,
        "DAMPINGZONE":       1.15,
        "TAUDAMP":           0.3,
        # For NZ=1 (2D), disable Z-damping so Stockholm only acts radially.
        "PERIODICZ":         True,

        # ── 2D cylindrical grid ──────────────────────────────────────────────
        "COORDINATESYSTEM":  "cylindrical",
        "NX":                res["NX"],   # azimuthal (phi) cells
        "NY":                res["NY"],   # radial cells
        "NZ":                1,           # 2D: one cell in Z
        "XMIN":              -np.pi,
        "XMAX":               np.pi,
        "YMIN":              0.05,        # inner radius [r_p]
        "YMAX":              5.0,         # outer radius [r_p]
        "ZMIN":              -0.5,
        "ZMAX":               0.5,
        "SPACING":           "L",         # logarithmic radial spacing

        # ── Time stepping ────────────────────────────────────────────────────
        "DT":                res["DT"],
        "NTOT":              res["NTOT"],
        "NINTERM":           1,           # write every outer step
        "CFL":               0.44,

        # ── Output ───────────────────────────────────────────────────────────
        "OUTPUTDIR":         f"outputs/miranda2019_{resolution}",

        # ── Floor ────────────────────────────────────────────────────────────
        "FLOOR":             True,
        "DENSITYFLOOR":      1.0e-9,
    }
    return config


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------

def init_miranda2019_conditions(sim: Simulation) -> None:
    """
    Initialise the 2D cylindrical disk for the Miranda & Rafikov (2019) setup.

    Analytic initial state (2D midplane):
      Sigma(r)  = Sigma_0 * (r / r_p)^{-p}
      cs(r)     = h_p * sqrt(GM / r)          (q = 1, flat h)
      v_phi(r)  = v_K * sqrt(1 - (p+1) h_p^2) - Omega_frame * r
      v_r = v_z = 0
      energy(r) = Sigma * cs^2 / (gamma - 1)  [ADIABATIC path]
    """
    grid   = sim.grid
    fluid  = sim.fluids[0]
    params = sim.params

    h_p         = float(params.get("ASPECTRATIO",       0.1))
    p           = float(params.get("SIGMASLOPE",        1.0))
    sigma0      = float(params.get("SIGMA0",            1.0))
    gamma       = float(params.get("GAMMA",             1.001))
    omega_frame = float(params.get("OMEGAFRAME",        1.0))

    fluid.init_energy_field()

    nghy  = fluid.density.nghy
    nghz  = fluid.density.nghz
    nx_tot = grid.nx + 2 * grid.nghx
    ny_tot = grid.ny + 2 * nghy
    nz_tot = grid.nz + 2 * nghz

    # Radial coordinate array (with ghost cells)
    ymed = grid.ymed                       # shape (ny_tot,)
    r    = np.maximum(ymed, 1.0e-6)        # guard against r ≤ 0

    # Vectorised over r  →  broadcast to (nx_tot, ny_tot, nz_tot)
    cs2      = h_p * h_p * G * MSTAR / r                        # (ny_tot,)
    rho_r    = sigma0 * (r / R0) ** (-p)                        # (ny_tot,)

    # Pressure-support correction (2D cylindrical midplane)
    # dP/dr = -rho * cs^2 * (p + 1) / r  →  v_phi^2 = GM/r - (p+1)*cs^2
    corr = max(1.0 - (p + 1.0) * h_p * h_p, 0.0)
    v_phi_r = np.sqrt(G * MSTAR / r) * np.sqrt(corr) - omega_frame * r  # (ny_tot,)

    # Energy density  e = rho * cs^2 / (gamma - 1)
    energy_r = rho_r * cs2 / (gamma - 1.0)                      # (ny_tot,)

    # Broadcast to full field arrays (constant in phi and z for the initial state)
    ones = np.ones((nx_tot, ny_tot, nz_tot))
    rho_full    = ones * rho_r[np.newaxis, :, np.newaxis]
    vphi_full   = ones * v_phi_r[np.newaxis, :, np.newaxis]
    energy_full = ones * energy_r[np.newaxis, :, np.newaxis]

    try:
        import torch
        if torch.is_tensor(fluid.density.data):
            device = fluid.density.data.device
            dtype  = fluid.density.data.dtype
            def _to(arr):
                return torch.as_tensor(arr, device=device, dtype=dtype)
            fluid.density.data.copy_(_to(rho_full))
            fluid.vx.data.copy_(_to(vphi_full))
            fluid.vy.data.fill_(0.0)
            fluid.vz.data.fill_(0.0)
            if fluid.energy is not None:
                fluid.energy.data.copy_(_to(energy_full))
        else:
            raise RuntimeError("not a tensor")
    except (ImportError, RuntimeError):
        fluid.density.data[...] = rho_full
        fluid.vx.data[...]      = vphi_full
        fluid.vy.data[...]      = 0.0
        fluid.vz.data[...]      = 0.0
        if fluid.energy is not None:
            fluid.energy.data[...] = energy_full

    fluid.copy_velocities_to_temp()

    rho_min = float(np.min(rho_r))
    rho_max = float(np.max(rho_r))
    print(f"  Miranda 2019 disk initialised (2D cylindrical, NZ=1).")
    print(f"  Sigma range: [{rho_min:.3e}, {rho_max:.3e}]")
    print(f"  v_phi at r_p: {float(v_phi_r[np.argmin(np.abs(ymed - 1.0))]):.4f}")
    print(f"  cs at r_p:    {float(np.sqrt(cs2[np.argmin(np.abs(ymed - 1.0))])):.4f}")


# ---------------------------------------------------------------------------
# Main simulation runner
# ---------------------------------------------------------------------------

def miranda2019_simulation(
    resolution: str = "test",
    output_dir: Optional[str] = None,
    resume_from: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    use_gpu: Optional[bool] = None,
) -> None:
    """
    Run the Miranda & Rafikov (2019) Figure 6 benchmark simulation.

    Parameters
    ----------
    resolution : "test" | "dev" | "full"
    output_dir : override output directory
    resume_from : path to an existing output directory to restart from
    config : override the entire config dict
    """
    if not HAS_HDF5:
        print("ERROR: h5py is required for HDF5 output.")
        print("  pip install h5py")
        return

    if config is None:
        config = get_miranda2019_config(resolution)

    if use_gpu is None:
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False

    if output_dir is not None:
        config["OUTPUTDIR"] = output_dir

    orbits_total = config["NTOT"] * config["DT"] / TWO_PI
    print("=" * 62)
    print("Miranda & Rafikov (2019)  —  Figure 6 Benchmark")
    print(f"  Resolution  : {resolution}")
    print(f"  Grid        : Nphi={config['NX']}, Nr={config['NY']}, NZ={config['NZ']}")
    print(f"  Domain      : r in [{config['YMIN']}, {config['YMAX']}]  (log)")
    print(f"  Planet      : M_p = {config['PLANETS'][0]['mass']:.1e} M_*,"
          f"  r_p = {config['PLANETS'][0]['distance']}")
    print(f"  EOS         : adiabatic gamma = {config['GAMMA']}")
    print(f"  h_p         : {config['ASPECTRATIO']}")
    print(f"  Softening   : {config['THICKNESSSMOOTHING']} H_p")
    print(f"  Run time    : {orbits_total:.1f} orbits")
    print(f"  Backend     : {'GPU (CUDA)' if use_gpu else 'CPU'}")
    print(f"  Output dir  : {config['OUTPUTDIR']}")
    print("=" * 62)

    sim = HDF5Simulation(
        config=config,
        setup_name=config["SETUP"],
        use_gpu=use_gpu,
        resume_from=resume_from,
        output_dir=config["OUTPUTDIR"],
    )
    sim.coordinate_system = CoordinateSystem.CYLINDRICAL
    sim.init_conditions = lambda: init_miranda2019_conditions(sim)

    if resume_from:
        print(f"\nResuming from: {resume_from}")
        print(f"  Restarting at step: {sim.time_info.timestep}")
        print(f"  Physical time: {sim.time_info.physical_time:.4f} "
              f"= {sim.time_info.physical_time / TWO_PI:.2f} orbits")

    sim.run()

    print("=" * 62)
    print("Benchmark complete!")
    print(f"Outputs written to: {config['OUTPUTDIR']}")
    print("Run analysis with:")
    print(f"  python scripts/analyze_miranda2019_spirals.py {config['OUTPUTDIR']}")
    print("=" * 62)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Miranda & Rafikov (2019) Figure 6 benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test",  action="store_true",
                      help="Smoke test: Nphi=256, Nr=128, 1 orbit")
    mode.add_argument("--10orb", dest="ten_orb", action="store_true",
                      help="10-orbit paper check: Nphi=256, Nr=128, 10 orbits (~6 h GPU)")
    mode.add_argument("--dev",   action="store_true",
                      help="Development: Nphi=1024, Nr=512, 5 orbits")
    mode.add_argument("--full",  action="store_true",
                      help="Full run: Nphi=2048, Nr=1024, 10 orbits")
    parser.add_argument("--resume",     default=None, metavar="DIR",
                        help="Resume from existing output directory")
    parser.add_argument("--output-dir", default=None, metavar="DIR",
                        help="Override output directory")
    parser.add_argument("--no-gpu",     action="store_true",
                        help="Disable GPU even if CUDA is available")
    args = parser.parse_args()

    if args.full:
        res = "full"
    elif args.dev:
        res = "dev"
    elif args.ten_orb:
        res = "10orb"
    else:
        res = "test"   # default

    miranda2019_simulation(
        resolution=res,
        output_dir=args.output_dir,
        resume_from=args.resume,
        use_gpu=False if args.no_gpu else None,
    )
