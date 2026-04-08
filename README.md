# FARGO3D Python

A Python translation of FARGO3D, a hydrodynamics simulation code for astrophysical applications.

## Overview

FARGO3D is a hydrodynamics code designed for simulating protoplanetary disks and other astrophysical phenomena. It implements the FARGO algorithm (Fast Advection in Rotating Gaseous Objects) for efficient advection in rotating frames.

This Python translation aims to provide:
- A pure Python implementation using NumPy and Numba
- Optional GPU acceleration via PyTorch
- A more accessible and readable codebase
- Easy integration with Python scientific ecosystem

## Features

- **Multiple Coordinate Systems**: Cartesian, Cylindrical, and Spherical
- **FARGO Algorithm**: Efficient advection in rotating frames
- **Multi-fluid Support**: Gas and dust dynamics
- **MHD Module**: Magnetohydrodynamics (in progress)
- **GPU Support**: Optional acceleration via PyTorch
- **HDF5 Example Outputs**: Bundled `p3diso` examples write one HDF5 file per snapshot

## Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/fargo3d-py.git
cd fargo3d-py

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Optional GPU Support

For GPU acceleration, install PyTorch with CUDA support:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

```python
from fargo3d import Simulation, Parameters

# Create a simulation from a parameter file
sim = Simulation(param_file="disk.par", setup_name="my_disk")

# Initialize conditions
sim.init_conditions()

# Run the simulation
sim.run()
```

## Project Structure

```
fargo3d_py/
├── fargo3d/
│   ├── core/           # Core data structures
│   │   ├── grid.py     # Grid and coordinate systems
│   │   ├── field.py    # 3D and 2D field arrays
│   │   ├── fluid.py    # Multi-fluid support
│   │   ├── parameters.py # Configuration handling
│   │   └── simulation.py # Main simulation class
│   │
│   ├── hydro/          # Hydrodynamics
│   │   ├── cfl.py      # CFL condition
│   │   ├── pressure.py # Equation of state
│   │   ├── sources.py  # Source terms
│   │   └── transport.py # Advection
│   │
│   ├── fargo/          # FARGO algorithm
│   │   ├── algorithm.py # Main FARGO implementation
│   │   ├── vmed.py     # Azimuthal averaging
│   │
│   ├── boundary/       # Boundary conditions, including p3diso spherical disk ghosts
│   ├── mhd/            # MHD module (TODO)
│   ├── viscosity/      # Viscosity (TODO)
│   ├── dust/           # Dust dynamics (TODO)
│   ├── planets/        # Planetary system (TODO)
│   └── output/         # Output handling (TODO)
│
├── examples/           # Example scripts
│   ├── simple_disk.py        # Simple disk simulation
│   ├── p3diso.py            # Locally isothermal spherical disk example
│   └── p3diso_adiabatic.py  # Adiabatic spherical disk example
│
├── tests/              # Unit tests (TODO)
│
└── setup.py
```

## Translated Modules

| Original C File | Python Module | Status |
|-----------------|---------------|--------|
| mesh.c | core/grid.py | ✅ Complete |
| allocate.c | core/field.py | ✅ Complete |
| structs.h | core/fluid.py | ✅ Complete |
| param.c | core/parameters.py | ✅ Complete |
| main.c | core/simulation.py | ✅ Complete |
| cfl.c | hydro/cfl.py | ✅ Complete |
| CompPresIso.c | hydro/pressure.py | ✅ Complete |
| CompPresAd.c | hydro/pressure.py | ✅ Complete |
| substep1_x.c | hydro/sources.py | ✅ Complete |
| substep1_y.c | hydro/sources.py | ✅ Complete |
| substep1_z.c | hydro/sources.py | ✅ Complete |
| transport.c | hydro/transport.py | ✅ Complete |
| compute_vmed.c | fargo/vmed.py | ✅ Complete |
| advect_shift.c | fargo/algorithm.py | ✅ Complete |
| change_frame.c | fargo/algorithm.py | ✅ Complete |
| boundary.c | boundary/conditions.py | ✅ Complete |
| mhd.c | mhd/ | 🚧 In Progress |
| viscosity.c | viscosity/ | ✅ Complete |
| dust_diffusion.c | dust/diffusion.py | 🚧 In Progress |
| planets.c | planets/system.py | ✅ Complete |

## Performance

The Python implementation uses:
- **NumPy** for vectorized array operations
- **Numba** JIT compilation for critical loops
- **PyTorch** for optional GPU acceleration

Performance comparison with original C code is planned.

## Running Examples

```bash
# Run the simple disk example
cd examples
python simple_disk.py

# Run the locally isothermal p3diso example
python p3diso.py --test

# Run the adiabatic p3diso example
python p3diso_adiabatic.py --test
```

The `p3diso` examples mirror the spherical half-disk setup from FARGO3D and
write HDF5 snapshots under `outputs/`.

## P3DISO Notes

- `examples/p3diso.py` follows the original locally isothermal setup.
- `examples/p3diso_adiabatic.py` is an adiabatic variant that keeps the same
  analytic disk structure and now uses equilibrium-aware energy ghost cells.
- For no-planet equilibrium checks, use `PLANETS = []` and, for the cleanest
  steady-state test, also disable viscosity and damping with `NU = 0.0`,
  `STOCKHOLM = False`, and `DAMPINGZONE = 0`.

Example no-planet adiabatic test configuration:

```python
from examples.p3diso_adiabatic import get_p3diso_test_config, p3diso_quick_test

config = get_p3diso_test_config()
config["PLANETS"] = []
config["NU"] = 0.0
config["STOCKHOLM"] = False
config["DAMPINGZONE"] = 0
config["OUTPUTDIR"] = "outputs/p3diso_ad_noplanet"

p3diso_quick_test(output_dir=config["OUTPUTDIR"], adiabatic=True, config=config)
```

Recent adiabatic fixes:

- The hydro source step now follows the adiabatic EOS path when
  `ADIABATIC = True` and `ISOTHERMAL` is not explicitly set.
- The adiabatic `p3diso` boundaries rebuild ghost-cell energy from the analytic
  disk profile instead of using symmetric energy ghosts, which keeps the
  unforced disk much closer to steady state when the planet is absent.

## Testing

```bash
# Run tests (when available)
pytest tests/
```

## Documentation

Full documentation is available at: https://fargo3d-py.readthedocs.io (planned)

## Original FARGO3D

The original FARGO3D code is available at: https://github.com/FARGO3D/fargo3d

Please cite the original FARGO3D papers if you use this code for research:
- Benítez-Llambay & Masset (2016) - FARGO3D
- Masset (2000) - FARGO algorithm

## License

GNU General Public License v3.0 (GPL-3.0) - Same as original FARGO3D

## Contributing

Contributions are welcome! Please read CONTRIBUTING.md for guidelines.

## Acknowledgments

This is a translation of the FARGO3D code originally written in C by
Pablo Benítez-Llambay and Frédéric Masset.
