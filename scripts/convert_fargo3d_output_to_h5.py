r"""Convert native C++ FARGO3D outputs into resumable ``fargo3d_py`` HDF5 files.

The generated files follow the same layout as the per-snapshot HDF5 output used
by ``fargo3d_py.examples.p3diso.HDF5Simulation`` and can be passed to
``Simulation.load_state()`` / ``--resume``.

Examples
--------
Convert the latest snapshot only:

    python scripts/convert_fargo3d_output_to_h5.py ^
        E:\Python environment\experiment\fargo3d\outputs\p3diso

Convert a specific snapshot:

    python scripts/convert_fargo3d_output_to_h5.py ^
        E:\Python environment\experiment\fargo3d\outputs\p3diso ^
        --snapshot 10 ^
        --output-dir E:\Python environment\experiment\tmp\cpp_resume ^
        --overwrite

Convert every snapshot found in the source directory:

    python scripts/convert_fargo3d_output_to_h5.py ^
        E:\Python environment\experiment\fargo3d\outputs\p3diso ^
        --all
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fargo3d.core.fluid import DUST, GAS
from fargo3d.core.parameters import Parameters


FIELD_SUFFIXES = {
    "density": "dens",
    "vx": "vx",
    "vy": "vy",
    "vz": "vz",
    "energy": "energy",
}

DENSITY_FILE_PATTERN = re.compile(r"^(?P<fluid>.+?)dens(?P<index>\d+)\.dat$")


@dataclass(frozen=True)
class Geometry:
    nx: int
    ny: int
    nz: int
    nghx: int
    nghy: int
    nghz: int
    x_edges_full: np.ndarray
    y_edges_full: np.ndarray
    z_edges_full: np.ndarray
    x_centers_full: np.ndarray
    y_centers_full: np.ndarray
    z_centers_full: np.ndarray
    dx_full: np.ndarray
    dy_full: np.ndarray
    dz_full: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    x_centers: np.ndarray
    y_centers: np.ndarray
    z_centers: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray


@dataclass(frozen=True)
class SnapshotInfo:
    output_number: int
    timestep: int
    physical_time: float
    dt_attr: float
    physical_time_source: str
    dt_source: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert native C++ FARGO3D output snapshots into resumable "
            "fargo3d_py HDF5 files."
        )
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="Directory containing FARGO3D outputs such as gasdens*.dat and domain_*.dat.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory where converted output%%05d.h5 files will be written. "
            "Defaults to <source_dir>/converted_h5."
        ),
    )
    parser.add_argument(
        "--param-file",
        type=Path,
        default=None,
        help="Optional parameter file to use instead of <source_dir>/variables.par.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--snapshot",
        type=int,
        action="append",
        default=None,
        help="Specific output number to convert. Can be provided multiple times.",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="Convert every detected snapshot instead of only the latest one.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float64", "float32"),
        default="auto",
        help="Binary field dtype to read from native FARGO3D files.",
    )
    parser.add_argument(
        "--compression",
        choices=("gzip", "none"),
        default="gzip",
        help="Compression mode for datasets written to HDF5.",
    )
    parser.add_argument(
        "--planet-index",
        type=int,
        default=0,
        help=(
            "Planet sidecar file index used to recover exact physical_time "
            "from planetN.dat when available."
        ),
    )
    parser.add_argument(
        "--setup-name",
        default=None,
        help="Optional setup_name attribute override for the generated HDF5 files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing converted HDF5 files.",
    )
    parser.add_argument("--nx", type=int, default=None, help="Override active NX.")
    parser.add_argument("--ny", type=int, default=None, help="Override active NY.")
    parser.add_argument("--nz", type=int, default=None, help="Override active NZ.")
    parser.add_argument("--nghx", type=int, default=None, help="Override X ghost count.")
    parser.add_argument("--nghy", type=int, default=None, help="Override Y ghost count.")
    parser.add_argument("--nghz", type=int, default=None, help="Override Z ghost count.")
    return parser


def get_read_param(params: Parameters, name: str) -> Optional[object]:
    definition = params.params.get(name.upper())
    if definition is None or not definition.read:
        return None
    return definition.value


def load_parameters(source_dir: Path, param_file: Optional[Path]) -> Parameters:
    if param_file is None:
        param_file = source_dir / "variables.par"

    params = Parameters(str(param_file)) if param_file.exists() else Parameters()
    coordinates = get_read_param(params, "COORDINATES")
    if coordinates is not None:
        params.set("COORDINATESYSTEM", str(coordinates).lower())
    return params


def read_text_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Required domain file was not found: {path}")
    values = np.loadtxt(path, dtype=np.float64)
    return np.atleast_1d(values).astype(np.float64, copy=False)


def resolve_axis(
    axis_name: str,
    raw_edges: np.ndarray,
    active_hint: Optional[int],
    ghost_hint: Optional[int],
    default_ghost: int,
) -> tuple[int, int, np.ndarray]:
    total_edges = int(raw_edges.size)
    if total_edges < 2:
        raise ValueError(f"{axis_name}: expected at least 2 domain edges, found {total_edges}")

    if active_hint is not None:
        active_cells = int(active_hint)
        if active_cells <= 0:
            raise ValueError(f"{axis_name}: active cell count must be positive")
        if ghost_hint is None:
            extra_edges = total_edges - (active_cells + 1)
            if extra_edges < 0 or extra_edges % 2 != 0:
                raise ValueError(
                    f"{axis_name}: cannot infer ghost count from {total_edges} edges "
                    f"and {active_cells} active cells"
                )
            ghost_cells = extra_edges // 2
        else:
            ghost_cells = int(ghost_hint)
    else:
        ghost_cells = default_ghost if ghost_hint is None else int(ghost_hint)
        active_cells = total_edges - 1 - 2 * ghost_cells
        if active_cells <= 0:
            raise ValueError(
                f"{axis_name}: inferred non-positive active cell count from "
                f"{total_edges} edges and {ghost_cells} ghost cells"
            )

    expected_edges = active_cells + 1 + 2 * ghost_cells
    if expected_edges != total_edges:
        raise ValueError(
            f"{axis_name}: edge count mismatch, expected {expected_edges} values "
            f"for active={active_cells} and ghosts={ghost_cells}, found {total_edges}"
        )

    active_edges = raw_edges[ghost_cells:ghost_cells + active_cells + 1]
    return active_cells, ghost_cells, active_edges


def resolve_geometry(args: argparse.Namespace, params: Parameters, source_dir: Path) -> Geometry:
    raw_x = read_text_array(source_dir / "domain_x.dat")
    raw_y = read_text_array(source_dir / "domain_y.dat")
    raw_z = read_text_array(source_dir / "domain_z.dat")

    nx_hint = args.nx if args.nx is not None else get_read_param(params, "NX")
    ny_hint = args.ny if args.ny is not None else get_read_param(params, "NY")
    nz_hint = args.nz if args.nz is not None else get_read_param(params, "NZ")

    nghx_hint = args.nghx if args.nghx is not None else get_read_param(params, "NGHX")
    nghy_hint = args.nghy if args.nghy is not None else get_read_param(params, "NGHY")
    nghz_hint = args.nghz if args.nghz is not None else get_read_param(params, "NGHZ")

    nx, nghx, x_edges = resolve_axis("X", raw_x, nx_hint, nghx_hint, default_ghost=0)
    ny, nghy, y_edges = resolve_axis("Y", raw_y, ny_hint, nghy_hint, default_ghost=3)
    nz, nghz, z_edges = resolve_axis("Z", raw_z, nz_hint, nghz_hint, default_ghost=3)

    x_centers_full = 0.5 * (raw_x[:-1] + raw_x[1:])
    y_centers_full = 0.5 * (raw_y[:-1] + raw_y[1:])
    z_centers_full = 0.5 * (raw_z[:-1] + raw_z[1:])

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    dx_full = np.diff(raw_x)
    dy_full = np.diff(raw_y)
    dz_full = np.diff(raw_z)

    dx = np.diff(x_edges)
    dy = np.diff(y_edges)
    dz = np.diff(z_edges)

    return Geometry(
        nx=nx,
        ny=ny,
        nz=nz,
        nghx=nghx,
        nghy=nghy,
        nghz=nghz,
        x_edges_full=raw_x,
        y_edges_full=raw_y,
        z_edges_full=raw_z,
        x_centers_full=x_centers_full,
        y_centers_full=y_centers_full,
        z_centers_full=z_centers_full,
        dx_full=dx_full,
        dy_full=dy_full,
        dz_full=dz_full,
        x_edges=x_edges,
        y_edges=y_edges,
        z_edges=z_edges,
        x_centers=x_centers,
        y_centers=y_centers,
        z_centers=z_centers,
        dx=dx,
        dy=dy,
        dz=dz,
    )


def fluid_sort_key(name: str) -> tuple[int, int, str]:
    fluid = name.lower()
    if fluid == "gas":
        return (0, 0, fluid)
    dust_match = re.fullmatch(r"dust(\d+)", fluid)
    if dust_match is not None:
        return (1, int(dust_match.group(1)), fluid)
    return (2, 0, fluid)


def discover_fluid_snapshots(source_dir: Path) -> dict[str, set[int]]:
    fluid_snapshots: dict[str, set[int]] = {}
    for path in source_dir.iterdir():
        match = DENSITY_FILE_PATTERN.match(path.name)
        if match is None:
            continue
        fluid = match.group("fluid")
        output_number = int(match.group("index"))
        fluid_snapshots.setdefault(fluid, set()).add(output_number)

    if not fluid_snapshots:
        raise FileNotFoundError(
            f"No native density files matching '<fluid>dens<number>.dat' were found in {source_dir}"
        )
    return fluid_snapshots


def select_snapshots(
    available_snapshots: Iterable[int],
    requested_snapshots: Optional[list[int]],
    convert_all: bool,
) -> list[int]:
    available = sorted(set(int(value) for value in available_snapshots))
    if not available:
        raise ValueError("No snapshots were detected")

    if convert_all:
        return available
    if requested_snapshots:
        selected = sorted(set(int(value) for value in requested_snapshots))
        missing = [value for value in selected if value not in available]
        if missing:
            raise ValueError(f"Requested snapshots were not found: {missing}")
        return selected
    return [available[-1]]


def detect_field_dtype(
    dtype_arg: str,
    params: Parameters,
    geometry: Geometry,
    source_dir: Path,
    fluids: list[str],
    snapshots: list[int],
) -> np.dtype:
    if dtype_arg == "float64":
        return np.dtype(np.float64)
    if dtype_arg == "float32":
        return np.dtype(np.float32)

    realtype = get_read_param(params, "REALTYPE")
    if realtype is not None:
        realtype_l = str(realtype).lower()
        if realtype_l in {"float64", "double"}:
            return np.dtype(np.float64)
        if realtype_l in {"float32", "float"}:
            return np.dtype(np.float32)

    sample_file = source_dir / f"{fluids[0]}dens{snapshots[0]}.dat"
    active_cells = geometry.nx * geometry.ny * geometry.nz
    if sample_file.exists():
        file_size = sample_file.stat().st_size
        if file_size == active_cells * 8:
            return np.dtype(np.float64)
        if file_size == active_cells * 4:
            return np.dtype(np.float32)

    return np.dtype(np.float64)


def reshape_native_field(data: np.ndarray, geometry: Geometry) -> Optional[np.ndarray]:
    active_shape = (geometry.nx, geometry.ny, geometry.nz)
    active_count = geometry.nx * geometry.ny * geometry.nz
    if data.size == active_count:
        return np.ascontiguousarray(data.reshape(active_shape, order="F"))

    full_shape = (
        geometry.nx + 2 * geometry.nghx,
        geometry.ny + 2 * geometry.nghy,
        geometry.nz + 2 * geometry.nghz,
    )
    full_count = int(np.prod(full_shape))
    if data.size == full_count:
        reshaped = data.reshape(full_shape, order="F")
        return np.ascontiguousarray(
            reshaped[
                geometry.nghx:geometry.nghx + geometry.nx,
                geometry.nghy:geometry.nghy + geometry.ny,
                geometry.nghz:geometry.nghz + geometry.nz,
            ]
        )

    return None


def read_field_file(path: Path, dtype: np.dtype, geometry: Geometry) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)

    raw = np.fromfile(path, dtype=dtype)
    reshaped = reshape_native_field(raw, geometry)
    if reshaped is not None:
        return reshaped

    alternate_dtype = np.float64 if dtype == np.dtype(np.float32) else np.float32
    raw_alternate = np.fromfile(path, dtype=alternate_dtype)
    reshaped = reshape_native_field(raw_alternate, geometry)
    if reshaped is not None:
        return reshaped.astype(dtype, copy=False)

    try:
        text = np.loadtxt(path, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"Could not decode {path.name} as binary {dtype.name}/{alternate_dtype.__name__} "
            "or as a text field"
        ) from exc

    flat_text = np.atleast_1d(text).ravel()
    reshaped = reshape_native_field(flat_text, geometry)
    if reshaped is None:
        raise ValueError(
            f"{path.name} contains {flat_text.size} values, which does not match the "
            f"expected active or ghosted field size for ({geometry.nx}, {geometry.ny}, {geometry.nz})"
        )
    return reshaped.astype(dtype, copy=False)


def read_physical_time_from_planet(
    source_dir: Path,
    output_number: int,
    planet_index: int,
) -> Optional[float]:
    planet_file = source_dir / f"planet{planet_index}.dat"
    if not planet_file.exists():
        return None

    with planet_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 9:
                continue
            if int(parts[0]) == output_number:
                return float(parts[8])
    return None


def build_snapshot_info(
    output_number: int,
    params: Parameters,
    source_dir: Path,
    planet_index: int,
) -> SnapshotInfo:
    ninterm_value = get_read_param(params, "NINTERM")
    dt_value = get_read_param(params, "DT")

    ninterm = int(ninterm_value) if ninterm_value is not None else 1
    dt_outer = float(dt_value) if dt_value is not None else 0.0
    timestep = output_number * ninterm

    physical_time = read_physical_time_from_planet(source_dir, output_number, planet_index)
    if physical_time is None:
        if dt_outer > 0.0:
            physical_time = timestep * dt_outer
            physical_time_source = "estimated_from_DT_and_NINTERM"
        else:
            physical_time = 0.0
            physical_time_source = "unavailable_in_native_output"
    else:
        physical_time_source = f"planet{planet_index}.dat"

    if output_number == 0:
        dt_attr = 0.0
        dt_source = "initial_output"
    else:
        if dt_outer > 0.0:
            dt_attr = dt_outer
            dt_source = "estimated_from_DT"
        else:
            dt_attr = 0.0
            dt_source = "unavailable_in_native_output"

    return SnapshotInfo(
        output_number=output_number,
        timestep=timestep,
        physical_time=physical_time,
        dt_attr=dt_attr,
        physical_time_source=physical_time_source,
        dt_source=dt_source,
    )


def fluid_type_for_name(fluid_name: str) -> int:
    lower_name = fluid_name.lower()
    if lower_name.startswith("dust"):
        return DUST
    return GAS


def iter_parameter_attrs(params: Parameters) -> Iterable[tuple[str, object]]:
    for name in sorted(params.params):
        value = params.params[name].value
        if isinstance(value, bool):
            yield name, int(value)
        elif isinstance(value, (int, np.integer, float, np.floating, str, bytes)):
            yield name, value


def write_snapshot_h5(
    source_dir: Path,
    output_dir: Path,
    setup_name: str,
    coordinate_system: str,
    params: Parameters,
    geometry: Geometry,
    storage_dtype: np.dtype,
    fluids: list[str],
    snapshot: SnapshotInfo,
    overwrite: bool,
    compression: Optional[str],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / f"output{snapshot.output_number:05d}.h5"
    if h5_path.exists() and not overwrite:
        raise FileExistsError(
            f"{h5_path} already exists. Re-run with --overwrite to replace it."
        )

    dataset_kwargs = {}
    if compression is not None:
        dataset_kwargs["compression"] = compression

    with h5py.File(h5_path, "w") as handle:
        handle.attrs["setup_name"] = setup_name
        handle.attrs["created"] = datetime.now().isoformat()
        handle.attrs["coordinate_system"] = coordinate_system
        handle.attrs["timestep"] = snapshot.timestep
        handle.attrs["physical_time"] = snapshot.physical_time
        handle.attrs["dt"] = snapshot.dt_attr
        handle.attrs["converted_from"] = str(source_dir)
        handle.attrs["converted_output_number"] = snapshot.output_number
        handle.attrs["physical_time_source"] = snapshot.physical_time_source
        handle.attrs["dt_source"] = snapshot.dt_source

        grid_group = handle.create_group("grid")
        # Store ghost-inclusive geometry under the canonical names so the
        # current resume loader can restore the full mesh without length
        # mismatches. Active-cell-only copies are also written alongside them.
        grid_group.create_dataset("xmed", data=geometry.x_centers_full, **dataset_kwargs)
        grid_group.create_dataset("ymed", data=geometry.y_centers_full, **dataset_kwargs)
        grid_group.create_dataset("zmed", data=geometry.z_centers_full, **dataset_kwargs)
        grid_group.create_dataset("xmin", data=geometry.x_edges_full, **dataset_kwargs)
        grid_group.create_dataset("ymin", data=geometry.y_edges_full, **dataset_kwargs)
        grid_group.create_dataset("zmin", data=geometry.z_edges_full, **dataset_kwargs)
        grid_group.create_dataset("dx", data=geometry.dx_full, **dataset_kwargs)
        grid_group.create_dataset("dy", data=geometry.dy_full, **dataset_kwargs)
        grid_group.create_dataset("dz", data=geometry.dz_full, **dataset_kwargs)
        grid_group.create_dataset("xmed_active", data=geometry.x_centers, **dataset_kwargs)
        grid_group.create_dataset("ymed_active", data=geometry.y_centers, **dataset_kwargs)
        grid_group.create_dataset("zmed_active", data=geometry.z_centers, **dataset_kwargs)
        grid_group.create_dataset("xmin_active", data=geometry.x_edges, **dataset_kwargs)
        grid_group.create_dataset("ymin_active", data=geometry.y_edges, **dataset_kwargs)
        grid_group.create_dataset("zmin_active", data=geometry.z_edges, **dataset_kwargs)
        grid_group.create_dataset("dx_active", data=geometry.dx, **dataset_kwargs)
        grid_group.create_dataset("dy_active", data=geometry.dy, **dataset_kwargs)
        grid_group.create_dataset("dz_active", data=geometry.dz, **dataset_kwargs)
        grid_group.attrs["nx"] = geometry.nx
        grid_group.attrs["ny"] = geometry.ny
        grid_group.attrs["nz"] = geometry.nz
        grid_group.attrs["nghx"] = geometry.nghx
        grid_group.attrs["nghy"] = geometry.nghy
        grid_group.attrs["nghz"] = geometry.nghz

        parameters_group = handle.create_group("parameters")
        for key, value in iter_parameter_attrs(params):
            parameters_group.attrs[key] = value

        for fluid_prefix in fluids:
            fluid_name = fluid_prefix.lower()
            fluid_group = handle.create_group(fluid_name)
            for dataset_name, suffix in FIELD_SUFFIXES.items():
                field_path = source_dir / f"{fluid_prefix}{suffix}{snapshot.output_number}.dat"
                if not field_path.exists():
                    if dataset_name == "energy":
                        continue
                    raise FileNotFoundError(
                        f"Required field file not found for fluid '{fluid_prefix}': {field_path.name}"
                    )
                data = read_field_file(field_path, storage_dtype, geometry)
                fluid_group.create_dataset(dataset_name, data=data, **dataset_kwargs)

            fluid_group.attrs["name"] = fluid_name
            fluid_group.attrs["type"] = fluid_type_for_name(fluid_name)
            fluid_group.attrs["source_prefix"] = fluid_prefix

    return h5_path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

    output_dir = args.output_dir.resolve() if args.output_dir else source_dir / "converted_h5"
    params = load_parameters(source_dir, args.param_file.resolve() if args.param_file else None)
    geometry = resolve_geometry(args, params, source_dir)
    fluid_snapshots = discover_fluid_snapshots(source_dir)
    fluids = sorted(fluid_snapshots.keys(), key=fluid_sort_key)

    available_snapshots = set()
    for values in fluid_snapshots.values():
        available_snapshots.update(values)
    snapshots = select_snapshots(available_snapshots, args.snapshot, args.all)

    storage_dtype = detect_field_dtype(args.dtype, params, geometry, source_dir, fluids, snapshots)

    coordinate_value = get_read_param(params, "COORDINATESYSTEM")
    if coordinate_value is None:
        coordinate_value = get_read_param(params, "COORDINATES")
    coordinate_system = str(coordinate_value or "cylindrical").lower()

    setup_value = get_read_param(params, "SETUP")
    setup_name = args.setup_name or str(setup_value or source_dir.name)
    compression = None if args.compression == "none" else args.compression

    print(f"Source directory: {source_dir}")
    print(f"Output directory: {output_dir}")
    print(
        f"Geometry: nx={geometry.nx}, ny={geometry.ny}, nz={geometry.nz}, "
        f"ghosts=({geometry.nghx}, {geometry.nghy}, {geometry.nghz})"
    )
    print(f"Fluids: {', '.join(fluids)}")
    print(f"Snapshots: {', '.join(str(value) for value in snapshots)}")
    print(f"Detected field dtype: {storage_dtype.name}")

    converted_paths: list[Path] = []
    for output_number in snapshots:
        missing_density = [fluid for fluid in fluids if output_number not in fluid_snapshots[fluid]]
        if missing_density:
            raise FileNotFoundError(
                f"Snapshot {output_number} is missing density files for fluids: {', '.join(missing_density)}"
            )

        snapshot = build_snapshot_info(output_number, params, source_dir, args.planet_index)
        h5_path = write_snapshot_h5(
            source_dir=source_dir,
            output_dir=output_dir,
            setup_name=setup_name,
            coordinate_system=coordinate_system,
            params=params,
            geometry=geometry,
            storage_dtype=storage_dtype,
            fluids=fluids,
            snapshot=snapshot,
            overwrite=args.overwrite,
            compression=compression,
        )
        converted_paths.append(h5_path)
        print(
            f"Wrote {h5_path.name}: timestep={snapshot.timestep}, "
            f"t={snapshot.physical_time:.12g}, dt={snapshot.dt_attr:.12g}"
        )

    print(f"Done. Converted {len(converted_paths)} snapshot(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
