#!/usr/bin/env python3
"""
Render midplane density frames from FARGO3D HDF5 outputs.

This script reads `output*.h5` snapshots, extracts the midplane density slice,
renders one rectangular radius-azimuth frame and one polar frame per output,
and then builds MP4 videos from those frames with `ffmpeg`.

Example:
    python fargo3d_py/scripts/render_midplane_density.py ^
        --input-dir fargo3d_py/examples/outputs/p3diso ^
        --save-dir tmp/p3diso_midplane
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize


CONTROL_GROUPS = {"grid", "parameters"}
OUTPUT_NUMBER_RE = re.compile(r"output(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SnapshotMeta:
    frame_index: int
    source_path: Path
    source_name: str
    output_number: Optional[int]
    physical_time: Optional[float]
    midplane_value: float
    lower_stat: float
    upper_stat: float


@dataclass(frozen=True)
class Geometry:
    coordinate_system: str
    fluid: str
    phi_edges: np.ndarray
    phi_edges_deg: np.ndarray
    radius_edges: np.ndarray
    display_radius_min: float
    midplane_target: float
    midplane_label: str


def parse_args() -> argparse.Namespace:
    help_epilog = """Examples:
  python fargo3d_py/scripts/render_midplane_density.py ^
    --input-dir fargo3d_py/examples/outputs/p3diso ^
    --save-dir tmp/p3diso_midplane

  python fargo3d_py/scripts/render_midplane_density.py ^
    --input-dir fargo3d_py/examples/outputs/p3diso_ad ^
    --save-dir E:/results/p3diso_ad_midplane ^
    --fps 12 --cmap viridis

  python fargo3d_py/scripts/render_midplane_density.py ^
    --input-dir fargo3d_py/examples/outputs/p3diso ^
    --save-dir tmp/p3diso_images_only ^
    --images-only

Output layout inside --save-dir:
  cartesian_frames/frame_00000.png
  polar_frames/frame_00000.png
  videos/midplane_density_cartesian.mp4
  videos/midplane_density_polar.mp4
  frame_manifest.csv
"""
    parser = argparse.ArgumentParser(
        description=(
            "Render midplane density from FARGO3D HDF5 snapshots.\n\n"
            "The script scans output*.h5 files, extracts the midplane density slice,\n"
            "writes one rectangular radius-azimuth PNG and one polar PNG for each\n"
            "snapshot, and\n"
            "optionally converts those frame sequences into MP4 videos with ffmpeg."
        ),
        epilog=help_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing output*.h5 files.",
    )
    parser.add_argument(
        "--save-dir",
        required=True,
        type=Path,
        help="Directory where PNG frames, CSV manifest, and MP4 files will be saved.",
    )
    parser.add_argument(
        "--pattern",
        default="output*.h5",
        help="Glob pattern used to discover HDF5 snapshots inside --input-dir.",
    )
    parser.add_argument(
        "--fluid",
        default="gas",
        help="Fluid group name to plot (default: gas).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Video frame rate in frames per second (default: 10).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="PNG resolution in dots per inch (default: 160).",
    )
    parser.add_argument(
        "--cmap",
        default="magma",
        help="Matplotlib colormap name (default: magma).",
    )
    parser.add_argument(
        "--scale",
        choices=("log", "linear"),
        default="log",
        help="Color scaling mode (default: log).",
    )
    parser.add_argument(
        "--percentile-low",
        type=float,
        default=0.5,
        help="Lower percentile for automatic global color scaling (default: 0.5).",
    )
    parser.add_argument(
        "--percentile-high",
        type=float,
        default=99.5,
        help="Upper percentile for automatic global color scaling (default: 99.5).",
    )
    parser.add_argument(
        "--vmin",
        type=float,
        default=None,
        help="Manual lower bound for the color scale.",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=None,
        help="Manual upper bound for the color scale.",
    )
    parser.add_argument(
        "--midplane-value",
        type=float,
        default=None,
        help=(
            "Coordinate value used to pick the midplane slice. "
            "Defaults to pi/2 for spherical and 0 for cylindrical outputs."
        ),
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="Path to the ffmpeg executable (default: ffmpeg).",
    )
    parser.add_argument(
        "--images-only",
        action="store_true",
        help="Only save PNG frames and skip MP4 creation.",
    )
    args = parser.parse_args()
    if args.fps <= 0.0:
        parser.error("--fps must be greater than 0.")
    if not (0.0 <= args.percentile_low < args.percentile_high <= 100.0):
        parser.error("--percentile-low and --percentile-high must satisfy 0 <= low < high <= 100.")
    return args


def sorted_snapshot_paths(input_dir: Path, pattern: str) -> list[Path]:
    files = list(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No HDF5 snapshots matching '{pattern}' were found in '{input_dir}'."
        )

    def sort_key(path: Path) -> tuple[int, str]:
        number = parse_output_number(path)
        return (number if number is not None else 10**18, path.name)

    return sorted(files, key=sort_key)


def parse_output_number(path: Path) -> Optional[int]:
    match = OUTPUT_NUMBER_RE.search(path.stem)
    if match is None:
        return None
    return int(match.group(1))


def available_fluid_groups(h5_file: h5py.File) -> list[str]:
    return [name for name in h5_file.keys() if name not in CONTROL_GROUPS]


def default_midplane_target(coordinate_system: str) -> float:
    if coordinate_system == "spherical":
        return math.pi / 2.0
    if coordinate_system == "cylindrical":
        return 0.0
    raise ValueError(
        "This script currently supports only spherical or cylindrical disk outputs. "
        f"Found coordinate system '{coordinate_system}'."
    )


def load_geometry(first_snapshot: Path, fluid: str, midplane_value: Optional[float]) -> Geometry:
    with h5py.File(first_snapshot, "r") as handle:
        coordinate_system = str(handle.attrs.get("coordinate_system", "")).lower()
        target = default_midplane_target(coordinate_system)
        if midplane_value is not None:
            target = midplane_value

        fluids = available_fluid_groups(handle)
        if fluid not in fluids:
            raise KeyError(
                f"Fluid group '{fluid}' was not found in {first_snapshot.name}. "
                f"Available fluid groups: {', '.join(fluids) or '(none)'}."
            )

        phi_edges = np.asarray(handle["grid/xmin"][:], dtype=np.float64)
        radius_edges = np.asarray(handle["grid/ymin"][:], dtype=np.float64)

    if coordinate_system == "spherical":
        midplane_label = "theta"
    else:
        midplane_label = "z"

    return Geometry(
        coordinate_system=coordinate_system,
        fluid=fluid,
        phi_edges=phi_edges,
        phi_edges_deg=np.degrees(phi_edges),
        radius_edges=radius_edges,
        display_radius_min=min(0.0, float(radius_edges[0])),
        midplane_target=target,
        midplane_label=midplane_label,
    )


def read_midplane_density(
    snapshot_path: Path,
    fluid: str,
    midplane_target: float,
) -> tuple[np.ndarray, Optional[float], float]:
    with h5py.File(snapshot_path, "r") as handle:
        zmed = np.asarray(handle["grid/zmed"][:], dtype=np.float64)
        midplane_index = int(np.argmin(np.abs(zmed - midplane_target)))
        density = np.asarray(handle[f"{fluid}/density"][:, :, midplane_index], dtype=np.float64)
        physical_time = handle.attrs.get("physical_time")
        if physical_time is not None:
            physical_time = float(physical_time)
        return density, physical_time, float(zmed[midplane_index])


def scan_snapshots(
    snapshot_paths: list[Path],
    geometry: Geometry,
    low_percentile: float,
    high_percentile: float,
) -> list[SnapshotMeta]:
    metadata: list[SnapshotMeta] = []
    for frame_index, snapshot_path in enumerate(snapshot_paths):
        density, physical_time, midplane_value = read_midplane_density(
            snapshot_path,
            geometry.fluid,
            geometry.midplane_target,
        )

        if np.any(np.isfinite(density)):
            finite_density = density[np.isfinite(density)]
        else:
            raise ValueError(f"No finite density values found in {snapshot_path}.")

        positive_density = finite_density[finite_density > 0.0]
        stat_source = positive_density if positive_density.size > 0 else finite_density

        lower_stat = float(np.percentile(stat_source, low_percentile))
        upper_stat = float(np.percentile(stat_source, high_percentile))

        metadata.append(
            SnapshotMeta(
                frame_index=frame_index,
                source_path=snapshot_path,
                source_name=snapshot_path.name,
                output_number=parse_output_number(snapshot_path),
                physical_time=physical_time,
                midplane_value=midplane_value,
                lower_stat=lower_stat,
                upper_stat=upper_stat,
            )
        )

    return metadata


def build_norm(
    metadata: list[SnapshotMeta],
    scale: str,
    manual_vmin: Optional[float],
    manual_vmax: Optional[float],
) -> Normalize:
    vmin = manual_vmin if manual_vmin is not None else min(item.lower_stat for item in metadata)
    vmax = manual_vmax if manual_vmax is not None else max(item.upper_stat for item in metadata)

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError("Unable to determine a finite global color scale.")

    if scale == "log":
        tiny = np.finfo(np.float64).tiny
        vmin = max(vmin, tiny)
        vmax = max(vmax, vmin * (1.0 + 1.0e-12))
        return LogNorm(vmin=vmin, vmax=vmax)

    if vmax <= vmin:
        vmax = vmin + 1.0e-12
    return Normalize(vmin=vmin, vmax=vmax)


def format_time_label(physical_time: Optional[float]) -> str:
    if physical_time is None:
        return "t = n/a"
    return f"t = {physical_time:.6f}"


def format_midplane_label(label: str, value: float) -> str:
    if label == "theta":
        return f"{label} = {np.degrees(value):.3f} deg"
    return f"{label} = {value:.6f}"


def render_cartesian_frame(
    density: np.ndarray,
    geometry: Geometry,
    norm: Normalize,
    cmap: str,
    meta: SnapshotMeta,
    output_path: Path,
    dpi: int,
) -> None:
    plot_density = np.clip(density.T, norm.vmin, None) if isinstance(norm, LogNorm) else density.T

    fig, ax = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    mesh = ax.pcolormesh(
        geometry.phi_edges_deg,
        geometry.radius_edges,
        plot_density,
        cmap=cmap,
        norm=norm,
        shading="auto",
    )
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colorbar.set_label("Midplane density")

    ax.set_xlim(float(geometry.phi_edges_deg[0]), float(geometry.phi_edges_deg[-1]))
    ax.set_ylim(float(geometry.radius_edges[0]), float(geometry.radius_edges[-1]))
    ax.set_aspect("auto")
    ax.set_facecolor("white")
    ax.set_xlabel("Azimuth [deg]")
    ax.set_ylabel("Radius")
    output_tag = (
        f"output{meta.output_number:05d}" if meta.output_number is not None else meta.source_path.stem
    )
    ax.set_title(
        "Midplane Density (Radius-Azimuth Rectangular View)\n"
        f"{output_tag}, {format_time_label(meta.physical_time)}, "
        f"{format_midplane_label(geometry.midplane_label, meta.midplane_value)}"
    )

    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def render_polar_frame(
    density: np.ndarray,
    geometry: Geometry,
    norm: Normalize,
    cmap: str,
    meta: SnapshotMeta,
    output_path: Path,
    dpi: int,
) -> None:
    plot_density = np.clip(density.T, norm.vmin, None) if isinstance(norm, LogNorm) else density.T

    fig, ax = plt.subplots(
        figsize=(8.5, 7.5),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )
    mesh = ax.pcolormesh(
        geometry.phi_edges,
        geometry.radius_edges,
        plot_density,
        cmap=cmap,
        norm=norm,
        shading="auto",
    )
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.08)
    colorbar.set_label("Midplane density")

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_ylim(geometry.display_radius_min, float(geometry.radius_edges[-1]))
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_title(
        "Midplane Density (Polar)\n"
        f"{meta.source_path.stem}, {format_time_label(meta.physical_time)}, "
        f"{format_midplane_label(geometry.midplane_label, meta.midplane_value)}"
    )

    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_manifest(save_dir: Path, metadata: list[SnapshotMeta]) -> Path:
    manifest_path = save_dir / "frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame_index",
                "source_file",
                "output_number",
                "physical_time",
                "midplane_value",
            ]
        )
        for item in metadata:
            writer.writerow(
                [
                    item.frame_index,
                    item.source_name,
                    "" if item.output_number is None else item.output_number,
                    "" if item.physical_time is None else f"{item.physical_time:.16g}",
                    f"{item.midplane_value:.16g}",
                ]
            )
    return manifest_path


def build_video(ffmpeg_path: str, frame_dir: Path, video_path: Path, fps: float) -> None:
    if shutil.which(ffmpeg_path) is None and not Path(ffmpeg_path).exists():
        raise FileNotFoundError(
            f"ffmpeg executable '{ffmpeg_path}' was not found. "
            "Install ffmpeg or rerun with --images-only."
        )

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        f"{fps:g}",
        "-start_number",
        "0",
        "-i",
        str(frame_dir / "frame_%05d.png"),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    save_dir = args.save_dir.resolve()

    snapshot_paths = sorted_snapshot_paths(input_dir, args.pattern)
    geometry = load_geometry(snapshot_paths[0], args.fluid, args.midplane_value)
    metadata = scan_snapshots(
        snapshot_paths,
        geometry,
        low_percentile=args.percentile_low,
        high_percentile=args.percentile_high,
    )
    norm = build_norm(
        metadata,
        scale=args.scale,
        manual_vmin=args.vmin,
        manual_vmax=args.vmax,
    )

    cartesian_dir = save_dir / "cartesian_frames"
    polar_dir = save_dir / "polar_frames"
    video_dir = save_dir / "videos"
    cartesian_dir.mkdir(parents=True, exist_ok=True)
    polar_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(snapshot_paths)} snapshots in: {input_dir}")
    print(
        f"Using global {args.scale} color scale with vmin={norm.vmin:.6e}, "
        f"vmax={norm.vmax:.6e}"
    )

    for item in metadata:
        density, _, _ = read_midplane_density(
            item.source_path,
            geometry.fluid,
            geometry.midplane_target,
        )
        cartesian_frame_path = cartesian_dir / f"frame_{item.frame_index:05d}.png"
        polar_frame_path = polar_dir / f"frame_{item.frame_index:05d}.png"

        render_cartesian_frame(
            density=density,
            geometry=geometry,
            norm=norm,
            cmap=args.cmap,
            meta=item,
            output_path=cartesian_frame_path,
            dpi=args.dpi,
        )
        render_polar_frame(
            density=density,
            geometry=geometry,
            norm=norm,
            cmap=args.cmap,
            meta=item,
            output_path=polar_frame_path,
            dpi=args.dpi,
        )
        print(
            f"Rendered frame {item.frame_index + 1}/{len(metadata)} "
            f"from {item.source_name}"
        )

    manifest_path = write_manifest(save_dir, metadata)
    print(f"Saved frame manifest to: {manifest_path}")

    if args.images_only:
        print("Skipping MP4 creation because --images-only was requested.")
        return

    cartesian_video_path = video_dir / "midplane_density_cartesian.mp4"
    polar_video_path = video_dir / "midplane_density_polar.mp4"
    build_video(args.ffmpeg, cartesian_dir, cartesian_video_path, args.fps)
    print(f"Saved rectangular radius-azimuth video to: {cartesian_video_path}")
    build_video(args.ffmpeg, polar_dir, polar_video_path, args.fps)
    print(f"Saved polar video to: {polar_video_path}")


if __name__ == "__main__":
    main()
