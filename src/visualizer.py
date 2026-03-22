"""Visualization utilities for MRI volumes.

Creates orthogonal slice views, montages, comparisons, overlays, and
individual slice exports from VolumeData objects produced by
volume_builder.py.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

if TYPE_CHECKING:
    from volume_builder import VolumeData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _display_range(data: np.ndarray) -> tuple[float, float]:
    """Return 1st and 99th percentile of *data* for robust windowing."""
    vmin = float(np.percentile(data, 1))
    vmax = float(np.percentile(data, 99))
    return vmin, vmax


def _middle_slice_idx(volume: np.ndarray) -> int:
    """Return the index of the middle slice along axis 0."""
    return volume.shape[0] // 2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_orthogonal_slices(
    volumes: dict[str, "VolumeData"],
    output_path: Path,
) -> None:
    """Show the middle slice of every volume side-by-side and save as PNG.

    Parameters
    ----------
    volumes:
        Mapping of display-name to VolumeData (e.g. ``"T2-FS Axial"``).
    output_path:
        Destination PNG file path.
    """
    n = len(volumes)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, vd) in zip(axes, volumes.items()):
        vol = vd.volume
        idx = _middle_slice_idx(vol)
        slc = vol[idx]
        vmin, vmax = _display_range(vol)
        ax.imshow(slc, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(vd.series_info.description, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_series_montage(
    volume_data: "VolumeData",
    output_path: Path,
    cols: int = 6,
) -> None:
    """Display every slice of *volume_data* in a grid and save as PNG.

    Parameters
    ----------
    volume_data:
        The series to visualise.
    output_path:
        Destination PNG file path.
    cols:
        Number of columns in the montage grid.
    """
    vol = volume_data.volume
    num_slices = vol.shape[0]
    rows = math.ceil(num_slices / cols)
    vmin, vmax = _display_range(vol)

    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.asarray(axes).reshape(rows, cols)

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        if i < num_slices:
            ax.imshow(vol[i], cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_title(f"Slice {i}", fontsize=8)
        ax.axis("off")

    fig.suptitle(volume_data.series_info.description, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    vol1: "VolumeData",
    vol2: "VolumeData",
    slice_idx: int,
    output_path: Path,
) -> None:
    """Save a side-by-side comparison of two volumes at *slice_idx*.

    Useful for comparing, e.g., T1 vs. fat-saturated acquisitions.

    Parameters
    ----------
    vol1, vol2:
        The two volumes to compare.
    slice_idx:
        Slice index to display from each volume.
    output_path:
        Destination PNG file path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    for ax, vd in ((ax1, vol1), (ax2, vol2)):
        vol = vd.volume
        slc = vol[slice_idx]
        vmin, vmax = _display_range(vol)
        ax.imshow(slc, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(vd.series_info.description, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_key_slices(
    volume_data: "VolumeData",
    output_dir: Path,
    num_slices: int = 5,
) -> list[Path]:
    """Export evenly-spaced slices as individual PNG files.

    Parameters
    ----------
    volume_data:
        The series to export from.
    output_dir:
        Directory where PNGs will be written.
    num_slices:
        How many slices to export.

    Returns
    -------
    list[Path]
        Paths to the saved PNG files.
    """
    vol = volume_data.volume
    total = vol.shape[0]
    vmin, vmax = _display_range(vol)

    indices = np.linspace(0, total - 1, num_slices, dtype=int)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for idx in indices:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(vol[idx], cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"{volume_data.series_info.description} - Slice {idx}", fontsize=10)
        ax.axis("off")
        fig.tight_layout()

        dest = output_dir / f"slice_{idx:04d}.png"
        fig.savefig(str(dest), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(dest)

    return saved


def plot_overlay(
    volume_data: "VolumeData",
    mask: np.ndarray,
    output_path: Path,
    slice_idx: int | None = None,
    alpha: float = 0.3,
    title: str = "",
) -> None:
    """Overlay a segmentation mask on the MRI volume and save as PNG.

    Intended for visualising bone or ligament segmentations.

    Parameters
    ----------
    volume_data:
        The base MRI volume.
    mask:
        Binary (or integer-labelled) 3-D array with the same shape as
        ``volume_data.volume``.
    output_path:
        Destination PNG file path.
    slice_idx:
        Slice to display.  Defaults to the middle slice.
    alpha:
        Opacity of the mask overlay.
    title:
        Optional figure title.  Falls back to the series description.
    """
    vol = volume_data.volume

    if slice_idx is None:
        slice_idx = _middle_slice_idx(vol)

    slc = vol[slice_idx]
    mask_slc = mask[slice_idx]
    vmin, vmax = _display_range(vol)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(slc, cmap="gray", vmin=vmin, vmax=vmax)

    # Create a colour overlay: masked regions shown in red/jet, background
    # fully transparent.
    overlay = np.ma.masked_where(mask_slc == 0, mask_slc)
    ax.imshow(overlay, cmap="jet", alpha=alpha, interpolation="none")

    display_title = title if title else volume_data.series_info.description
    ax.set_title(display_title, fontsize=11)
    ax.axis("off")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
