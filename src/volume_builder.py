"""Build 3D numpy volumes from sorted DICOM slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .dicom_loader import SeriesInfo


@dataclass
class VolumeData:
    """Container for a reconstructed 3D volume and its spatial metadata."""

    volume: np.ndarray  # float32, shape [slices, rows, cols]
    spacing: tuple[float, float, float]  # (slice_spacing, pixel_spacing_y, pixel_spacing_x)
    origin: tuple[float, float, float]  # from first slice ImagePositionPatient
    direction: np.ndarray  # 3x3 direction cosine matrix
    series_info: SeriesInfo


def build_volume(
    series_info: SeriesInfo,
    slices: list,
) -> VolumeData:
    """Construct a 3D volume from sorted pydicom datasets.

    Parameters
    ----------
    series_info : SeriesInfo
        Metadata about the DICOM series.
    slices : list[pydicom.Dataset]
        Sorted list of pydicom datasets (slice order must already be correct).

    Returns
    -------
    VolumeData
        The assembled volume with spatial metadata.
    """
    if not slices:
        raise ValueError("Cannot build volume from an empty slice list.")

    # --- extract pixel arrays and apply modality LUT ---
    arrays: list[np.ndarray] = []
    for ds in slices:
        arr = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        if slope != 1.0 or intercept != 0.0:
            arr = arr * slope + intercept

        arrays.append(arr)

    volume = np.stack(arrays, axis=0).astype(np.float32)

    # --- compute slice spacing from ImagePositionPatient ---
    if len(slices) >= 2:
        pos_first = np.array(slices[0].ImagePositionPatient, dtype=np.float64)
        pos_second = np.array(slices[1].ImagePositionPatient, dtype=np.float64)
        slice_spacing = float(np.linalg.norm(pos_second - pos_first))
    else:
        slice_spacing = float(series_info.slice_thickness)

    spacing = (
        slice_spacing,
        float(series_info.pixel_spacing[0]),
        float(series_info.pixel_spacing[1]),
    )

    # --- origin from first slice ---
    origin = tuple(float(v) for v in slices[0].ImagePositionPatient)

    # --- direction cosine matrix from ImageOrientationPatient ---
    direction = _build_direction_matrix(slices)

    return VolumeData(
        volume=volume,
        spacing=spacing,
        origin=origin,
        direction=direction,
        series_info=series_info,
    )


def volume_to_nifti(
    volume_data: VolumeData,
    output_path: str | Path,
) -> sitk.Image:
    """Convert a VolumeData to NIfTI and write it to disk.

    Parameters
    ----------
    volume_data : VolumeData
        The volume to convert.
    output_path : str | Path
        Destination file path (e.g. ``"output.nii.gz"``).

    Returns
    -------
    sitk.Image
        The SimpleITK image that was written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # SimpleITK expects (x, y, z) ordering, so transpose from [slices, rows, cols]
    # to [cols, rows, slices] before handing off.
    image = sitk.GetImageFromArray(volume_data.volume)

    # spacing: SimpleITK uses (x, y, z) = (col, row, slice)
    image.SetSpacing((
        volume_data.spacing[2],  # pixel_spacing_x
        volume_data.spacing[1],  # pixel_spacing_y
        volume_data.spacing[0],  # slice_spacing
    ))

    image.SetOrigin(volume_data.origin)

    # Flatten the 3x3 direction matrix to the 9-element tuple SimpleITK expects.
    image.SetDirection(volume_data.direction.flatten().tolist())

    sitk.WriteImage(image, str(output_path))
    return image


def normalize_volume(
    volume: np.ndarray,
    percentile_low: float = 1,
    percentile_high: float = 99,
) -> np.ndarray:
    """Clip to a percentile window and scale to [0, 1].

    Parameters
    ----------
    volume : np.ndarray
        Input volume (any shape).
    percentile_low : float
        Lower percentile for clipping (default 1).
    percentile_high : float
        Upper percentile for clipping (default 99).

    Returns
    -------
    np.ndarray
        Normalized float32 array in [0, 1].
    """
    low = np.percentile(volume, percentile_low)
    high = np.percentile(volume, percentile_high)

    clipped = np.clip(volume, low, high)

    denom = high - low
    if denom == 0:
        return np.zeros_like(clipped, dtype=np.float32)

    return ((clipped - low) / denom).astype(np.float32)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_direction_matrix(slices: list) -> np.ndarray:
    """Derive a 3x3 direction cosine matrix from ImageOrientationPatient.

    The first two columns come directly from the orientation tag.  The third
    column (slice normal) is their cross product.
    """
    orientation = np.array(slices[0].ImageOrientationPatient, dtype=np.float64)
    row_cosine = orientation[:3]
    col_cosine = orientation[3:]
    slice_cosine = np.cross(row_cosine, col_cosine)

    direction = np.column_stack((row_cosine, col_cosine, slice_cosine))
    return direction
