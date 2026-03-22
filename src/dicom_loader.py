"""Load and classify DICOM series from an elbow MRI dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom


@dataclass
class SeriesInfo:
    """Metadata for a single MRI series."""

    series_id: str
    description: str
    sequence_type: str  # T1, T2, or PD
    fat_sat: bool
    plane: str  # axial, coronal, or sagittal
    pixel_spacing: tuple[float, float]
    slice_thickness: float
    tr: float
    te: float
    rows: int
    cols: int
    num_slices: int
    dicom_dir: Path


# Standard unit vectors for plane classification.
_ROW_AXES = {
    "sagittal": np.array([0, 1, 0]),
    "coronal": np.array([1, 0, 0]),
    "axial": np.array([1, 0, 0]),
}
_COL_AXES = {
    "sagittal": np.array([0, 0, -1]),
    "coronal": np.array([0, 0, -1]),
    "axial": np.array([0, 1, 0]),
}


def _classify_plane(orientation: list[float]) -> str:
    """Classify imaging plane from ImageOrientationPatient.

    Computes the cross product of the row and column direction cosines
    to get the slice normal, then picks the standard axis it aligns with.
    """
    row_cosine = np.array(orientation[:3])
    col_cosine = np.array(orientation[3:])
    normal = np.cross(row_cosine, col_cosine)

    # The slice normal should be closest to one of the standard axes.
    axes = {"sagittal": np.array([1, 0, 0]),
            "coronal": np.array([0, 1, 0]),
            "axial": np.array([0, 0, 1])}

    best_plane = "axial"
    best_dot = 0.0
    for plane, axis in axes.items():
        dot = abs(np.dot(normal, axis))
        if dot > best_dot:
            best_dot = dot
            best_plane = plane

    return best_plane


def _classify_sequence(description: str) -> tuple[str, bool]:
    """Classify sequence type and fat saturation from SeriesDescription.

    Returns (sequence_type, fat_sat).
    """
    desc_lower = description.lower()

    if "t1" in desc_lower:
        seq_type = "T1"
    elif "t2" in desc_lower:
        seq_type = "T2"
    elif "pd" in desc_lower:
        seq_type = "PD"
    else:
        seq_type = "Unknown"

    fat_sat = "_fs" in desc_lower or "_fs_" in desc_lower

    return seq_type, fat_sat


def _read_first_valid_dicom(series_dir: Path) -> pydicom.Dataset | None:
    """Read the first valid DICOM file in a directory."""
    for path in sorted(series_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            # Require basic image metadata to be present.
            if hasattr(ds, "Rows") and hasattr(ds, "Columns"):
                return ds
        except Exception:
            continue
    return None


def _count_image_files(series_dir: Path) -> int:
    """Count files that are valid DICOM images (have pixel data)."""
    count = 0
    for path in sorted(series_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            if hasattr(ds, "Rows") and hasattr(ds, "Columns"):
                count += 1
        except Exception:
            continue
    return count


def load_all_series(data_dir: str | Path) -> dict[str, SeriesInfo]:
    """Scan a dataset directory and return metadata for every series.

    Parameters
    ----------
    data_dir : str or Path
        Root directory containing per-series subdirectories (e.g.
        ``extract/exam/M1ZI2CVT``).

    Returns
    -------
    dict[str, SeriesInfo]
        Mapping from series directory name to its metadata.
    """
    data_dir = Path(data_dir)
    skip = {"VERSION", ".DS_Store"}
    series_map: dict[str, SeriesInfo] = {}

    for entry in sorted(data_dir.iterdir()):
        if not entry.is_dir() or entry.name in skip:
            continue

        ds = _read_first_valid_dicom(entry)
        if ds is None:
            continue

        description = str(getattr(ds, "SeriesDescription", ""))
        seq_type, fat_sat = _classify_sequence(description)

        orientation = [float(v) for v in ds.ImageOrientationPatient]
        plane = _classify_plane(orientation)

        pixel_spacing = tuple(float(v) for v in ds.PixelSpacing)
        slice_thickness = float(ds.SliceThickness)
        tr = float(ds.RepetitionTime)
        te = float(ds.EchoTime)
        rows = int(ds.Rows)
        cols = int(ds.Columns)
        num_slices = _count_image_files(entry)

        info = SeriesInfo(
            series_id=entry.name,
            description=description,
            sequence_type=seq_type,
            fat_sat=fat_sat,
            plane=plane,
            pixel_spacing=pixel_spacing,
            slice_thickness=slice_thickness,
            tr=tr,
            te=te,
            rows=rows,
            cols=cols,
            num_slices=num_slices,
            dicom_dir=entry,
        )
        series_map[entry.name] = info

    return series_map


def _slice_sort_key(ds: pydicom.Dataset) -> float:
    """Compute a scalar sort key from ImagePositionPatient.

    Projects the position onto the slice normal so slices are ordered
    along the through-plane direction.
    """
    position = np.array([float(v) for v in ds.ImagePositionPatient])
    orientation = [float(v) for v in ds.ImageOrientationPatient]
    row_cosine = np.array(orientation[:3])
    col_cosine = np.array(orientation[3:])
    normal = np.cross(row_cosine, col_cosine)
    return float(np.dot(position, normal))


def load_series_slices(series_info: SeriesInfo) -> list[pydicom.Dataset]:
    """Load all DICOM slices for a series, sorted by position.

    Parameters
    ----------
    series_info : SeriesInfo
        Metadata object (as returned by :func:`load_all_series`).

    Returns
    -------
    list[pydicom.Dataset]
        DICOM datasets with pixel data, ordered by slice location.
    """
    datasets: list[pydicom.Dataset] = []

    for path in series_info.dicom_dir.iterdir():
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path))
            # Filter out files without pixel data.
            _ = ds.pixel_array  # noqa: F841
            datasets.append(ds)
        except Exception:
            continue

    datasets.sort(key=_slice_sort_key)
    return datasets
