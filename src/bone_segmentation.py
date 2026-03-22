"""Segment bones and extract anatomical landmarks for the elbow joint.

Uses TotalSegmentator for MRI bone segmentation (humerus, ulna, radius)
with a fallback to intensity-based detection when TotalSegmentator is
unavailable or the field of view is too small for reliable results.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.filters import threshold_otsu

from .volume_builder import VolumeData, volume_to_nifti

logger = logging.getLogger(__name__)

# Bone structures we expect TotalSegmentator to produce for the elbow.
_ELBOW_BONES = ("humerus", "ulna", "radius")


@dataclass
class BoneSegmentation:
    """Result of bone segmentation with estimated joint landmarks."""

    bone_masks: dict[str, np.ndarray]  # bone_name -> 3D binary mask (bool)
    joint_center: tuple[float, float, float]  # voxel coordinates
    medial_side: tuple[float, float, float]  # medial epicondyle approx (voxel)
    lateral_side: tuple[float, float, float]  # lateral epicondyle approx (voxel)
    volume_data: VolumeData  # reference volume


def run_bone_segmentation(
    volume_data: VolumeData,
    output_dir: Path,
) -> BoneSegmentation:
    """Segment elbow bones and estimate joint landmarks.

    Parameters
    ----------
    volume_data : VolumeData
        The reconstructed 3D MRI volume.
    output_dir : Path
        Directory where intermediate NIfTI files and TotalSegmentator
        output will be stored.

    Returns
    -------
    BoneSegmentation
        Bone masks and estimated anatomical landmarks.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_nifti = output_dir / "input_volume.nii.gz"
    seg_output_dir = output_dir / "totalseg_output"
    seg_output_dir.mkdir(parents=True, exist_ok=True)

    # Write volume to NIfTI for TotalSegmentator.
    volume_to_nifti(volume_data, input_nifti)

    bone_masks: dict[str, np.ndarray] = {}
    use_fallback = False

    # --- attempt TotalSegmentator ---
    try:
        logger.info("Running TotalSegmentator on %s", input_nifti)
        result = subprocess.run(
            [
                "TotalSegmentator",
                "-i", str(input_nifti),
                "-o", str(seg_output_dir),
                "--task", "total_mr",
                "--fast",
                "--ml",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )

        if result.returncode != 0:
            logger.warning(
                "TotalSegmentator exited with code %d: %s",
                result.returncode,
                result.stderr.strip(),
            )
            use_fallback = True
        else:
            # Load masks for each elbow bone.
            for bone_name in _ELBOW_BONES:
                mask_path = seg_output_dir / f"{bone_name}.nii.gz"
                if mask_path.exists():
                    mask_image = sitk.ReadImage(str(mask_path))
                    mask_array = sitk.GetArrayFromImage(mask_image)
                    bone_masks[bone_name] = (mask_array > 0).astype(bool)
                    logger.info(
                        "Loaded %s mask: %d voxels",
                        bone_name,
                        int(bone_masks[bone_name].sum()),
                    )

            if not bone_masks:
                logger.warning(
                    "TotalSegmentator ran but found no elbow bone masks — "
                    "falling back to intensity-based detection."
                )
                use_fallback = True

    except FileNotFoundError:
        logger.warning(
            "TotalSegmentator not found on PATH — "
            "falling back to intensity-based detection."
        )
        use_fallback = True
    except subprocess.TimeoutExpired:
        logger.warning(
            "TotalSegmentator timed out — "
            "falling back to intensity-based detection."
        )
        use_fallback = True
    except Exception:
        logger.exception(
            "Unexpected error running TotalSegmentator — "
            "falling back to intensity-based detection."
        )
        use_fallback = True

    if use_fallback:
        bone_masks = _fallback_bone_detection(volume_data)

    # --- estimate landmarks ---
    joint_center, medial_side, lateral_side = estimate_joint_landmarks(bone_masks)

    return BoneSegmentation(
        bone_masks=bone_masks,
        joint_center=joint_center,
        medial_side=medial_side,
        lateral_side=lateral_side,
        volume_data=volume_data,
    )


def _fallback_bone_detection(volume_data: VolumeData) -> dict[str, np.ndarray]:
    """Intensity-based bone detection for when TotalSegmentator is unavailable.

    On T1-weighted images bone marrow appears bright, so a simple Otsu
    threshold followed by morphological cleanup can isolate the major
    bony structures.

    Parameters
    ----------
    volume_data : VolumeData
        The source volume.

    Returns
    -------
    dict[str, np.ndarray]
        Detected bone regions labelled ``"bone_1"``, ``"bone_2"``, etc.
    """
    logger.info("Running fallback intensity-based bone detection.")
    vol = volume_data.volume.copy()

    # Clip to positive range for Otsu (handles potential negative values).
    vol = np.clip(vol, 0, None)

    # Skip empty or constant volumes.
    if vol.max() == vol.min():
        logger.warning("Volume has zero dynamic range; returning empty masks.")
        return {}

    # Otsu threshold.
    threshold = threshold_otsu(vol[vol > 0])
    binary = vol > threshold

    # Morphological cleanup: close small holes, then open to remove noise.
    struct = ndimage.generate_binary_structure(3, 1)
    binary = ndimage.binary_closing(binary, structure=struct, iterations=2)
    binary = ndimage.binary_opening(binary, structure=struct, iterations=2)

    # Label connected components and keep the 2-3 largest.
    labelled, num_features = ndimage.label(binary, structure=struct)
    if num_features == 0:
        logger.warning("No connected components found in fallback detection.")
        return {}

    component_sizes = ndimage.sum(binary, labelled, range(1, num_features + 1))
    # Indices sorted by descending size (1-based labels).
    ranked_labels = np.argsort(component_sizes)[::-1] + 1

    bone_masks: dict[str, np.ndarray] = {}
    n_keep = min(3, num_features)
    for i in range(n_keep):
        label_id = ranked_labels[i]
        mask = (labelled == label_id).astype(bool)
        bone_masks[f"bone_{i + 1}"] = mask
        logger.info(
            "Fallback bone_%d: %d voxels", i + 1, int(mask.sum()),
        )

    return bone_masks


def estimate_joint_landmarks(
    bone_masks: dict[str, np.ndarray],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Estimate elbow joint center and medial/lateral epicondyle locations.

    Parameters
    ----------
    bone_masks : dict[str, np.ndarray]
        Mapping of bone name to 3D boolean mask.

    Returns
    -------
    joint_center : tuple[float, float, float]
        Estimated joint centre in voxel coordinates (slice, row, col).
    medial_side : tuple[float, float, float]
        Approximate medial epicondyle in voxel coordinates.
    lateral_side : tuple[float, float, float]
        Approximate lateral epicondyle in voxel coordinates.
    """
    if not bone_masks:
        # No masks at all — return volume centre as a neutral fallback.
        logger.warning("No bone masks available; returning zeros for landmarks.")
        zero = (0.0, 0.0, 0.0)
        return zero, zero, zero

    # Pick the two largest bone masks for landmark estimation.
    masks_sorted = sorted(
        bone_masks.items(),
        key=lambda kv: kv[1].sum(),
        reverse=True,
    )

    mask_a_name, mask_a = masks_sorted[0]
    if len(masks_sorted) >= 2:
        mask_b_name, mask_b = masks_sorted[1]
    else:
        # Only one bone found — derive landmarks from its geometry alone.
        mask_b_name, mask_b = mask_a_name, mask_a

    # --- joint centre ---
    joint_center = _joint_center_from_masks(mask_a, mask_b)

    # --- medial / lateral from bone geometry ---
    medial_side, lateral_side = _medial_lateral_from_masks(
        mask_a, mask_b, joint_center,
    )

    return joint_center, medial_side, lateral_side


def _joint_center_from_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float, float]:
    """Estimate the joint centre from two bone masks.

    If the masks overlap, the centroid of the overlap region is used.
    Otherwise, the midpoint between the closest surface points of the two
    masks is returned.
    """
    overlap = mask_a & mask_b
    if overlap.any():
        coords = np.argwhere(overlap)
        centre = coords.mean(axis=0)
        return (float(centre[0]), float(centre[1]), float(centre[2]))

    # No overlap — find closest point pair via distance transform.
    dist_a = ndimage.distance_transform_edt(~mask_a)
    # Value of dist_a at each voxel of mask_b gives distance to mask_a.
    dist_values = dist_a[mask_b]
    if dist_values.size == 0:
        # Degenerate case.
        centre_a = np.array(ndimage.center_of_mass(mask_a))
        return (float(centre_a[0]), float(centre_a[1]), float(centre_a[2]))

    # Voxel in mask_b closest to mask_a.
    b_coords = np.argwhere(mask_b)
    closest_b_idx = np.argmin(dist_values)
    closest_b = b_coords[closest_b_idx]

    # Corresponding closest voxel in mask_a.
    dist_b = ndimage.distance_transform_edt(~mask_b)
    a_coords = np.argwhere(mask_a)
    a_dist_values = dist_b[mask_a]
    closest_a_idx = np.argmin(a_dist_values)
    closest_a = a_coords[closest_a_idx]

    midpoint = (closest_a + closest_b) / 2.0
    return (float(midpoint[0]), float(midpoint[1]), float(midpoint[2]))


def _medial_lateral_from_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    joint_center: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Estimate medial and lateral sides from bone geometry near the joint.

    Strategy: collect bone voxels near the joint centre, compute their
    principal axis in the row-col plane, and project outward along the
    axis perpendicular to the bone long axis to get medial/lateral
    estimates.
    """
    jc = np.array(joint_center)

    # Combine both masks for a neighbourhood search.
    combined = mask_a | mask_b
    coords = np.argwhere(combined).astype(float)

    if coords.shape[0] < 3:
        offset = np.array([0.0, 5.0, 0.0])
        return (
            tuple(float(v) for v in jc + offset),
            tuple(float(v) for v in jc - offset),
        )

    # Select voxels within a neighbourhood of the joint centre.
    distances = np.linalg.norm(coords - jc, axis=1)
    radius = np.percentile(distances, 25)  # inner 25 % of bone voxels
    radius = max(radius, 5.0)
    nearby = coords[distances <= radius]

    if nearby.shape[0] < 3:
        nearby = coords

    # PCA in the row-col plane (axes 1 and 2).
    rc = nearby[:, 1:3]  # (row, col) components
    rc_centred = rc - rc.mean(axis=0)
    cov = np.cov(rc_centred, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # The eigenvector with the *smallest* eigenvalue is perpendicular to
    # the bone long axis — this approximates the medial-lateral direction.
    ml_direction_rc = eigenvectors[:, 0]  # smallest eigenvalue first
    ml_direction = np.array([0.0, ml_direction_rc[0], ml_direction_rc[1]])
    ml_direction = ml_direction / (np.linalg.norm(ml_direction) + 1e-12)

    # Project outward from joint centre.
    extent = radius * 0.5
    side_a = jc + ml_direction * extent
    side_b = jc - ml_direction * extent

    # Convention: medial is towards positive column direction (arbitrary
    # but consistent for a given scan orientation).
    if side_a[2] >= side_b[2]:
        medial = side_a
        lateral = side_b
    else:
        medial = side_b
        lateral = side_a

    return (
        (float(medial[0]), float(medial[1]), float(medial[2])),
        (float(lateral[0]), float(lateral[1]), float(lateral[2])),
    )
