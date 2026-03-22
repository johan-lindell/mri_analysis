"""Analyze signal intensity within segmented ligament and bone regions to grade damage."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from .volume_builder import VolumeData


# ---------------------------------------------------------------------------
# Enums & data classes
# ---------------------------------------------------------------------------

class DamageGrade(IntEnum):
    """Ligament damage severity grade."""

    NORMAL = 0
    SPRAIN = 1
    PARTIAL_TEAR = 2
    COMPLETE_TEAR = 3


@dataclass
class LigamentAssessment:
    """Assessment result for a single ligament."""

    name: str
    grade: DamageGrade
    mean_signal: float
    max_signal: float
    signal_ratio: float  # vs reference tissue
    continuity_score: float  # 0-1, fiber continuity measure
    description: str  # human-readable assessment


@dataclass
class DamageReport:
    """Complete damage analysis report for all structures."""

    ligament_assessments: dict[str, LigamentAssessment] = field(default_factory=dict)
    effusion_volume_ml: float = 0.0
    bone_edema_regions: dict[str, float] = field(default_factory=dict)  # bone -> edema fraction
    summary: str = ""


# ---------------------------------------------------------------------------
# Protocol-like duck types for segmentation containers
# ---------------------------------------------------------------------------

class LigamentSegmentation:
    """Expected interface for ligament segmentation results."""

    masks: dict[str, np.ndarray]  # ligament_name -> 3D binary mask
    volume_data: "VolumeData"


class BoneSegmentation:
    """Expected interface for bone segmentation results."""

    bone_masks: dict[str, np.ndarray]
    joint_center: tuple[float, float, float]
    volume_data: "VolumeData"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_reference_signal(
    volume: np.ndarray,
    bone_masks: dict[str, np.ndarray],
) -> float:
    """Estimate reference muscle-tissue signal from a band around the bones.

    The reference region is defined as a dilated envelope around the combined
    bone masks minus the bone masks themselves, restricted to voxels that are
    above the noise floor.  The median signal within this band approximates
    normal muscle tissue.

    Parameters
    ----------
    volume : np.ndarray
        3-D signal intensity array (float32, shape [slices, rows, cols]).
    bone_masks : dict[str, np.ndarray]
        Mapping of bone name to 3-D binary masks.

    Returns
    -------
    float
        Median signal intensity of the reference tissue band.
    """
    combined_bone = np.zeros(volume.shape, dtype=bool)
    for mask in bone_masks.values():
        combined_bone |= mask.astype(bool)

    # Dilate bones to create a surrounding band.
    struct = ndimage.generate_binary_structure(3, 1)
    dilated = ndimage.binary_dilation(combined_bone, structure=struct, iterations=5)
    band = dilated & ~combined_bone

    # Exclude background / air (below 5th percentile of the full volume).
    noise_floor = float(np.percentile(volume, 5))
    band &= volume > noise_floor

    band_values = volume[band]
    if band_values.size == 0:
        # Fallback: median of the entire non-zero volume.
        nonzero = volume[volume > noise_floor]
        return float(np.median(nonzero)) if nonzero.size > 0 else 1.0

    return float(np.median(band_values))


def assess_ligament(
    name: str,
    mask: np.ndarray,
    volume_data: "VolumeData",
    reference_signal: float,
) -> LigamentAssessment:
    """Assess damage for a single ligament.

    Parameters
    ----------
    name : str
        Ligament name (e.g. ``"UCL"``).
    mask : np.ndarray
        3-D binary mask of the ligament region.
    volume_data : VolumeData
        The MRI volume (ideally fat-saturated PD or T2 sequence).
    reference_signal : float
        Reference muscle-tissue signal from :func:`estimate_reference_signal`.

    Returns
    -------
    LigamentAssessment
    """
    volume = volume_data.volume

    lig_values = volume[mask.astype(bool)]
    if lig_values.size == 0:
        return LigamentAssessment(
            name=name,
            grade=DamageGrade.NORMAL,
            mean_signal=0.0,
            max_signal=0.0,
            signal_ratio=0.0,
            continuity_score=1.0,
            description=f"{name}: no voxels in mask; unable to assess.",
        )

    mean_signal = float(np.mean(lig_values))
    max_signal = float(np.max(lig_values))

    safe_ref = reference_signal if reference_signal > 0 else 1.0
    signal_ratio = mean_signal / safe_ref

    # --- continuity score via connected-component analysis ---
    continuity_score = _compute_continuity(mask)

    # --- grade assignment ---
    if signal_ratio < 1.5 and continuity_score > 0.7:
        grade = DamageGrade.NORMAL
    elif signal_ratio < 2.5 and continuity_score > 0.5:
        grade = DamageGrade.SPRAIN
    elif signal_ratio < 3.5 or continuity_score > 0.3:
        grade = DamageGrade.PARTIAL_TEAR
    else:
        grade = DamageGrade.COMPLETE_TEAR

    description = _build_description(name, grade, signal_ratio, continuity_score)

    return LigamentAssessment(
        name=name,
        grade=grade,
        mean_signal=mean_signal,
        max_signal=max_signal,
        signal_ratio=signal_ratio,
        continuity_score=continuity_score,
        description=description,
    )


def quantify_effusion(
    volume_data: "VolumeData",
    bone_masks: dict[str, np.ndarray],
) -> float:
    """Estimate joint effusion volume in millilitres.

    On T2-FS / PD-FS volumes, fluid appears very bright.  The function
    thresholds the joint region at the 95th percentile and converts the
    resulting voxel count to a physical volume using the voxel spacing.

    Parameters
    ----------
    volume_data : VolumeData
        A fat-saturated T2 or PD volume.
    bone_masks : dict[str, np.ndarray]
        Bone masks used to approximate the joint region.

    Returns
    -------
    float
        Estimated effusion volume in mL.
    """
    volume = volume_data.volume
    spacing = volume_data.spacing  # (slice, row, col)

    # Approximate joint region: dilate combined bone mask generously.
    combined_bone = np.zeros(volume.shape, dtype=bool)
    for mask in bone_masks.values():
        combined_bone |= mask.astype(bool)

    struct = ndimage.generate_binary_structure(3, 1)
    joint_region = ndimage.binary_dilation(combined_bone, structure=struct, iterations=10)
    # Exclude the bones themselves.
    joint_region &= ~combined_bone

    joint_values = volume[joint_region]
    if joint_values.size == 0:
        return 0.0

    threshold = float(np.percentile(joint_values, 95))
    bright_mask = joint_region & (volume > threshold)

    num_bright = int(np.count_nonzero(bright_mask))
    voxel_vol_mm3 = float(spacing[0] * spacing[1] * spacing[2])
    volume_ml = num_bright * voxel_vol_mm3 / 1000.0  # mm^3 -> mL

    return volume_ml


def detect_bone_edema(
    t2fs_volume: "VolumeData",
    t1_volume: "VolumeData | None",
    bone_masks: dict[str, np.ndarray],
) -> dict[str, float]:
    """Detect bone-marrow edema within each bone mask.

    Edema is identified as regions with high signal on T2-FS (above the
    75th percentile of intra-bone signal) and, when a T1 volume is
    available, low signal on T1 (below the 25th percentile).

    Parameters
    ----------
    t2fs_volume : VolumeData
        Fat-saturated T2 (or PD-FS) volume.
    t1_volume : VolumeData or None
        Optional T1-weighted volume for dual-contrast confirmation.
    bone_masks : dict[str, np.ndarray]
        Bone name to 3-D binary mask mapping.

    Returns
    -------
    dict[str, float]
        Mapping of bone name to the fraction of that bone showing edema
        (0.0 = none, 1.0 = entire bone).
    """
    t2_vol = t2fs_volume.volume
    t1_vol = t1_volume.volume if t1_volume is not None else None

    edema_fractions: dict[str, float] = {}

    for bone_name, mask in bone_masks.items():
        bone_bool = mask.astype(bool)
        bone_voxels = int(np.count_nonzero(bone_bool))
        if bone_voxels == 0:
            edema_fractions[bone_name] = 0.0
            continue

        t2_bone = t2_vol[bone_bool]
        t2_high_thresh = float(np.percentile(t2_bone, 75))
        edema_mask = bone_bool & (t2_vol > t2_high_thresh)

        if t1_vol is not None:
            t1_bone = t1_vol[bone_bool]
            t1_low_thresh = float(np.percentile(t1_bone, 25))
            edema_mask &= t1_vol < t1_low_thresh

        edema_count = int(np.count_nonzero(edema_mask))
        edema_fractions[bone_name] = edema_count / bone_voxels

    return edema_fractions


def run_damage_analysis(
    volumes: dict[str, "VolumeData"],
    ligament_seg: LigamentSegmentation,
    bone_seg: BoneSegmentation,
) -> DamageReport:
    """Run the full damage analysis pipeline.

    Parameters
    ----------
    volumes : dict[str, VolumeData]
        All available MRI volumes, keyed by series ID or description.
    ligament_seg : LigamentSegmentation
        Segmented ligament masks.
    bone_seg : BoneSegmentation
        Segmented bone masks and joint centre.

    Returns
    -------
    DamageReport
    """
    # --- pick the best volumes for analysis ---
    fs_volume = _pick_fat_sat_volume(volumes)
    t1_volume = _pick_t1_volume(volumes)

    analysis_volume = fs_volume if fs_volume is not None else ligament_seg.volume_data

    # --- reference signal (use the bone seg's own volume to avoid shape mismatch) ---
    bone_ref_vol = bone_seg.volume_data
    reference_signal = estimate_reference_signal(
        bone_ref_vol.volume,
        bone_seg.bone_masks,
    )

    # --- resize bone masks to match analysis volume if shapes differ ---
    bone_masks_for_analysis = _resize_masks_if_needed(
        bone_seg.bone_masks, analysis_volume.volume.shape,
    )

    # --- ligament assessments ---
    assessments: dict[str, LigamentAssessment] = {}
    for lig_name, lig_mask in ligament_seg.masks.items():
        # Ligament masks should already match analysis_volume shape
        # (they were segmented on the same or compatible volume)
        if lig_mask.shape != analysis_volume.volume.shape:
            lig_mask = _resize_single_mask(lig_mask, analysis_volume.volume.shape)
        assessments[lig_name] = assess_ligament(
            lig_name, lig_mask, analysis_volume, reference_signal,
        )

    # --- effusion ---
    effusion_ml = quantify_effusion(analysis_volume, bone_masks_for_analysis)

    # --- bone edema ---
    # Resize bone masks to T1 volume if available and shapes differ
    t1_for_edema = t1_volume
    if t1_volume is not None and t1_volume.volume.shape != analysis_volume.volume.shape:
        # Use bone masks resized to T1 shape for edema detection on T1
        bone_masks_for_edema = _resize_masks_if_needed(
            bone_seg.bone_masks, analysis_volume.volume.shape,
        )
        # Skip T1 comparison if shapes are incompatible (different planes)
        t1_for_edema = None
    else:
        bone_masks_for_edema = bone_masks_for_analysis
    edema_regions = detect_bone_edema(
        analysis_volume, t1_for_edema, bone_masks_for_edema,
    )

    # --- summary ---
    summary = _build_report_summary(assessments, effusion_ml, edema_regions)

    return DamageReport(
        ligament_assessments=assessments,
        effusion_volume_ml=effusion_ml,
        bone_edema_regions=edema_regions,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_continuity(mask: np.ndarray) -> float:
    """Score fibre continuity based on connected-component analysis.

    A single large connected component yields a high score (0.8-1.0).
    Many small fragments yield a low score (0-0.4).

    Returns a float in [0, 1].
    """
    binary = mask.astype(bool)
    total_voxels = int(np.count_nonzero(binary))
    if total_voxels == 0:
        return 1.0

    struct = ndimage.generate_binary_structure(3, 2)  # 26-connectivity
    labelled, num_features = ndimage.label(binary, structure=struct)

    if num_features == 0:
        return 1.0

    component_sizes = ndimage.sum(binary, labelled, range(1, num_features + 1))
    largest = float(np.max(component_sizes))

    # Fraction of the mask belonging to the largest component.
    dominance = largest / total_voxels

    # Map dominance to a continuity score:
    #   dominance >= 0.9  ->  score in [0.9, 1.0]
    #   dominance ~0.5    ->  score ~0.5
    #   dominance < 0.2   ->  score < 0.2
    # Additionally penalise high fragment counts.
    fragment_penalty = min(1.0, num_features / 20.0)  # 0 for 1 comp, 1 for >=20
    score = dominance * (1.0 - 0.2 * fragment_penalty)
    return float(np.clip(score, 0.0, 1.0))


_GRADE_LABELS: dict[DamageGrade, str] = {
    DamageGrade.NORMAL: "Normal",
    DamageGrade.SPRAIN: "Low-grade sprain",
    DamageGrade.PARTIAL_TEAR: "Partial tear",
    DamageGrade.COMPLETE_TEAR: "Complete tear",
}


def _build_description(
    name: str,
    grade: DamageGrade,
    signal_ratio: float,
    continuity: float,
) -> str:
    label = _GRADE_LABELS.get(grade, str(grade.name))
    parts = [
        f"{name}: {label} (grade {grade.value}).",
        f"Signal ratio {signal_ratio:.2f}x reference,",
        f"fibre continuity {continuity:.0%}.",
    ]
    if grade == DamageGrade.NORMAL:
        parts.append("Ligament appears intact with normal signal.")
    elif grade == DamageGrade.SPRAIN:
        parts.append("Mild signal increase suggesting oedema without fibre disruption.")
    elif grade == DamageGrade.PARTIAL_TEAR:
        parts.append(
            "Moderate signal abnormality with partial loss of fibre continuity."
        )
    else:
        parts.append(
            "Markedly abnormal signal with significant loss of fibre continuity, "
            "consistent with complete tear."
        )
    return " ".join(parts)


def _resize_single_mask(mask: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resize a 3D binary mask to target_shape using nearest-neighbor zoom."""
    if mask.shape == target_shape:
        return mask
    zoom_factors = tuple(t / s for t, s in zip(target_shape, mask.shape))
    resized = ndimage.zoom(mask.astype(np.float32), zoom_factors, order=0) > 0.5
    return resized.astype(bool)


def _resize_masks_if_needed(
    masks: dict[str, np.ndarray], target_shape: tuple,
) -> dict[str, np.ndarray]:
    """Resize all masks in a dict to target_shape if they don't match."""
    result = {}
    for name, mask in masks.items():
        result[name] = _resize_single_mask(mask, target_shape)
    return result


def _pick_fat_sat_volume(
    volumes: dict[str, "VolumeData"],
) -> "VolumeData | None":
    """Select the best fat-saturated volume for signal analysis.

    Prefers PD-FS, then T2-FS.  Returns ``None`` if no suitable volume
    is found.
    """
    pd_fs: "VolumeData | None" = None
    t2_fs: "VolumeData | None" = None

    for vol in volumes.values():
        info = vol.series_info
        if not info.fat_sat:
            continue
        if info.sequence_type == "PD" and pd_fs is None:
            pd_fs = vol
        elif info.sequence_type == "T2" and t2_fs is None:
            t2_fs = vol

    return pd_fs or t2_fs


def _pick_t1_volume(
    volumes: dict[str, "VolumeData"],
) -> "VolumeData | None":
    """Select a T1-weighted volume (non-fat-sat preferred)."""
    t1_plain: "VolumeData | None" = None
    t1_any: "VolumeData | None" = None

    for vol in volumes.values():
        info = vol.series_info
        if info.sequence_type != "T1":
            continue
        if not info.fat_sat and t1_plain is None:
            t1_plain = vol
        elif t1_any is None:
            t1_any = vol

    return t1_plain or t1_any


def _build_report_summary(
    assessments: dict[str, LigamentAssessment],
    effusion_ml: float,
    edema_regions: dict[str, float],
) -> str:
    """Generate a multi-line human-readable summary of findings."""
    lines: list[str] = ["=== MRI Damage Analysis Summary ===", ""]

    # Ligaments
    if assessments:
        lines.append("Ligament findings:")
        for name, a in assessments.items():
            lines.append(f"  - {a.description}")
        lines.append("")

    # Effusion
    if effusion_ml > 0.1:
        lines.append(f"Joint effusion: {effusion_ml:.1f} mL estimated.")
    else:
        lines.append("Joint effusion: minimal / none detected.")
    lines.append("")

    # Bone edema
    edema_present = {k: v for k, v in edema_regions.items() if v > 0.05}
    if edema_present:
        lines.append("Bone-marrow oedema:")
        for bone, frac in edema_present.items():
            lines.append(f"  - {bone}: {frac:.0%} of bone volume affected.")
    else:
        lines.append("Bone-marrow oedema: none significant detected.")

    # Overall impression
    lines.append("")
    worst_grade = max(
        (a.grade for a in assessments.values()),
        default=DamageGrade.NORMAL,
    )
    if worst_grade == DamageGrade.NORMAL and effusion_ml < 0.5 and not edema_present:
        lines.append("Overall impression: No significant abnormality identified.")
    elif worst_grade <= DamageGrade.SPRAIN:
        lines.append("Overall impression: Mild abnormality; clinical correlation advised.")
    elif worst_grade == DamageGrade.PARTIAL_TEAR:
        lines.append(
            "Overall impression: Partial ligament tear identified; "
            "orthopaedic evaluation recommended."
        )
    else:
        lines.append(
            "Overall impression: Complete ligament tear identified; "
            "urgent orthopaedic consultation recommended."
        )

    return "\n".join(lines)
