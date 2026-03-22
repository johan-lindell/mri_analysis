"""Segment elbow ligaments using MedSAM with bounding-box prompts derived from bone landmarks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from .bone_segmentation import BoneSegmentation
from .volume_builder import VolumeData

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MEDSAM_MODEL_ID = "flaviagiammarino/medsam-vit-base"

#: Target ligament structures and their anatomical context.
LIGAMENT_REGIONS: dict[str, dict] = {
    "UCL": {
        "description": "Ulnar collateral ligament",
        "side": "medial",
        "best_plane": "coronal",
        "best_sequence": "PD",
        "best_fat_sat": True,
        "box_size_mm": (30.0, 30.0),
    },
    "LUCL": {
        "description": "Lateral ulnar collateral ligament",
        "side": "lateral",
        "best_plane": "coronal",
        "best_sequence": "PD",
        "best_fat_sat": True,
        "box_size_mm": (30.0, 30.0),
    },
    "annular_ligament": {
        "description": "Annular ligament around radial head",
        "side": "lateral",
        "best_plane": "axial",
        "best_sequence": None,
        "best_fat_sat": False,
        "box_size_mm": (25.0, 25.0),
    },
    "joint_capsule": {
        "description": "Anterior/posterior joint capsule",
        "side": "anterior",
        "best_plane": "sagittal",
        "best_sequence": "PD",
        "best_fat_sat": True,
        "box_size_mm": (35.0, 35.0),
    },
}

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class LigamentSegmentation:
    """Results of ligament segmentation."""

    masks: dict[str, np.ndarray] = field(default_factory=dict)
    """Ligament name -> 3-D binary mask (bool), same shape as volume."""

    bounding_boxes: dict[str, list[tuple[int, int, int, int]]] = field(
        default_factory=dict,
    )
    """Ligament name -> per-slice bounding boxes [(x1, y1, x2, y2), ...]."""

    volume_data: VolumeData | None = None


# ---------------------------------------------------------------------------
# Bounding-box generation
# ---------------------------------------------------------------------------


def _mm_to_pixels(mm: float, pixel_spacing: float) -> int:
    """Convert a distance in millimetres to whole pixels."""
    return max(1, int(round(mm / pixel_spacing)))


def generate_bounding_boxes(
    bone_seg: BoneSegmentation,
    volume_data: VolumeData,
) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """Derive per-slice bounding boxes for each ligament region.

    Parameters
    ----------
    bone_seg:
        Bone segmentation results containing joint_center, medial_side, and
        lateral_side landmarks.
    volume_data:
        The MRI volume (used for its shape and spacing).

    Returns
    -------
    dict mapping ligament name to a list of
    ``(slice_idx, x1, y1, x2, y2)`` tuples.  Only slices within
    approximately 5 slices of the joint centre are included.
    """
    n_slices, n_rows, n_cols = volume_data.volume.shape
    # spacing: (slice_spacing, pixel_spacing_y, pixel_spacing_x)
    pixel_spacing_y = volume_data.spacing[1]
    pixel_spacing_x = volume_data.spacing[2]

    joint_center = np.asarray(bone_seg.joint_center, dtype=float)  # (s, y, x)
    medial = np.asarray(bone_seg.medial_side, dtype=float)          # (y, x) or (s, y, x)
    lateral = np.asarray(bone_seg.lateral_side, dtype=float)

    center_slice = int(round(joint_center[0]))
    center_y = joint_center[1]
    center_x = joint_center[2]

    # Medial/lateral may be 2-D (y, x) or 3-D (s, y, x).
    medial_y = float(medial[-2])
    medial_x = float(medial[-1])
    lateral_y = float(lateral[-2])
    lateral_x = float(lateral[-1])

    # Slice range: joint centre +/- 5 slices, clamped to volume bounds.
    slice_margin = 5
    s_lo = max(0, center_slice - slice_margin)
    s_hi = min(n_slices - 1, center_slice + slice_margin)

    def _clamp_box(
        cx: float,
        cy: float,
        half_w_px: int,
        half_h_px: int,
    ) -> tuple[int, int, int, int]:
        x1 = max(0, int(round(cx)) - half_w_px)
        y1 = max(0, int(round(cy)) - half_h_px)
        x2 = min(n_cols - 1, int(round(cx)) + half_w_px)
        y2 = min(n_rows - 1, int(round(cy)) + half_h_px)
        return (x1, y1, x2, y2)

    all_boxes: dict[str, list[tuple[int, int, int, int, int]]] = {}

    for lig_name, region in LIGAMENT_REGIONS.items():
        box_w_mm, box_h_mm = region["box_size_mm"]
        half_w = _mm_to_pixels(box_w_mm / 2.0, pixel_spacing_x)
        half_h = _mm_to_pixels(box_h_mm / 2.0, pixel_spacing_y)

        boxes: list[tuple[int, int, int, int, int]] = []

        if region["side"] == "medial":
            # Centre on medial landmark.
            for s in range(s_lo, s_hi + 1):
                x1, y1, x2, y2 = _clamp_box(medial_x, medial_y, half_w, half_h)
                boxes.append((s, x1, y1, x2, y2))

        elif region["side"] == "lateral":
            # Centre on lateral landmark (annular also uses lateral/radial head).
            for s in range(s_lo, s_hi + 1):
                x1, y1, x2, y2 = _clamp_box(lateral_x, lateral_y, half_w, half_h)
                boxes.append((s, x1, y1, x2, y2))

        elif region["side"] == "anterior":
            # Joint capsule: anterior region centred between the bones.
            for s in range(s_lo, s_hi + 1):
                x1, y1, x2, y2 = _clamp_box(center_x, center_y, half_w, half_h)
                boxes.append((s, x1, y1, x2, y2))

        all_boxes[lig_name] = boxes
        logger.info(
            "Generated %d bounding boxes for %s (slices %d-%d)",
            len(boxes),
            lig_name,
            s_lo,
            s_hi,
        )

    return all_boxes


# ---------------------------------------------------------------------------
# MedSAM inference
# ---------------------------------------------------------------------------


def _get_device() -> torch.device:
    """Select the best available torch device (MPS preferred on Apple Silicon)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _normalize_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    """Window/level a single float32 slice to uint8 [0, 255]."""
    lo = float(np.percentile(slice_2d, 1))
    hi = float(np.percentile(slice_2d, 99))
    if hi - lo < 1e-6:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    arr = np.clip((slice_2d - lo) / (hi - lo), 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def run_medsam_segmentation(
    volume_data: VolumeData,
    bounding_boxes: dict[str, list[tuple[int, int, int, int, int]]],
    output_dir: Path,
) -> dict[str, np.ndarray]:
    """Run MedSAM inference for each ligament using bounding-box prompts.

    Parameters
    ----------
    volume_data:
        The source MRI volume.
    bounding_boxes:
        Output of :func:`generate_bounding_boxes`.
    output_dir:
        Directory used for model cache and intermediate files.

    Returns
    -------
    dict mapping ligament name to a 3-D boolean mask with the same shape
    as ``volume_data.volume``.
    """
    device = _get_device()
    logger.info("Loading MedSAM model on %s ...", device)

    output_dir.mkdir(parents=True, exist_ok=True)

    processor = SamProcessor.from_pretrained(MEDSAM_MODEL_ID)
    model = SamModel.from_pretrained(MEDSAM_MODEL_ID).to(device)
    model.eval()

    n_slices, n_rows, n_cols = volume_data.volume.shape
    masks_out: dict[str, np.ndarray] = {}

    for lig_name, boxes in bounding_boxes.items():
        logger.info("Segmenting %s (%d slices) ...", lig_name, len(boxes))
        mask_3d = np.zeros((n_slices, n_rows, n_cols), dtype=bool)

        for slice_idx, x1, y1, x2, y2 in boxes:
            slice_2d = volume_data.volume[slice_idx]
            slice_uint8 = _normalize_to_uint8(slice_2d)

            # MedSAM expects a 3-channel RGB image.
            rgb = np.stack([slice_uint8, slice_uint8, slice_uint8], axis=-1)
            pil_image = Image.fromarray(rgb, mode="RGB")

            # Bounding box in [x1, y1, x2, y2] format, nested for batch dim.
            input_boxes = [[[x1, y1, x2, y2]]]

            inputs = processor(
                images=pil_image,
                input_boxes=input_boxes,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(torch.float32).to(device) if v.dtype == torch.float64 else v.to(device)
                for k, v in inputs.items()
            }

            with torch.no_grad():
                outputs = model(**inputs)

            # Decode masks back to original image resolution.
            pred_masks = processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                original_sizes=inputs.get(
                    "original_sizes",
                    torch.tensor([[n_rows, n_cols]]),
                ).cpu(),
                reshaped_input_sizes=inputs.get(
                    "reshaped_input_sizes",
                    torch.tensor([[1024, 1024]]),
                ).cpu(),
            )

            # pred_masks is a list (batch) of tensors [1, n_masks, H, W].
            # Take the first batch element, first prompt, highest-score mask.
            mask_tensor = pred_masks[0]  # [1, n_masks, H, W]
            if mask_tensor.ndim == 4:
                mask_tensor = mask_tensor[0]  # [n_masks, H, W]

            # Use the mask with the highest IoU score (last dim of iou_scores).
            iou_scores = outputs.iou_scores.cpu()  # [1, 1, n_masks]
            best_idx = int(iou_scores[0, 0].argmax())
            best_mask = mask_tensor[best_idx].numpy().astype(bool)

            # Resize if mask dimensions differ from the slice shape.
            if best_mask.shape != (n_rows, n_cols):
                from PIL import Image as _PILImage

                mask_pil = _PILImage.fromarray(best_mask.astype(np.uint8) * 255)
                mask_pil = mask_pil.resize((n_cols, n_rows), resample=_PILImage.NEAREST)
                best_mask = np.array(mask_pil) > 127

            mask_3d[slice_idx] = best_mask

        masks_out[lig_name] = mask_3d
        logger.info("Finished %s: %d foreground voxels", lig_name, int(mask_3d.sum()))

    return masks_out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_ligament_segmentation(
    volume_data: VolumeData,
    bone_seg: BoneSegmentation,
    output_dir: Path,
) -> LigamentSegmentation:
    """End-to-end ligament segmentation pipeline.

    1. Generate per-slice bounding boxes from bone landmarks.
    2. Run MedSAM inference on each region.
    3. Package results into a :class:`LigamentSegmentation`.

    Parameters
    ----------
    volume_data:
        The source MRI volume.
    bone_seg:
        Bone segmentation results (landmarks required).
    output_dir:
        Working directory for model cache / intermediates.

    Returns
    -------
    LigamentSegmentation
    """
    logger.info("Starting ligament segmentation pipeline")

    boxes = generate_bounding_boxes(bone_seg, volume_data)
    masks = run_medsam_segmentation(volume_data, boxes, output_dir)

    # Convert the 5-tuple box lists to per-slice 4-tuple for the dataclass.
    per_slice_boxes: dict[str, list[tuple[int, int, int, int]]] = {}
    for lig_name, box_list in boxes.items():
        per_slice_boxes[lig_name] = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in box_list]

    result = LigamentSegmentation(
        masks=masks,
        bounding_boxes=per_slice_boxes,
        volume_data=volume_data,
    )

    logger.info(
        "Ligament segmentation complete: %s",
        {name: int(m.sum()) for name, m in masks.items()},
    )
    return result
