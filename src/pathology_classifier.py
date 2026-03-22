"""Zero-shot classification of MRI slices against pathology labels using BiomedCLIP."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import open_clip
from PIL import Image


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Result of classifying a single MRI slice."""

    slice_idx: int
    series_description: str
    scores: dict[str, float]
    top_label: str
    top_score: float


# ---------------------------------------------------------------------------
# Default pathology labels for zero-shot classification
# ---------------------------------------------------------------------------

PATHOLOGY_LABELS: list[str] = [
    "normal elbow joint",
    "ligament tear",
    "ligament sprain",
    "joint effusion",
    "bone marrow edema",
    "fracture",
    "soft tissue swelling",
    "intact ligament",
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

_MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def load_biomedclip() -> tuple[Any, Any, Any]:
    """Load BiomedCLIP model, tokenizer, and preprocessing transform.

    Returns:
        (model, tokenizer, preprocess) with the model moved to MPS if
        available, otherwise CPU, and set to eval mode.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(_MODEL_NAME)
    tokenizer = open_clip.get_tokenizer(_MODEL_NAME)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    return model, tokenizer, preprocess


# ---------------------------------------------------------------------------
# Single-slice classification
# ---------------------------------------------------------------------------

def classify_slice(
    slice_2d: np.ndarray,
    model: Any,
    tokenizer: Any,
    preprocess: Any,
    labels: list[str] | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    """Classify a single 2-D MRI slice against a set of text labels.

    Args:
        slice_2d: 2-D numpy array (float or int) representing one MRI slice.
        model: BiomedCLIP model (already on *device*).
        tokenizer: Corresponding tokenizer.
        preprocess: Image preprocessing transform from open_clip.
        labels: Text labels for zero-shot classification.  Falls back to
            ``PATHOLOGY_LABELS`` when *None*.
        device: Torch device string the model lives on.

    Returns:
        Dictionary mapping each label to its softmax probability.
    """
    if labels is None:
        labels = PATHOLOGY_LABELS

    # --- Convert numpy slice to PIL RGB image (0-255 uint8) ----------------
    arr = slice_2d.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi - lo > 0:
        arr = (arr - lo) / (hi - lo) * 255.0
    else:
        arr = np.zeros_like(arr)
    arr = arr.astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="L").convert("RGB")

    # --- Preprocess image --------------------------------------------------
    image_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    # --- Tokenize labels ---------------------------------------------------
    text_tokens = tokenizer(labels).to(device)

    # --- Extract features and compute similarities -------------------------
    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)

        # Normalise so dot product == cosine similarity
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Cosine similarity -> softmax probabilities
        similarities = (image_features @ text_features.T).squeeze(0)
        probabilities = torch.softmax(similarities, dim=0).cpu().numpy()

    return {label: float(prob) for label, prob in zip(labels, probabilities)}


# ---------------------------------------------------------------------------
# Batch classification across volumes
# ---------------------------------------------------------------------------

def run_pathology_classification(
    volumes: dict[str, Any],
    output_dir: Path,
    num_slices_per_series: int = 3,
) -> list[ClassificationResult]:
    """Classify evenly-spaced slices from every volume with BiomedCLIP.

    Args:
        volumes: Mapping of series UID (or key) to a *VolumeData* object
            that exposes ``.volume`` (3-D ndarray) and
            ``.series_info.description``.
        output_dir: Directory where the JSON results file will be written.
        num_slices_per_series: How many slices to sample per volume
            (evenly spaced around the middle).

    Returns:
        List of :class:`ClassificationResult` instances, one per classified
        slice.
    """
    model, tokenizer, preprocess = load_biomedclip()
    device = next(model.parameters()).device
    device_str = str(device)

    results: list[ClassificationResult] = []

    for _uid, vol in volumes.items():
        volume_arr = vol.volume  # shape: (slices, rows, cols)
        description = vol.series_info.description
        n_slices = volume_arr.shape[0]

        # Pick evenly spaced slice indices centred around the middle
        if n_slices <= num_slices_per_series:
            indices = list(range(n_slices))
        else:
            mid = n_slices // 2
            half_span = (num_slices_per_series - 1) / 2
            indices = [
                int(round(mid - half_span + i * (2 * half_span) / max(num_slices_per_series - 1, 1)))
                for i in range(num_slices_per_series)
            ]
            # Clamp to valid range
            indices = [max(0, min(n_slices - 1, idx)) for idx in indices]

        for idx in indices:
            slice_2d = volume_arr[idx]
            scores = classify_slice(
                slice_2d,
                model,
                tokenizer,
                preprocess,
                device=device_str,
            )
            top_label = max(scores, key=scores.get)
            top_score = scores[top_label]

            results.append(
                ClassificationResult(
                    slice_idx=idx,
                    series_description=description,
                    scores=scores,
                    top_label=top_label,
                    top_score=top_score,
                )
            )

    # --- Persist results to JSON -------------------------------------------
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "pathology_classification.json"
    with open(results_path, "w") as fh:
        json.dump([asdict(r) for r in results], fh, indent=2)

    return results
