"""MedGemma Visual Question Answering for elbow MRI slices.

Uses Google's MedGemma-4B-IT model to generate free-text descriptions of
findings in individual MRI slices.  This provides richer, more interpretable
output than BiomedCLIP's zero-shot label probabilities.

**Caveat:** MRI is not in MedGemma's primary training distribution (chest
X-ray, derm, histo, ophtho, CT).  Results are approximate.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .volume_builder import VolumeData

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MedGemmaResult:
    """Single VQA result for one slice + one question."""

    slice_idx: int
    series_description: str
    question: str
    response: str


# ---------------------------------------------------------------------------
# Default questions
# ---------------------------------------------------------------------------

DEFAULT_QUESTIONS: list[str] = [
    "Describe any abnormalities visible in this elbow MRI slice.",
    "Is there evidence of ligament injury, joint effusion, or bone marrow edema?",
]

SYSTEM_PROMPT = (
    "You are an expert musculoskeletal radiologist analyzing an elbow MRI."
)

MODEL_ID = "google/medgemma-4b-it"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_medgemma() -> Any | None:
    """Load the MedGemma pipeline.

    Returns the ``transformers`` pipeline object, or *None* if the model
    cannot be loaded (missing HF_TOKEN, license not accepted, etc.).
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("  [MedGemma] HF_TOKEN not set – skipping MedGemma analysis.")
        return None

    try:
        import torch
        from transformers import pipeline as hf_pipeline

        pipe = hf_pipeline(
            "image-text-to-text",
            model=MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        return pipe
    except Exception as exc:  # noqa: BLE001
        print(f"  [MedGemma] Could not load model: {exc}")
        return None


# ---------------------------------------------------------------------------
# Single-slice analysis
# ---------------------------------------------------------------------------

def _slice_to_rgb(slice_2d: np.ndarray) -> Image.Image:
    """Normalize a 2-D MRI slice to uint8 and convert to an RGB PIL Image."""
    arr = slice_2d.astype(np.float64)
    lo, hi = arr.min(), arr.max()
    if hi - lo > 0:
        arr = (arr - lo) / (hi - lo) * 255.0
    arr = arr.astype(np.uint8)
    # Grayscale -> RGB (MedGemma expects 3-channel input)
    return Image.fromarray(arr).convert("RGB")


def analyze_slice(
    slice_2d: np.ndarray,
    pipe: Any,
    series_description: str,
    slice_idx: int,
    questions: list[str] | None = None,
) -> list[MedGemmaResult]:
    """Run MedGemma VQA on a single 2-D MRI slice.

    Parameters
    ----------
    slice_2d:
        2-D numpy array (single MRI slice).
    pipe:
        The ``transformers`` image-text-to-text pipeline.
    series_description:
        Human-readable name for the series this slice belongs to.
    slice_idx:
        Index of the slice within its volume.
    questions:
        List of questions to ask.  Defaults to :data:`DEFAULT_QUESTIONS`.

    Returns
    -------
    list[MedGemmaResult]
        One result per question.
    """
    if questions is None:
        questions = DEFAULT_QUESTIONS

    image = _slice_to_rgb(slice_2d)
    results: list[MedGemmaResult] = []

    for question in questions:
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            },
        ]

        output = pipe(messages, max_new_tokens=1000, max_length=None)
        # The pipeline returns a list; extract the generated text.
        response_text = output[0]["generated_text"][-1]["content"]

        results.append(
            MedGemmaResult(
                slice_idx=slice_idx,
                series_description=series_description,
                question=question,
                response=response_text,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Full-volume analysis
# ---------------------------------------------------------------------------

def _pick_slice_indices(num_slices: int, count: int) -> list[int]:
    """Return *count* evenly-spaced slice indices centred on the middle."""
    if num_slices <= count:
        return list(range(num_slices))
    mid = num_slices // 2
    half = count // 2
    start = mid - half
    return [start + i * (num_slices - 2 * start) // (count - 1) for i in range(count)]


def run_medgemma_analysis(
    volumes: dict[str, "VolumeData"],
    output_dir: Path,
    num_slices_per_series: int = 3,
) -> list[MedGemmaResult]:
    """Run MedGemma VQA across all series volumes.

    Parameters
    ----------
    volumes:
        Mapping of series key to :class:`VolumeData`.
    output_dir:
        Directory where the JSON results file will be written.
    num_slices_per_series:
        Number of evenly-spaced slices to analyse per series.

    Returns
    -------
    list[MedGemmaResult]
        All VQA results.
    """
    pipe = load_medgemma()
    if pipe is None:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[MedGemmaResult] = []

    for series_key, vol in volumes.items():
        volume_arr = vol.volume
        n_slices = volume_arr.shape[0]
        indices = _pick_slice_indices(n_slices, num_slices_per_series)

        for idx in indices:
            slice_2d = volume_arr[idx]
            results = analyze_slice(
                slice_2d,
                pipe,
                series_description=series_key,
                slice_idx=idx,
            )
            all_results.extend(results)
            for r in results:
                print(f"    [{series_key} slice {idx}] Q: {r.question[:50]}...")
                print(f"      A: {r.response[:80]}...")

    # Persist to JSON
    json_path = output_dir / "medgemma_results.json"
    json_path.write_text(
        json.dumps([asdict(r) for r in all_results], indent=2),
        encoding="utf-8",
    )
    print(f"  Saved MedGemma results to {json_path}")

    return all_results
