"""Main orchestrator for the MRI analysis pipeline.

Runs the complete elbow MRI analysis end-to-end: DICOM loading, volume
construction, visualisation, bone and ligament segmentation, damage
analysis, pathology classification, and report generation.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from .volume_builder import VolumeData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_volume(
    volumes: dict[str, VolumeData],
    sequence_type: str | None = None,
    fat_sat: bool | None = None,
    plane: str | None = None,
) -> VolumeData | None:
    """Return the first volume matching the given criteria, or *None*."""
    for vol in volumes.values():
        info = vol.series_info
        if sequence_type is not None and info.sequence_type != sequence_type:
            continue
        if fat_sat is not None and info.fat_sat != fat_sat:
            continue
        if plane is not None and info.plane != plane:
            continue
        return vol
    return None


def _step_banner(step_num: str, name: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  Step {step_num} – {name}")
    print(f"{'=' * 60}")


def _elapsed(t0: float) -> str:
    return f"{time.time() - t0:.1f}s"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: str, output_dir: str) -> Path | None:
    """Execute the full MRI analysis pipeline.

    Parameters
    ----------
    data_dir:
        Path to the directory containing DICOM files.
    output_dir:
        Path to the directory where all outputs will be written.

    Returns
    -------
    Path | None
        Path to the generated HTML report, or *None* if report generation
        failed.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pipeline_t0 = time.time()

    # Shared state populated by each step.
    series_map: dict[str, Any] = {}
    volumes: dict[str, VolumeData] = {}
    image_paths: dict[str, Path] = {}
    bone_seg = None
    lig_seg = None
    damage_report = None
    classification_results = None
    medgemma_results = None
    report_path: Path | None = None

    # ------------------------------------------------------------------
    # Step 1 – DICOM Loading
    # ------------------------------------------------------------------
    _step_banner("1/9", "DICOM Loading")
    t0 = time.time()
    try:
        from .dicom_loader import load_all_series

        series_map = load_all_series(data_dir)
        print(f"  Loaded {len(series_map)} series in {_elapsed(t0)}")
        for sid, info in series_map.items():
            fs_label = "FS" if info.fat_sat else "no-FS"
            print(f"    {sid}: {info.description} "
                  f"({info.sequence_type}, {fs_label}, {info.plane}, "
                  f"{info.num_slices} slices)")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    if not series_map:
        print("\nNo DICOM series found – aborting pipeline.")
        return None

    # ------------------------------------------------------------------
    # Step 2 – Volume Building
    # ------------------------------------------------------------------
    _step_banner("2/9", "Volume Building")
    t0 = time.time()
    try:
        from .dicom_loader import load_series_slices
        from .volume_builder import build_volume

        for sid, info in series_map.items():
            slices = load_series_slices(info)
            vol = build_volume(info, slices)
            fs_suffix = "FS" if info.fat_sat else "no-FS"
            key = f"{info.sequence_type}-{fs_suffix} {info.plane}"
            volumes[key] = vol
            print(f"    Built volume: {key}  shape={vol.volume.shape}")
        print(f"  Built {len(volumes)} volumes in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    if not volumes:
        print("\nNo volumes built – aborting pipeline.")
        return None

    # ------------------------------------------------------------------
    # Step 3 – Visualization
    # ------------------------------------------------------------------
    _step_banner("3/9", "Visualization")
    t0 = time.time()
    try:
        from .visualizer import (
            export_key_slices,
            plot_orthogonal_slices,
            plot_series_montage,
        )

        vis_dir = output_path / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)

        # Orthogonal overview
        ortho_path = vis_dir / "orthogonal_overview.png"
        plot_orthogonal_slices(volumes, ortho_path)
        image_paths["orthogonal_overview"] = ortho_path
        print(f"    Saved orthogonal overview -> {ortho_path}")

        # Per-volume montage
        for key, vol in volumes.items():
            safe_key = key.replace(" ", "_").replace("/", "-")
            montage_path = vis_dir / f"montage_{safe_key}.png"
            plot_series_montage(vol, montage_path)
            image_paths[f"montage_{key}"] = montage_path
            print(f"    Saved montage -> {montage_path.name}")

        # Export key slices for fat-sat volumes
        for key, vol in volumes.items():
            if vol.series_info.fat_sat:
                safe_key = key.replace(" ", "_").replace("/", "-")
                slice_dir = vis_dir / f"key_slices_{safe_key}"
                saved = export_key_slices(vol, slice_dir)
                image_paths[f"key_slices_{key}"] = slice_dir
                print(f"    Exported {len(saved)} key slices for {key}")

        print(f"  Visualization complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 4 – Bone Segmentation
    # ------------------------------------------------------------------
    _step_banner("4/9", "Bone Segmentation")
    t0 = time.time()
    try:
        from .bone_segmentation import run_bone_segmentation
        from .visualizer import plot_overlay

        # Prefer axial T1, fall back to any T1, then any volume.
        t1_volume = (
            _find_volume(volumes, sequence_type="T1", plane="axial")
            or _find_volume(volumes, sequence_type="T1")
            or next(iter(volumes.values()))
        )

        bone_seg = run_bone_segmentation(t1_volume, output_path / "bone_seg")
        print(f"  Segmented bones: {list(bone_seg.bone_masks.keys())}")

        # Overlay visualizations
        vis_dir = output_path / "visualizations"
        for bone_name, mask in bone_seg.bone_masks.items():
            overlay_path = vis_dir / f"bone_overlay_{bone_name}.png"
            plot_overlay(t1_volume, mask, overlay_path, title=f"Bone: {bone_name}")
            image_paths[f"bone_overlay_{bone_name}"] = overlay_path
            print(f"    Saved overlay -> {overlay_path.name}")

        print(f"  Bone segmentation complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 5 – Ligament Segmentation
    # ------------------------------------------------------------------
    _step_banner("5/9", "Ligament Segmentation")
    t0 = time.time()
    try:
        from .ligament_segmentation import run_ligament_segmentation
        from .visualizer import plot_overlay

        if bone_seg is None:
            raise RuntimeError("Bone segmentation unavailable – cannot segment ligaments.")

        # Prefer PD-FS coronal for UCL/LUCL visualization.
        pdfs_volume = (
            _find_volume(volumes, sequence_type="PD", fat_sat=True, plane="coronal")
            or _find_volume(volumes, sequence_type="PD", fat_sat=True)
            or _find_volume(volumes, sequence_type="PD")
            or next(iter(volumes.values()))
        )

        lig_seg = run_ligament_segmentation(
            pdfs_volume, bone_seg, output_path / "lig_seg",
        )
        print(f"  Segmented ligaments: {list(lig_seg.masks.keys())}")

        # Overlay visualizations
        vis_dir = output_path / "visualizations"
        for lig_name, mask in lig_seg.masks.items():
            overlay_path = vis_dir / f"ligament_overlay_{lig_name}.png"
            plot_overlay(pdfs_volume, mask, overlay_path, title=f"Ligament: {lig_name}")
            image_paths[f"ligament_overlay_{lig_name}"] = overlay_path
            print(f"    Saved overlay -> {overlay_path.name}")

        print(f"  Ligament segmentation complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 6 – Damage Analysis
    # ------------------------------------------------------------------
    _step_banner("6/9", "Damage Analysis")
    t0 = time.time()
    try:
        from .damage_analysis import run_damage_analysis

        if lig_seg is None or bone_seg is None:
            raise RuntimeError(
                "Ligament and/or bone segmentation unavailable – "
                "cannot run damage analysis."
            )

        damage_report = run_damage_analysis(volumes, lig_seg, bone_seg)
        print(f"  Summary: {damage_report.summary[:120]}...")
        print(f"  Damage analysis complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 7 – BiomedCLIP Classification
    # ------------------------------------------------------------------
    _step_banner("7/9", "BiomedCLIP Classification")
    t0 = time.time()
    try:
        from .pathology_classifier import run_pathology_classification

        classification_results = run_pathology_classification(
            volumes, output_path / "classification",
        )
        print(f"  Classified {len(classification_results)} slices")
        print(f"  Classification complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 8 – MedGemma VQA Analysis
    # ------------------------------------------------------------------
    _step_banner("8/9", "MedGemma VQA Analysis")
    t0 = time.time()
    try:
        from .medgemma_analyzer import run_medgemma_analysis

        medgemma_results = run_medgemma_analysis(
            volumes, output_path / "medgemma",
        )
        if medgemma_results:
            print(f"  Analysed {len(medgemma_results)} slice/question pairs")
        else:
            print("  MedGemma skipped (no results)")
        print(f"  MedGemma step complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Step 9 – Report Generation
    # ------------------------------------------------------------------
    _step_banner("9/9", "Report Generation")
    t0 = time.time()
    try:
        from .report_generator import generate_report

        report_path = generate_report(
            output_dir=output_path,
            series_map=series_map,
            volumes=volumes,
            bone_seg=bone_seg,
            ligament_seg=lig_seg,
            damage_report=damage_report,
            classification_results=classification_results,
            image_paths=image_paths,
            medgemma_results=medgemma_results,
        )
        print(f"  Report saved to {report_path}")
        print(f"  Report generation complete in {_elapsed(t0)}")
    except Exception:
        print(f"  FAILED ({_elapsed(t0)})")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    total = time.time() - pipeline_t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline finished in {total:.1f}s")
    print(f"{'=' * 60}")

    return report_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Command-line entry point for the MRI analysis pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the elbow MRI analysis pipeline end-to-end.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="extract/exam/M1ZI2CVT",
        help="Path to the directory containing DICOM files (default: extract/exam/M1ZI2CVT)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Path to the output directory (default: output)",
    )

    args = parser.parse_args()

    report = run_pipeline(args.data_dir, args.output_dir)
    if report is None:
        print("\nPipeline completed with errors – no report was generated.")
        sys.exit(1)
    else:
        print(f"\nDone. Report: {report}")


if __name__ == "__main__":
    main()
