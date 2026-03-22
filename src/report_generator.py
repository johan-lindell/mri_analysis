"""Generate a self-contained HTML report aggregating all MRI analysis findings."""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from jinja2 import Template

if TYPE_CHECKING:
    from .bone_segmentation import BoneSegmentation
    from .damage_analysis import DamageReport
    from .dicom_loader import SeriesInfo
    from .ligament_segmentation import LigamentSegmentation
    from .medgemma_analyzer import MedGemmaResult
    from .pathology_classifier import ClassificationResult
    from .volume_builder import VolumeData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_image(image_path: Path) -> str:
    """Read a PNG/JPEG file and return a base64-encoded data URI string."""
    suffix = image_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


_GRADE_COLORS: dict[int, str] = {
    0: "#2e7d32",   # NORMAL  -> green
    1: "#f9a825",   # SPRAIN  -> yellow
    2: "#ef6c00",   # PARTIAL_TEAR -> orange
    3: "#c62828",   # COMPLETE_TEAR -> red
}


def _grade_color(grade_value: int) -> str:
    """Return a CSS colour string for a damage-grade integer value."""
    return _GRADE_COLORS.get(grade_value, "#333333")


def _effusion_interpretation(volume_ml: float) -> str:
    """Return a plain-English interpretation of joint effusion volume."""
    if volume_ml < 0.5:
        return "Minimal / physiological"
    if volume_ml < 2.0:
        return "Small effusion"
    if volume_ml < 5.0:
        return "Moderate effusion"
    return "Large effusion"


# ---------------------------------------------------------------------------
# Jinja2 HTML template (embedded string)
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = Template("""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MRI Analysis Report</title>
<style>
  /* --- Reset & Base --- */
  *, *::before, *::after { box-sizing: border-box; }
  body {
    font-family: "Georgia", "Times New Roman", serif;
    color: #222;
    background: #fff;
    margin: 0;
    padding: 20px 40px;
    line-height: 1.5;
    max-width: 1100px;
    margin-left: auto;
    margin-right: auto;
  }
  h1 { font-size: 1.6em; border-bottom: 2px solid #333; padding-bottom: 6px; }
  h2 { font-size: 1.25em; color: #444; margin-top: 1.8em; border-bottom: 1px solid #bbb; padding-bottom: 4px; }
  h3 { font-size: 1.05em; color: #555; margin-top: 1.2em; }

  /* --- Disclaimer banner --- */
  .disclaimer {
    background: #fff3cd;
    border: 1px solid #ffc107;
    border-radius: 4px;
    padding: 12px 16px;
    margin-bottom: 24px;
    font-weight: bold;
    text-align: center;
    color: #856404;
  }

  /* --- Tables --- */
  table {
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0 18px 0;
    font-size: 0.92em;
  }
  th, td {
    border: 1px solid #999;
    padding: 6px 10px;
    text-align: left;
    vertical-align: top;
  }
  th { background: #f0f0f0; font-weight: bold; }
  tr:nth-child(even) { background: #fafafa; }

  /* --- Images --- */
  .image-gallery { display: flex; flex-wrap: wrap; gap: 12px; margin: 10px 0; }
  .image-gallery img { max-width: 480px; height: auto; border: 1px solid #ccc; border-radius: 3px; }

  /* --- Grade badge --- */
  .grade-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    color: #fff;
    font-weight: bold;
    font-size: 0.88em;
  }

  /* --- MedGemma VQA card --- */
  .vqa-card {
    background: #f9f9fb;
    border: 1px solid #ddd;
    border-radius: 4px;
    padding: 12px 16px;
    margin: 8px 0;
  }
  .vqa-card .vqa-meta {
    font-size: 0.85em;
    color: #666;
    margin-bottom: 4px;
  }
  .vqa-card .vqa-question {
    font-weight: bold;
    margin-bottom: 4px;
  }
  .vqa-card .vqa-response {
    border-left: 3px solid #7b1fa2;
    padding-left: 12px;
    margin-top: 4px;
    white-space: pre-wrap;
    font-size: 0.93em;
  }

  /* --- Summary block --- */
  .summary-block {
    background: #f7f7f7;
    border-left: 4px solid #555;
    padding: 14px 18px;
    white-space: pre-wrap;
    font-family: "Georgia", serif;
    font-size: 0.95em;
    margin: 10px 0;
  }

  /* --- Footer --- */
  .footer {
    margin-top: 40px;
    padding-top: 12px;
    border-top: 1px solid #ccc;
    font-size: 0.85em;
    color: #888;
    text-align: center;
  }
</style>
</head>
<body>

<!-- ============================================================ -->
<!-- Header & Disclaimer                                          -->
<!-- ============================================================ -->
<h1>MRI Analysis Report</h1>
<div class="disclaimer">
  EDUCATIONAL / EXPLORATORY ANALYSIS &mdash; NOT A CLINICAL DIAGNOSIS.<br>
  Results must be reviewed by a qualified radiologist.
</div>

<!-- ============================================================ -->
<!-- Study Information                                             -->
<!-- ============================================================ -->
<h2>Study Information</h2>
<table>
  <tr><th>Field</th><th>Value</th></tr>
  <tr><td>Patient</td><td>Anonymised</td></tr>
  <tr><td>Scanner</td><td>Siemens 1.5&thinsp;T</td></tr>
  <tr><td>Report Generated</td><td>{{ report_date }}</td></tr>
  <tr><td>Location</td><td>Research / Educational Setting</td></tr>
</table>

<!-- ============================================================ -->
<!-- Series Summary                                                -->
<!-- ============================================================ -->
<h2>Series Summary</h2>
{% if series_rows %}
<table>
  <tr>
    <th>Series</th>
    <th>Description</th>
    <th>Sequence</th>
    <th>Plane</th>
    <th>Dimensions</th>
    <th>Slices</th>
    <th>Pixel Spacing&nbsp;(mm)</th>
  </tr>
  {% for s in series_rows %}
  <tr>
    <td>{{ s.id }}</td>
    <td>{{ s.description }}</td>
    <td>{{ s.sequence }}{% if s.fat_sat %} (FS){% endif %}</td>
    <td>{{ s.plane }}</td>
    <td>{{ s.rows }}&times;{{ s.cols }}</td>
    <td>{{ s.num_slices }}</td>
    <td>{{ s.pixel_spacing }}</td>
  </tr>
  {% endfor %}
</table>
{% else %}
<p><em>No series information available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Visualizations                                                -->
<!-- ============================================================ -->
{% if image_sections %}
<h2>Visualizations</h2>
{% for section_name, images in image_sections.items() %}
<h3>{{ section_name }}</h3>
<div class="image-gallery">
  {% for img_uri in images %}
  <img src="{{ img_uri }}" alt="{{ section_name }}">
  {% endfor %}
</div>
{% endfor %}
{% endif %}

<!-- ============================================================ -->
<!-- Bone Segmentation                                             -->
<!-- ============================================================ -->
<h2>Bone Segmentation</h2>
{% if bone_names %}
<p>Detected bones: <strong>{{ bone_names | join(', ') }}</strong></p>
{% if bone_images %}
<div class="image-gallery">
  {% for img_uri in bone_images %}
  <img src="{{ img_uri }}" alt="Bone segmentation overlay">
  {% endfor %}
</div>
{% endif %}
{% else %}
<p><em>No bone segmentation results available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Ligament Assessment                                           -->
<!-- ============================================================ -->
<h2>Ligament Assessment</h2>
{% if ligament_rows %}
<table>
  <tr>
    <th>Ligament</th>
    <th>Grade</th>
    <th>Mean Signal</th>
    <th>Max Signal</th>
    <th>Signal Ratio</th>
    <th>Continuity</th>
    <th>Description</th>
  </tr>
  {% for lig in ligament_rows %}
  <tr>
    <td>{{ lig.name }}</td>
    <td><span class="grade-badge" style="background:{{ lig.color }}">{{ lig.grade_label }}</span></td>
    <td>{{ lig.mean_signal }}</td>
    <td>{{ lig.max_signal }}</td>
    <td>{{ lig.signal_ratio }}</td>
    <td>{{ lig.continuity }}</td>
    <td>{{ lig.description }}</td>
  </tr>
  {% endfor %}
</table>
{% else %}
<p><em>No ligament assessment results available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Joint Effusion                                                -->
<!-- ============================================================ -->
<h2>Joint Effusion</h2>
{% if effusion is not none %}
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Estimated Volume</td><td>{{ effusion.volume_ml }}&nbsp;mL</td></tr>
  <tr><td>Interpretation</td><td>{{ effusion.interpretation }}</td></tr>
</table>
{% else %}
<p><em>No effusion data available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Bone Edema                                                    -->
<!-- ============================================================ -->
<h2>Bone Edema</h2>
{% if edema_rows %}
<table>
  <tr><th>Bone</th><th>Edema Fraction</th></tr>
  {% for e in edema_rows %}
  <tr>
    <td>{{ e.bone }}</td>
    <td>{{ e.fraction }}</td>
  </tr>
  {% endfor %}
</table>
{% else %}
<p><em>No bone edema data available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- BiomedCLIP Classification                                     -->
<!-- ============================================================ -->
<h2>BiomedCLIP Classification Results</h2>
{% if classification_rows %}
<table>
  <tr>
    <th>Slice</th>
    <th>Series</th>
    <th>Top Label</th>
    <th>Score</th>
    <th>All Scores</th>
  </tr>
  {% for c in classification_rows %}
  <tr>
    <td>{{ c.slice_idx }}</td>
    <td>{{ c.series }}</td>
    <td>{{ c.top_label }}</td>
    <td>{{ c.top_score }}</td>
    <td>{{ c.all_scores }}</td>
  </tr>
  {% endfor %}
</table>
{% else %}
<p><em>No classification results available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- MedGemma VQA Analysis                                         -->
<!-- ============================================================ -->
<h2>MedGemma VQA Analysis</h2>
{% if medgemma_rows %}
<p>Free-text visual question answering using <strong>MedGemma-4B-IT</strong>.
<em>Note: MRI is not in MedGemma&rsquo;s primary training data &mdash;
results are approximate.</em></p>
{% for r in medgemma_rows %}
<div class="vqa-card">
  <div class="vqa-meta">{{ r.series }} &mdash; Slice {{ r.slice_idx }}</div>
  <div class="vqa-question">Q: {{ r.question }}</div>
  <div class="vqa-response">{{ r.response }}</div>
</div>
{% endfor %}
{% else %}
<p><em>No MedGemma VQA results available (HF_TOKEN not set or model not accessible).</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Summary / Conclusions                                         -->
<!-- ============================================================ -->
<h2>Summary &amp; Conclusions</h2>
{% if summary_text %}
<div class="summary-block">{{ summary_text }}</div>
{% else %}
<p><em>No summary available.</em></p>
{% endif %}

<!-- ============================================================ -->
<!-- Footer disclaimer                                             -->
<!-- ============================================================ -->
<div class="footer">
  <strong>DISCLAIMER:</strong> This report was generated by an automated,
  educational/exploratory analysis pipeline. It is <em>not</em> a clinical
  diagnosis and must not be used for patient care. All findings must be
  reviewed and confirmed by a qualified radiologist.<br>
  Generated on {{ report_date }}.
</div>

</body>
</html>
""")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_report(
    output_dir: Path,
    series_map: dict[str, "SeriesInfo"],
    volumes: dict[str, "VolumeData"],
    bone_seg: "BoneSegmentation | None",
    ligament_seg: "LigamentSegmentation | None",
    damage_report: "DamageReport | None",
    classification_results: list["ClassificationResult"] | None,
    image_paths: dict[str, "Path | list[Path]"],
    medgemma_results: list["MedGemmaResult"] | None = None,
) -> Path:
    """Generate a self-contained HTML report of MRI analysis findings.

    Parameters
    ----------
    output_dir : Path
        Directory where the HTML file will be written.
    series_map : dict[str, SeriesInfo]
        Mapping of series ID to :class:`SeriesInfo`.
    volumes : dict[str, VolumeData]
        Mapping of series ID to :class:`VolumeData`.
    bone_seg : BoneSegmentation or None
        Bone segmentation results.
    ligament_seg : LigamentSegmentation or None
        Ligament segmentation results.
    damage_report : DamageReport or None
        Ligament / effusion / edema damage analysis.
    classification_results : list[ClassificationResult]
        Slice-level BiomedCLIP classification results.
    image_paths : dict[str, list[Path]]
        Mapping of section names (e.g. ``"Bone Overlays"``) to lists of
        image file paths.  Paths should be relative to *output_dir* or
        absolute; the images will be embedded as base64 data URIs.

    Returns
    -------
    Path
        Absolute path to the generated HTML report.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Series rows ----
    series_rows: list[dict] = []
    for sid, info in series_map.items():
        series_rows.append({
            "id": sid,
            "description": info.description,
            "sequence": info.sequence_type,
            "fat_sat": info.fat_sat,
            "plane": info.plane,
            "rows": info.rows,
            "cols": info.cols,
            "num_slices": info.num_slices,
            "pixel_spacing": f"{info.pixel_spacing[0]:.2f} x {info.pixel_spacing[1]:.2f}",
        })

    # ---- Embedded image sections ----
    image_sections: dict[str, list[str]] = {}
    for section_name, paths_or_path in image_paths.items():
        # Normalize to list
        if isinstance(paths_or_path, (list, tuple)):
            path_list = list(paths_or_path)
        else:
            path_list = [paths_or_path]
        encoded: list[str] = []
        for p in path_list:
            p = Path(p)
            # If it's a directory, collect all images inside
            if p.is_dir():
                for img_file in sorted(p.glob("*.png")):
                    encoded.append(_encode_image(img_file))
            else:
                resolved = p if p.is_absolute() else output_dir / p
                if resolved.exists():
                    encoded.append(_encode_image(resolved))
        if encoded:
            image_sections[section_name] = encoded

    # ---- Bone segmentation ----
    bone_names: list[str] = []
    if bone_seg is not None:
        bone_names = sorted(bone_seg.bone_masks.keys())

    bone_images: list[str] = image_sections.pop("Bone Overlays", [])

    # ---- Ligament assessment rows ----
    ligament_rows: list[dict] = []
    if damage_report is not None:
        for _name, assessment in damage_report.ligament_assessments.items():
            ligament_rows.append({
                "name": assessment.name,
                "grade_label": assessment.grade.name.replace("_", " ").title(),
                "color": _grade_color(assessment.grade.value),
                "mean_signal": f"{assessment.mean_signal:.1f}",
                "max_signal": f"{assessment.max_signal:.1f}",
                "signal_ratio": f"{assessment.signal_ratio:.2f}",
                "continuity": f"{assessment.continuity_score:.0%}",
                "description": assessment.description,
            })

    # ---- Effusion ----
    effusion = None
    if damage_report is not None:
        effusion = {
            "volume_ml": f"{damage_report.effusion_volume_ml:.2f}",
            "interpretation": _effusion_interpretation(damage_report.effusion_volume_ml),
        }

    # ---- Bone edema rows ----
    edema_rows: list[dict] = []
    if damage_report is not None:
        for bone_name, fraction in damage_report.bone_edema_regions.items():
            edema_rows.append({
                "bone": bone_name,
                "fraction": f"{fraction:.1%}",
            })

    # ---- Classification rows ----
    classification_rows: list[dict] = []
    for cr in (classification_results or []):
        scores_str = ", ".join(
            f"{label}: {score:.3f}" for label, score in sorted(
                cr.scores.items(), key=lambda kv: kv[1], reverse=True,
            )
        )
        classification_rows.append({
            "slice_idx": cr.slice_idx,
            "series": cr.series_description,
            "top_label": cr.top_label,
            "top_score": f"{cr.top_score:.3f}",
            "all_scores": scores_str,
        })

    # ---- MedGemma VQA rows ----
    medgemma_rows: list[dict] = []
    for r in (medgemma_results or []):
        medgemma_rows.append({
            "slice_idx": r.slice_idx,
            "series": r.series_description,
            "question": r.question,
            "response": r.response,
        })

    # ---- Summary ----
    summary_text = damage_report.summary if damage_report is not None else ""

    # ---- Render ----
    html = _HTML_TEMPLATE.render(
        report_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        series_rows=series_rows,
        image_sections=image_sections,
        bone_names=bone_names,
        bone_images=bone_images,
        ligament_rows=ligament_rows,
        effusion=effusion,
        edema_rows=edema_rows,
        classification_rows=classification_rows,
        medgemma_rows=medgemma_rows,
        summary_text=summary_text,
    )

    report_path = output_dir / "mri_analysis_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path
