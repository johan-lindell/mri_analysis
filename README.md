# Elbow MRI Analysis Pipeline

> **EDUCATIONAL / EXPLORATORY TOOL — NOT A CLINICAL DIAGNOSTIC**
>
> All results must be reviewed by a qualified radiologist.

Automated pipeline for analysing elbow MRI studies from DICOM files. It performs bone and ligament segmentation, damage assessment, pathology classification, and generates a self-contained HTML report.

## Pipeline Steps

| Step | Name | Description |
|------|------|-------------|
| 1 | DICOM Loading | Parse DICOM files, identify series, sequence types, and imaging planes |
| 2 | Volume Building | Stack slices into 3-D numpy volumes with correct spatial ordering |
| 3 | Visualization | Orthogonal overviews, per-series montages, key-slice exports |
| 4 | Bone Segmentation | Segment humerus, radius, and ulna from T1-weighted volumes |
| 5 | Ligament Segmentation | Segment UCL and LUCL using PD fat-sat volumes and bone landmarks |
| 6 | Damage Analysis | Grade ligament injuries, estimate joint effusion, detect bone edema |
| 7 | BiomedCLIP Classification | Zero-shot pathology classification via BiomedCLIP |
| 8 | MedGemma VQA | Free-text visual question answering with MedGemma-4B-IT (optional) |
| 9 | Report Generation | Produce a self-contained HTML report with all findings |

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- PyTorch-compatible hardware (CPU works; GPU recommended for MedGemma)

## Installation

```bash
# Clone and install
cd mri_analysis
uv pip install -e "."
```

## Usage

```bash
# Run with defaults (expects DICOMs in extract/exam/M1ZI2CVT)
uv run mri-analyze

# Specify input and output directories
uv run mri-analyze --data-dir /path/to/dicoms --output-dir /path/to/output

# Or run as a module
uv run python -m src.pipeline --data-dir /path/to/dicoms --output-dir /path/to/output
```

The pipeline automatically loads environment variables from a `.env` file in the project root.

### MedGemma (Optional)

Step 8 uses Google's [MedGemma-4B-IT](https://huggingface.co/google/medgemma-4b-it), a gated model. To enable it:

1. Accept the license on the model's Hugging Face page.
2. Add your Hugging Face token to `.env`:
   ```
   HF_TOKEN=hf_...
   ```

If `HF_TOKEN` is not set or the model is inaccessible, the step is skipped gracefully and the rest of the pipeline continues normally.

> **Note:** MRI is not in MedGemma's primary training data (chest X-ray, derm, histo, ophtho, CT). Results are approximate but can be more interpretable than BiomedCLIP's label-probability scores.

## Output

The main output is `output/mri_analysis_report.html` — a self-contained HTML file (images embedded as base64) that includes:

- Study and series information
- Visualization galleries
- Bone and ligament segmentation overlays
- Ligament injury grading
- Joint effusion estimates
- Bone edema detection
- BiomedCLIP classification scores
- MedGemma free-text descriptions (when available)
- Summary and conclusions

## Project Structure

```
src/
  pipeline.py              # Main orchestrator
  dicom_loader.py          # DICOM parsing and series identification
  volume_builder.py        # 3-D volume construction
  visualizer.py            # Slice visualizations and overlays
  bone_segmentation.py     # Bone segmentation
  ligament_segmentation.py # Ligament segmentation
  damage_analysis.py       # Injury grading and damage metrics
  pathology_classifier.py  # BiomedCLIP zero-shot classification
  medgemma_analyzer.py     # MedGemma VQA analysis
  report_generator.py      # HTML report generation
```
