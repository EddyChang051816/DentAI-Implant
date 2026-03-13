# 🦷 DentAI Implant

**[繁體中文](README.zh-TW.md) | English**

> AI-powered dental implant analysis system — integrating YOLOv8 segmentation, implant brand classification, bone loss quantification, thread detection, and implant pathway evaluation on periapical radiographs.

---

## Overview

DentAI Implant is a modular computer vision toolkit for dental implant analysis on periapical (PA) radiographs. It combines multiple deep learning models and classical image processing algorithms into a unified desktop application, designed to assist dental professionals with:

- **Implant Pathway Evaluation** — Determines the optimal implant insertion angle by analyzing the gap between adjacent teeth using YOLOv8 instance segmentation and ellipse-fitted minor-axis bisection.
- **Bone Loss Analysis** — Detects implant borders via gradient-based edge detection, extracts the implant body region through Otsu binarization, and localizes the alveolar bone crest (ALC) using a hierarchical two-stage K-Means algorithm.
- **Brand Identification** — Classifies implant brand (3i / ITI / Xive) and treatment stage (emerged / healing cap / prosthesis) using an EfficientNet-B3 backbone, with automatic material lookup.
- **Thread Detection** — Analyzes implant screw threads via rotation normalization, column-wise projection, and autocorrelation-based pitch estimation.
- **Binary Mask Processing** — Cleans segmentation outputs by keeping the largest connected component and filling internal holes.

## Project Structure

```
DentAI-Implant/
├── analysis/                    # Core analysis modules
│   ├── implant_analysis.py      # Main pipeline: segmentation → border detection → thread analysis → ALC
│   ├── implant_tech.py          # Implant pathway evaluation (ellipse-based angle bisection)
│   ├── brand_analysis.py        # Brand classification (EfficientNet-B3 + YOLOv8 detection)
│   ├── find_threads.py          # Thread/screw detection via projection peaks
│   ├── find_bl_final_v1.py      # Bone loss analysis with edge & thread overlay on original image
│   ├── bi_closed_open.py        # Binary mask cleanup (largest component + hole filling)
│   └── kmeans_lr_helper.py      # Two-stage K-Means for left/right ALC localization
│
├── gui/                         # GUI modules
│   ├── utils.py                 # PyQt5 GUI logic (button handlers, analysis dispatch, drawing tools)
│   └── mergegui.py              # Tkinter-based GUI (legacy / standalone version)
│
├── scripts/
│   └── v6_standalone.py         # Standalone analysis script with step-by-step intermediate outputs
│
├── docs/images/                 # Documentation assets
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Module Descriptions

### `analysis/implant_analysis.py`
The primary analysis pipeline callable from the GUI. Given a PA image path, it runs YOLOv8-seg to detect all implants, extracts axis-aligned crops via perspective transform, performs border detection (gradient inward-band scanning + continuity enforcement + morphological closing), generates a binary implant body, runs thread analysis, and computes ALC lowest points via K-Means. All results are drawn back onto the original image coordinate space.

### `analysis/implant_tech.py`
Evaluates the optimal implant insertion pathway. Uses YOLOv8 instance segmentation to detect tooth-like objects, fits ellipses to their masks, and calculates the bisected minor-axis direction between adjacent teeth with a sufficient gap. The resulting path line represents the recommended insertion angle.

### `analysis/brand_analysis.py`
Identifies implant brand and treatment stage. Uses a three-model architecture: (1) YOLOv8 detection to locate implant ROIs, (2) EfficientNet-B3 classification for brand × stage (9-class), and (3) YOLOv8-seg for carrier mask overlay visualization.

### `analysis/find_threads.py`
Detects implant screw threads from a binary mask. Rotates the implant to horizontal orientation, splits into upper/lower halves, computes column-wise white pixel projections, estimates thread pitch via autocorrelation, and identifies peak positions. Includes post-processing for gap-based peak merging/splitting.

### `analysis/bi_closed_open.py`
Binary mask cleanup utility. Takes a rough binary segmentation and produces a clean single-component filled mask through three steps: thresholding, largest connected component extraction, and flood-fill-based internal hole filling.

### `analysis/kmeans_lr_helper.py`
Hierarchical two-stage K-Means for ALC (Alveolar Bone Crest) localization. Operates on narrow left/right bands of the implant mask in a rotated crop. First K-Means separates implant from background pixels by intensity; second K-Means on the smaller group isolates the darkest cluster (representing the bone crest boundary). The lowest point in this cluster maps back to the original image as the ALC position.

### `gui/utils.py`
PyQt5-based GUI logic layer. Implements patient folder loading (PA images, JSON info, visit records), analysis mode dispatch (pathway / bone loss / brand), result caching, drawing tools (DrawableImageArea with freehand annotation), notes saving, CSV export, and error reporting.

### `gui/mergegui.py`
Legacy Tkinter-based GUI. Provides a simpler two-panel interface (original image + result) with implant pathway analysis. Maintained for backward compatibility.

## Prerequisites

- Python 3.9+
- CUDA-capable GPU recommended for YOLOv8 inference
- Pre-trained model weights (not included in this repository):
  - YOLOv8-seg model for implant/tooth segmentation (`.pt`)
  - YOLOv8 detection model for brand ROI detection (`.pt`)
  - YOLOv8-seg model for carrier segmentation (`.pt`)
  - EfficientNet-B3 classification weights (`.pth`)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/DentAI-Implant.git
cd DentAI-Implant
pip install -r requirements.txt
```

## Configuration

Before running, update the model paths in each module to point to your local weight files:

| Module | Variable | Description |
|--------|----------|-------------|
| `analysis/implant_tech.py` | `MODEL_PATH` | YOLOv8-seg for tooth segmentation |
| `analysis/implant_analysis.py` | `model_path` (in `run_implant_analysis`) | YOLOv8-seg for implant segmentation |
| `analysis/brand_analysis.py` | `DET_MODEL_PATH` | YOLOv8 for implant ROI detection |
| `analysis/brand_analysis.py` | `SEG_MODEL_PATH` | YOLOv8-seg for carrier segmentation |
| `analysis/brand_analysis.py` | `CLASS_MODEL_PATH` | EfficientNet-B3 classification weights |

## Usage

### PyQt5 GUI (Primary)

The PyQt5 GUI requires a separate `gui.py` layout file (not included here — `utils.py` provides all the logic). Launch it from your main entry point:

```python
from gui.utils import register_window
# register_window(your_main_window_instance)
```

### Tkinter GUI (Legacy)

```bash
python gui/mergegui.py
```

### Standalone Analysis Script

```bash
python scripts/v6_standalone.py
```
Edit the `model_path` and `image_path` variables at the bottom of the script before running.

## Technical Highlights

- **Gradient Inward-Band Border Detection**: Instead of full-image edge detection, scans only a narrow band inward from the mask boundary for more robust implant edge localization.
- **Continuity Enforcement from Midpoint**: Filters edge points bidirectionally from the vertical midpoint, rejecting jumps exceeding a threshold to produce smooth, continuous borders.
- **Hierarchical Two-Stage K-Means ALC**: First-stage clustering separates foreground/background by intensity; second-stage clustering on the minority group isolates the darkest pixels corresponding to the bone crest.
- **Autocorrelation-Based Thread Pitch Estimation**: Uses signal autocorrelation on column projections to robustly estimate thread spacing, followed by gap-based post-processing for peak refinement.
- **Ellipse Minor-Axis Bisection for Pathway**: Fits ellipses to adjacent tooth masks and computes the angular bisector of their minor axes to determine the optimal insertion direction.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Disclaimer

This software is intended for research and educational purposes only. It is **not** a certified medical device and should **not** be used for clinical diagnosis or treatment planning without proper validation by qualified dental professionals.
