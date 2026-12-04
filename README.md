# Sonar-Camera Multimodal Annotator

Lightweight, cross-platform (macOS / Windows / Linux) local web tool for side-by-side annotation of paired optical camera images and `.npz` sonar point clouds.

## Features
- **Strictly Read-Only Source Datasets**: Never writes into your raw dataset directory. All annotation sessions and COCO exports are stored in an isolated `workspace/` folder (or a custom export directory).
- **Zero Hardcoded Paths**: Enter or browse any local dataset folder directly in the web UI.
- **Live `.npz` Sonar Renderer**: Range-gated point-cloud rendering (`Z Min` near-field cut, `Z Max` back-wall cut, point radius, Gaussian smoothing, colormaps, `1280×720` UMOD-matched canvas) with zero text or grid overlays.
- **Fast Side-by-Side Annotation**: Draw, move, and resize bounding boxes on both optical (`vis`) and sonar panes, copy boxes from the previous frame (`C`), switch classes (`1-9`), navigate frames (`A`/`D`), undo (`Ctrl/Cmd+Z`), and auto-save continuously.
- **Standard COCO JSON Export**: Exports `images/vis/`, `images/sonar/`, `annotations_vis.json`, `annotations_sonar.json`, `paired_index.json`, `render_config.json`, and a downloadable `.zip` archive.

## Quick Start

Requires Python 3 with only `numpy` and `Pillow` (no Node.js, no Flask/FastAPI):

```bash
pip install -r requirements.txt
python3 app.py
```

Open `http://127.0.0.1:8765` in your browser.

### Optional CLI Flags
```bash
# Share over LAN so teammates or tablets can annotate via browser
python3 app.py --host 0.0.0.0 --port 8765

# Use a custom isolated workspace directory
python3 app.py --workspace /path/to/isolated_workspace
```

## Supported Raw Dataset Layouts
1. **Per-frame subdirectories**: e.g. `0001/optical_*.png` + `sonar_*.npz` (+ optional `env_*.json`)
2. **Paired directories**: `vis/` (or `optical/`) + `sonar/` with matching filename stems
