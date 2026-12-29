# AIE3-1 Sonar-Camera Multimodal Annotation Tool

Lightweight, zero-build, cross-platform (macOS / Windows / Linux) local web application for side-by-side bounding-box annotation of paired **optical camera images** and **`.npz` sonar point clouds**, with standard **COCO JSON** export.

Designed for both human annotators and downstream AI/coding agents to run, automate, or integrate with zero configuration.

---

## Role in the AIE3-1 Workflow

- **Why `.npz` re-rendering is built in:** The rig's quick Inferno `.png` previews use a `0.90` intensity threshold (appearing mostly yellow) and include 2.0 m tank-wall reflections, creating a domain gap with UMOD-pretrained detectors. Re-rendering directly from raw `.npz` point clouds into a UMOD-like colormap with radial gating (`[z_min, z_max]`) bridges this gap while keeping raw datasets strictly read-only.
- **Sequential cross-modal annotation:** Because high-frequency sonar (`40°` bearing, narrower elevation) has a smaller field of view than the optical camera, not every optical object appears in sonar. Stepping backward/forward (`A`/`D` or `←`/`→`) across consecutive 10 s frames lets annotators compare target motion in optical imagery with point-cloud cluster shifts in sonar to match objects reliably.
- **Planned future work:** Once cross-modal camera–sonar calibration is completed, integrating the calibration matrix will allow annotating an object in one modality to automatically suggest the corresponding box in the other (also verifying calibration accuracy for fusion-model positional embeddings), alongside optional environmental difficulty tagging from turbidity/light metadata.

---

## Example Annotated Outputs

Below are three representative examples annotated with this tool across two perception-tank scenes (stored in [`examples/`](examples/)). In each 2×2 panel, the **top row** shows the unannotated paired inputs (optical camera left, re-rendered `.npz` sonar right) and the **bottom row** shows the exported manual annotations (`anchor` in amber, `net` in green, `fish` in blue). Because the high-frequency sonar has a narrower field of view than the camera, only targets captured by the sonar scan are labeled on the right.

| Scene 1 — Frame `0036` (Optical: 8 boxes · Sonar: 2 boxes) |
|---|
| ![Annotated example 1_0036](examples/1_0036.png) |

| Scene 1 — Frame `0047` (Optical: 7 boxes · Sonar: 3 boxes) |
|---|
| ![Annotated example 1_0047](examples/1_0047.png) |

| Scene 2 — Frame `0162` (Optical: 8 boxes · Sonar: 4 boxes) |
|---|
| ![Annotated example 2_0162](examples/2_0162.png) |

---

## 1. Repository Layout

```text
AIE3-1-Annotation-Tool/
├── app.py              # Single-file backend (Python stdlib ThreadingHTTPServer + numpy + Pillow)
├── static/
│   └── index.html      # Self-contained offline SPA frontend (HTML5 Canvas, zero CDN/npm deps)
├── examples/           # Sample 2x2 raw-vs-annotated comparison outputs (1_0036, 1_0047, 2_0162)
├── requirements.txt    # Minimal dependencies: numpy, Pillow
├── .gitignore          # Excludes workspace/ sessions and exports from git
└── workspace/          # Auto-created isolated storage (never touches raw datasets)
    ├── sessions/       # Per-dataset annotation progress JSONs
    └── exports/        # Exported COCO datasets + ZIP archives
```

---

## 2. Quick Start (CLI)

Requirements: Python 3.9+ with `numpy` and `Pillow` only (no Node.js, no Flask/FastAPI).

```bash
pip install -r requirements.txt
python3 app.py
```

Default URL: `http://127.0.0.1:8765`

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address. Use `0.0.0.0` to expose over LAN (prints `LAN URL`). |
| `--port` | `8765` | HTTP server port. |
| `--workspace` | `./workspace` | Isolated directory for session JSONs and default COCO exports. |

Examples:
```bash
# Share on local Wi-Fi / LAN for teammates or tablets
python3 app.py --host 0.0.0.0 --port 8765

# Store sessions and exports in a custom isolated folder
python3 app.py --workspace /path/to/isolated_workspace
```

---

## 3. Supported Raw Dataset Formats (Strictly Read-Only)

No dataset paths are hardcoded. Users/agents load any local folder via the top bar or `POST /api/load`.
The raw dataset folder is **never modified**; `/api/export` and `/api/mkdir` explicitly reject writing inside the loaded raw dataset path.

### Layout A — Per-Frame Subdirectories (default)
```text
<dataset_root>/
├── 0001/
│   ├── optical_*.png    # Or any non-sonar image (.png/.jpg/.jpeg/.bmp/.webp)
│   ├── sonar_*.npz      # Point cloud array (N, 4): [x_elev, y_horiz, z_range, intensity]
│   └── env_*.json       # Optional metadata (turbidity.ntu, lux.illuminance, temperature)
├── 0002/
│   └── ...
```

### Layout B — Paired Modality Directories
```text
<dataset_root>/
├── vis/                 # Or optical/ | camera/ | images/
│   ├── 0001.png
│   └── ...
└── sonar/               # Or sonar_npz/ | npz/
    ├── 0001.npz         # Matched by filename stem
    └── ...
```

### `.npz` Sonar Array Convention
- Reads key `arr_0` (or the first array in the archive).
- Expected 2D shape `(N, 4)` float array: `[x_elev, y_horiz, z_range, intensity]`.
  - `+y_horiz` maps to the right of the rendered image (toggleable via `flip_x: true`).
  - Radial range `r = hypot(y_horiz, z_range)` is gated to `[z_min, z_max]` to strip near-field ringdown and tank back-wall echoes.
  - Surviving intensities (even thresholded `[0.90, 1.00]`) are percentile-stretched, splatted (`point_radius`), Gaussian-smoothed (`blur_radius`), and mapped to RGB (`umod_blue`, `inferno`, `viridis`, or `gray`) with no gridlines or text overlays.
- Fallback: if a plain 2D grayscale image is stored in `.npz`, it is normalized and resized directly.

---

## 4. Exported COCO Dataset Schema

Triggering export (UI **Export COCO** button or `POST /api/export`) outputs either an unzipped folder (`export_package: "folder"`, default) **or** a standalone `.zip` archive (`export_package: "zip"`) inside the chosen isolated export directory (never both):

```text
<export_dir>/<dataset_name>_coco_<YYYYMMDD_HHMMSS>/
├── images/
│   ├── vis/<frame_id>.png       # Optical images (1280x720 default, original, or custom WxH)
│   └── sonar/<frame_id>.png     # Re-rendered clean sonar images (1280x720 or fan_fit)
├── annotations_vis.json         # Standard COCO JSON for optical camera
├── annotations_sonar.json       # Standard COCO JSON for sonar
├── paired_index.json            # Cross-modal pair alignment + env telemetry (ntu, lux, temp)
└── render_config.json           # Exact rendering & crop parameters for reproducibility
```

### COCO Alignment Guarantees (for Training Pipelines)
- `images[i].id` (`1..N`) and `images[i].frame_id` are **identical across `annotations_vis.json` and `annotations_sonar.json`** for every paired frame.
- `annotations[k].bbox` uses standard COCO absolute pixel coordinates `[x_min, y_min, width, height]` matching the exported image dimensions.
- `categories` defaults to:
  - `1`: `anchor`
  - `2`: `net`
  - `3`: `fish`
  (Editable dynamically in the UI or via `POST /api/update_classes`.)

---

## 5. HTTP API Reference (For Agents & Automation)

All JSON endpoints return `application/json`. Session boxes are stored in **normalized coordinates** `[0.0, 1.0]`:
`{"category_id": 1, "x": 0.2, "y": 0.1, "w": 0.15, "h": 0.4}`.

| Method | Endpoint | Purpose / Payload |
|---|---|---|
| `GET` | `/api/state` | Current loaded dataset summary, classes, render config, and frame list. |
| `GET` | `/api/browse?path=<dir>` | List subdirectories under `<dir>`, plus `home`, `desktop`, and `parent` paths. |
| `POST` | `/api/load` | Load a raw dataset (read-only): `{"dataset_path": "/abs/path/to/dataset"}`. |
| `GET` | `/api/image/optical?frame_id=<id>` | Rendered optical preview JPEG. |
| `GET` | `/api/image/sonar?frame_id=<id>` | Rendered clean `.npz` sonar PNG using current `render_config`. |
| `POST` | `/api/save_frame` | Save normalized boxes for one frame: `{"frame_id": "0001", "vis": [...], "sonar": [...]}`. |
| `POST` | `/api/update_classes` | Replace class list: `{"classes": [{"id": 1, "name": "anchor", "color": "#f59e0b"}, ...]}`. |
| `POST` | `/api/update_render_config` | Patch any keys in `DEFAULT_RENDER_CONFIG` (e.g. `z_min`, `z_max`, `blur_radius`, `colormap`, `canvas_mode`, `flip_x`, `crop_top_pct`, `export_optical_mode`, `export_custom_width`, `export_custom_height`). |
| `POST` | `/api/mkdir` | Create an export subfolder outside the raw dataset: `{"parent": "/abs/dir", "name": "new_folder"}`. |
| `POST` | `/api/export` | Export COCO dataset (folder or zip): `{"export_dir": "/abs/export_root", "only_annotated": false, "export_package": "folder"|"zip", "export_optical_mode": "1280x720"|"original"|"custom", "export_custom_width": 1920, "export_custom_height": 1080}`. |
| `GET` | `/api/download/<zip_name>?dir=<export_root>` | Download the exported `.zip` archive. |

### Default `render_config` Keys
```json
{
  "z_min": 0.45,
  "z_max": 1.78,
  "max_range": 2.0,
  "fov_half_deg": 24.0,
  "point_radius": 2,
  "blur_radius": 1.6,
  "gamma": 0.85,
  "colormap": "umod_blue",
  "canvas_mode": "1280x720",
  "flip_x": false,
  "crop_top_pct": 0.0,
  "crop_bottom_pct": 0.0,
  "export_optical_mode": "1280x720",
  "export_custom_width": 1920,
  "export_custom_height": 1080
}
```

---

## 6. Direct Python Import (Headless Rendering / Export)

Other scripts or agents can reuse the rendering and dataset-discovery functions directly without running the web server:

```python
from pathlib import Path
import app

frames = app.discover_dataset(Path("/path/to/raw_dataset"))
sonar_img = app.render_sonar_npz(frames[0]["sonar_npz_path"], app.DEFAULT_RENDER_CONFIG)
sonar_img.save("clean_sonar_0001.png")
```

---

## 7. Web UI Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `9` | Select active class (or re-label currently selected box) |
| `A` / `←` | Previous frame |
| `D` / `→` | Next frame |
| `C` | Copy all boxes from previous frame into current frame |
| `Del` / `Backspace` | Delete selected box |
| `Ctrl+Z` / `Cmd+Z` | Undo last box edit on current frame |
| `H` | Toggle bounding-box text labels |

---

## 8. Authorship & AI Disclosure

- **[@yenkunyuan-hue](https://github.com/yenkunyuan-hue)** — Project Lead, Requirements & Dataset Design
- **Antigravity (Google DeepMind)** — AI Coding Assistant (Backend, `.npz` Renderer, Dual-Pane Web UI & Documentation)

> **AI Disclosure:** As stated in the AIE3-1 project report (Preface & Section 7.2.1), this annotation tool (including its Python backend, `.npz` renderer, HTML5 Canvas frontend, and this `README.md`) was developed via AI-assisted vibe coding as a practical auxiliary utility to validate the project's data collection and annotation workflow; it is not claimed as core engineering workload of the project.

---

## 9. Related Project Repositories

- **Hardware Rig & ROS 2 Drivers:** [AIE3-1-Driver-File](https://github.com/yenkunyuan-hue/AIE3-1-Driver-File) — drives the underwater hardware rig (camera, sonar, environmental sensors, linear actuator, and lighting) to record synchronized multimodal datasets.
- **Prepared Object Detection System:** [AIE3-1-Fusion-Model](https://github.com/yenkunyuan-hue/AIE3-1-Fusion-Model) — multimodal underwater visual detection system prepared for running feature-level fusion (dual Faster R-CNN) and degradation-aware decision-level weighting.

