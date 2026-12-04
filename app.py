#!/usr/bin/env python3
"""
Sonar-Camera Multimodal Annotator (Local Web App)
- Zero hardcoded dataset paths; raw dataset directory is strictly read-only.
- All annotation sessions & COCO exports live in an isolated workspace folder.
- Renders clean sonar images directly from .npz (range-gated, no walls/grid/text).
- Cross-platform & minimal dependencies: Python 3 stdlib + numpy + Pillow.
"""

import argparse
import hashlib
import io
import json
import os
import re
import socket
import tempfile
import time
import urllib.parse
import zipfile
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_WORKSPACE = BASE_DIR / "workspace"
SESSIONS_DIR = DEFAULT_WORKSPACE / "sessions"
EXPORTS_DIR = DEFAULT_WORKSPACE / "exports"

DEFAULT_CLASSES = [
    {"id": 1, "name": "anchor", "color": "#f59e0b"},
    {"id": 2, "name": "net", "color": "#10b981"},
    {"id": 3, "name": "fish", "color": "#38bdf8"},
]

DEFAULT_RENDER_CONFIG = {
    "z_min": 0.45,
    "z_max": 1.78,
    "max_range": 2.0,
    "fov_half_deg": 24.0,
    "point_radius": 2,
    "blur_radius": 1.6,
    "gamma": 0.85,
    "colormap": "umod_blue",
    "canvas_mode": "1280x720",  # "1280x720" or "fan_fit"
    "flip_x": False,
    "crop_top_pct": 0.0,
    "crop_bottom_pct": 0.0,
    "export_optical_mode": "1280x720",  # "1280x720" | "original" | "custom"
    "export_custom_width": 1920,
    "export_custom_height": 1080,
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Colormaps (pure numpy, no matplotlib/cv2 required)
# ---------------------------------------------------------------------------
def _build_lut(control_points: List[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    xs = np.linspace(0.0, 1.0, 256)
    pts_x = np.array([p[0] for p in control_points], dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        pts_y = np.array([p[1][c] for p in control_points], dtype=np.float32)
        lut[:, c] = np.clip(np.interp(xs, pts_x, pts_y), 0, 255).astype(np.uint8)
    return lut


COLORMAPS = {
    # Deep navy -> UMOD cobalt blue -> bright cyan/cream -> warm yellow peak
    "umod_blue": _build_lut([
        (0.00, (0, 0, 0)),
        (0.12, (8, 16, 60)),
        (0.35, (24, 52, 145)),
        (0.62, (72, 130, 215)),
        (0.84, (190, 218, 240)),
        (1.00, (255, 250, 190)),
    ]),
    "inferno": _build_lut([
        (0.00, (0, 0, 4)),
        (0.20, (50, 10, 94)),
        (0.45, (140, 41, 129)),
        (0.70, (222, 73, 104)),
        (0.88, (254, 159, 109)),
        (1.00, (252, 253, 191)),
    ]),
    "viridis": _build_lut([
        (0.00, (0, 0, 0)),
        (0.15, (68, 1, 84)),
        (0.40, (59, 82, 139)),
        (0.65, (33, 145, 140)),
        (0.85, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ]),
    "gray": _build_lut([
        (0.00, (0, 0, 0)),
        (1.00, (255, 255, 255)),
    ]),
}


# ---------------------------------------------------------------------------
# Dataset Discovery (strictly read-only)
# ---------------------------------------------------------------------------
def natural_key(text: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def discover_dataset(dataset_dir: Path) -> List[Dict[str, Any]]:
    """
    Discover paired optical + sonar (.npz) frames from a raw dataset folder.
    Supports:
      Layout A: Subfolders per sample (e.g., 0001/optical_*.png + sonar_*.npz + optional env_*.json)
      Layout B: Flat subfolders (optical/ or vis/ paired with sonar/ containing .npz)
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {dataset_dir}")

    frames: List[Dict[str, Any]] = []

    # Check Layout A: sample subdirectories
    subdirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")], key=lambda p: natural_key(p.name))
    for sub in subdirs:
        files = list(sub.iterdir())
        opt_files = sorted([f for f in files if f.is_file() and f.suffix.lower() in IMAGE_EXTS and "optical" in f.name.lower()])
        if not opt_files:
            # fallback: any image that isn't sonar
            opt_files = sorted([f for f in files if f.is_file() and f.suffix.lower() in IMAGE_EXTS and "sonar" not in f.name.lower()])
        npz_files = sorted([f for f in files if f.is_file() and f.suffix.lower() == ".npz"])
        env_files = sorted([f for f in files if f.is_file() and f.suffix.lower() == ".json"])

        if opt_files and npz_files:
            frames.append({
                "frame_id": sub.name,
                "optical_path": str(opt_files[0]),
                "sonar_npz_path": str(npz_files[0]),
                "env_path": str(env_files[0]) if env_files else None,
            })

    if frames:
        return frames

    # Check Layout B: vis/optical + sonar directories
    vis_dir = next((dataset_dir / n for n in ("optical", "vis", "camera", "images") if (dataset_dir / n).is_dir()), None)
    son_dir = next((dataset_dir / n for n in ("sonar", "sonar_npz", "npz") if (dataset_dir / n).is_dir()), None)
    if vis_dir and son_dir:
        vis_map = {f.stem: f for f in vis_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS}
        son_map = {f.stem: f for f in son_dir.iterdir() if f.is_file() and f.suffix.lower() == ".npz"}
        common = sorted(set(vis_map.keys()) & set(son_map.keys()), key=natural_key)
        for stem in common:
            frames.append({
                "frame_id": stem,
                "optical_path": str(vis_map[stem]),
                "sonar_npz_path": str(son_map[stem]),
                "env_path": None,
            })

    if not frames:
        raise ValueError(
            "No paired optical images + sonar .npz files found. "
            "Expected sample subfolders (e.g. 0001/optical_*.png + sonar_*.npz) or vis/ + sonar/ folders."
        )

    return frames


def load_env_summary(env_path: Optional[str]) -> Dict[str, Any]:
    if not env_path or not os.path.isfile(env_path):
        return {}
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        out: Dict[str, Any] = {}
        if isinstance(raw.get("turbidity"), list) and len(raw["turbidity"]) > 1:
            out["ntu"] = round(float(raw["turbidity"][1].get("ntu", 0.0)), 3)
        if isinstance(raw.get("lux"), list) and len(raw["lux"]) > 1:
            out["lux"] = round(float(raw["lux"][1].get("illuminance", 0.0)), 2)
        if isinstance(raw.get("temperature"), list) and len(raw["temperature"]) > 1:
            out["temp"] = round(float(raw["temperature"][1].get("temperature", 0.0)), 2)
        return out
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Image & Sonar .npz Rendering
# ---------------------------------------------------------------------------
def load_sonar_array(npz_path: str) -> np.ndarray:
    with np.load(npz_path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        arr = np.asarray(data[key], dtype=np.float32)
    return arr


def render_sonar_npz(npz_path: str, cfg: Dict[str, Any]) -> Image.Image:
    """
    Render a clean, range-gated sonar image from .npz point cloud (N, 4): [x_elev, y_horiz, z_range, intensity].
    No gridlines, no text labels, no tank walls outside [z_min, z_max].
    """
    arr = load_sonar_array(npz_path)

    z_min = float(cfg.get("z_min", DEFAULT_RENDER_CONFIG["z_min"]))
    z_max = float(cfg.get("z_max", DEFAULT_RENDER_CONFIG["z_max"]))
    max_range = max(float(cfg.get("max_range", DEFAULT_RENDER_CONFIG["max_range"])), z_max, 0.5)
    fov_half_deg = float(cfg.get("fov_half_deg", DEFAULT_RENDER_CONFIG["fov_half_deg"]))
    point_radius = int(cfg.get("point_radius", DEFAULT_RENDER_CONFIG["point_radius"]))
    blur_radius = float(cfg.get("blur_radius", DEFAULT_RENDER_CONFIG["blur_radius"]))
    gamma = max(float(cfg.get("gamma", DEFAULT_RENDER_CONFIG["gamma"])), 0.1)
    cmap_name = str(cfg.get("colormap", DEFAULT_RENDER_CONFIG["colormap"]))
    canvas_mode = str(cfg.get("canvas_mode", DEFAULT_RENDER_CONFIG["canvas_mode"]))
    flip_x = bool(cfg.get("flip_x", False))

    if canvas_mode == "1280x720":
        out_w, out_h = 1280, 720
        margin_y = 20
        px_per_m = (out_h - 2 * margin_y) / max_range
    else:
        out_h = 800
        margin_y = 20
        px_per_m = (out_h - 2 * margin_y) / max_range
        half_w = int(np.ceil(max_range * px_per_m * np.sin(np.deg2rad(fov_half_deg)))) + 30
        out_w = max(2 * half_w, 400)

    ox = out_w // 2
    oy = out_h - margin_y

    grid = np.zeros((out_h, out_w), dtype=np.float32)

    if arr.ndim == 2 and arr.shape[1] >= 4 and arr.shape[0] > 0:
        y_horiz = arr[:, 1]
        z_range = arr[:, 2]
        intensity = arr[:, 3]
        radial_r = np.hypot(y_horiz, z_range)

        mask = (radial_r >= z_min) & (radial_r <= z_max) & (radial_r <= max_range)
        if np.any(mask):
            y_f = y_horiz[mask]
            z_f = z_range[mask]
            i_f = intensity[mask]

            # Dynamic range stretch (handles 0.90~1.00 thresholded echoes cleanly)
            i_lo = float(np.percentile(i_f, 2))
            i_hi = float(np.percentile(i_f, 99.5))
            if i_hi - i_lo < 1e-6:
                norm_i = np.ones_like(i_f, dtype=np.float32)
            else:
                norm_i = np.clip((i_f - i_lo) / (i_hi - i_lo), 0.0, 1.0)
                # Lift weak surviving echoes so faint net structure stays visible
                norm_i = 0.22 + 0.78 * (norm_i ** gamma)

            sign = -1.0 if flip_x else 1.0
            u = np.rint(ox + sign * y_f * px_per_m).astype(np.int32)
            v = np.rint(oy - z_f * px_per_m).astype(np.int32)

            valid = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
            u, v, norm_i = u[valid], v[valid], norm_i[valid]

            if point_radius <= 0:
                np.maximum.at(grid, (v, u), norm_i)
            else:
                r = min(point_radius, 6)
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dx * dx + dy * dy <= r * r:
                            uu = np.clip(u + dx, 0, out_w - 1)
                            vv = np.clip(v + dy, 0, out_h - 1)
                            weight = 1.0 if (dx == 0 and dy == 0) else max(0.55, 1.0 - 0.18 * np.hypot(dx, dy))
                            np.maximum.at(grid, (vv, uu), norm_i * weight)
    elif arr.ndim == 2:
        # Fallback if a 2D intensity image is stored in .npz
        lo, hi = float(arr.min()), float(arr.max())
        norm = (arr - lo) / (hi - lo + 1e-6)
        im2d = Image.fromarray((np.clip(norm, 0, 1) * 255).astype(np.uint8)).resize((out_w, out_h), Image.BILINEAR)
        grid = np.asarray(im2d, dtype=np.float32) / 255.0

    gray_img = Image.fromarray(np.clip(grid * 255.0, 0, 255).astype(np.uint8), mode="L")
    if blur_radius > 0.05:
        gray_img = gray_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        # Re-normalize peak slightly after Gaussian blur so blobs remain bright & crisp
        g_arr = np.asarray(gray_img, dtype=np.float32)
        g_max = float(g_arr.max())
        if g_max > 10.0:
            g_arr = np.clip(g_arr * (245.0 / g_max), 0, 255).astype(np.uint8)
        else:
            g_arr = g_arr.astype(np.uint8)
    else:
        g_arr = np.asarray(gray_img, dtype=np.uint8)

    lut = COLORMAPS.get(cmap_name, COLORMAPS["umod_blue"])
    rgb = lut[g_arr]
    return Image.fromarray(rgb, mode="RGB")


def render_optical_image(optical_path: str, cfg: Dict[str, Any], max_preview_w: Optional[int] = None) -> Tuple[Image.Image, Tuple[int, int]]:
    """Load optical image, optionally crop top/bottom OSD timestamps, and optionally resize."""
    im = Image.open(optical_path).convert("RGB")
    w, h = im.size
    top_pct = max(0.0, min(25.0, float(cfg.get("crop_top_pct", 0.0))))
    bot_pct = max(0.0, min(25.0, float(cfg.get("crop_bottom_pct", 0.0))))
    y0 = int(round(h * top_pct / 100.0))
    y1 = int(round(h * (1.0 - bot_pct / 100.0)))
    if y1 > y0 + 10 and (y0 > 0 or y1 < h):
        im = im.crop((0, y0, w, y1))

    mode = str(cfg.get("export_optical_mode", "")).strip().lower()
    if not mode:
        mode = "1280x720" if bool(cfg.get("export_resize_1280", True)) else "original"

    if mode == "1280x720":
        target_size = (1280, 720)
    elif mode == "custom":
        cw = max(64, min(8192, int(cfg.get("export_custom_width", 1920) or 1920)))
        ch = max(64, min(8192, int(cfg.get("export_custom_height", 1080) or 1080)))
        target_size = (cw, ch)
    else:
        target_size = im.size

    if max_preview_w is not None and im.size[0] > max_preview_w:
        scale = max_preview_w / float(im.size[0])
        im = im.resize((max_preview_w, max(1, int(round(im.size[1] * scale)))), Image.BILINEAR)
    elif max_preview_w is None and im.size != target_size:
        im = im.resize(target_size, Image.LANCZOS)

    return im, target_size


# ---------------------------------------------------------------------------
# Isolated Session Storage
# ---------------------------------------------------------------------------
def dataset_session_id(dataset_path: str) -> str:
    resolved = str(Path(dataset_path).expanduser().resolve())
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(resolved).name).strip("_") or "dataset"
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
    return f"{slug}_{digest}"


def session_file_for(dataset_path: str, workspace_dir: Path) -> Path:
    sess_dir = workspace_dir / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    return sess_dir / f"{dataset_session_id(dataset_path)}.json"


def load_or_create_session(dataset_path: str, workspace_dir: Path) -> Dict[str, Any]:
    path = session_file_for(dataset_path, workspace_dir)
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Merge any newly added default render keys
        raw_cfg = data.get("render_config", {})
        cfg = dict(DEFAULT_RENDER_CONFIG)
        cfg.update(raw_cfg)
        # Backward compatibility with legacy boolean export_resize_1280
        if "export_optical_mode" not in raw_cfg and "export_resize_1280" in raw_cfg:
            cfg["export_optical_mode"] = "1280x720" if raw_cfg["export_resize_1280"] else "original"
        data["render_config"] = cfg
        if not data.get("classes"):
            data["classes"] = list(DEFAULT_CLASSES)
        if "annotations" not in data:
            data["annotations"] = {}
        return data

    data = {
        "dataset_path": str(Path(dataset_path).expanduser().resolve()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "classes": list(DEFAULT_CLASSES),
        "render_config": dict(DEFAULT_RENDER_CONFIG),
        "annotations": {},  # frame_id -> {"vis": [...], "sonar": [...]}
    }
    save_session(dataset_path, data, workspace_dir)
    return data


def save_session(dataset_path: str, data: Dict[str, Any], workspace_dir: Path) -> None:
    path = session_file_for(dataset_path, workspace_dir)
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# COCO JSON Export (Isolated Output Directory)
# ---------------------------------------------------------------------------
def build_coco_dict(
    frames: List[Dict[str, Any]],
    annotations_map: Dict[str, Dict[str, List[Dict[str, Any]]]],
    classes: List[Dict[str, Any]],
    modality: str,
    img_sizes: Dict[str, Tuple[int, int]],
    rel_img_prefix: str,
) -> Dict[str, Any]:
    categories = [
        {"id": int(c["id"]), "name": str(c["name"]), "supercategory": "underwater"}
        for c in classes
    ]
    valid_cat_ids = {c["id"] for c in categories}

    images_list = []
    anns_list = []
    ann_id = 1

    for idx, fr in enumerate(frames, start=1):
        fid = fr["frame_id"]
        w, h = img_sizes[fid]
        images_list.append({
            "id": idx,
            "frame_id": fid,
            "file_name": f"{rel_img_prefix}/{fid}.png",
            "width": w,
            "height": h,
        })
        boxes = annotations_map.get(fid, {}).get(modality, [])
        for box in boxes:
            cat_id = int(box["category_id"])
            if cat_id not in valid_cat_ids:
                continue
            nx = max(0.0, min(1.0, float(box["x"])))
            ny = max(0.0, min(1.0, float(box["y"])))
            nw = max(0.0, min(1.0 - nx, float(box["w"])))
            nh = max(0.0, min(1.0 - ny, float(box["h"])))
            px = round(nx * w, 2)
            py = round(ny * h, 2)
            pw = round(nw * w, 2)
            ph = round(nh * h, 2)
            if pw < 1.0 or ph < 1.0:
                continue
            anns_list.append({
                "id": ann_id,
                "image_id": idx,
                "category_id": cat_id,
                "bbox": [px, py, pw, ph],
                "area": round(pw * ph, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    return {
        "info": {
            "description": f"Sonar-Camera Multimodal Dataset ({modality})",
            "date_created": datetime.now().isoformat(timespec="seconds"),
        },
        "licenses": [],
        "categories": categories,
        "images": images_list,
        "annotations": anns_list,
    }


def export_coco_dataset(
    dataset_path: str,
    frames: List[Dict[str, Any]],
    session: Dict[str, Any],
    output_root: Path,
    only_annotated: bool = False,
    export_package: str = "folder",
) -> Dict[str, Any]:
    cfg = session.get("render_config", DEFAULT_RENDER_CONFIG)
    classes = session.get("classes", DEFAULT_CLASSES)
    annotations_map = session.get("annotations", {})
    pkg = "zip" if str(export_package).strip().lower() == "zip" else "folder"

    if only_annotated:
        export_frames = [
            fr for fr in frames
            if annotations_map.get(fr["frame_id"], {}).get("vis")
            or annotations_map.get(fr["frame_id"], {}).get("sonar")
        ]
    else:
        export_frames = list(frames)

    if not export_frames:
        raise ValueError("No frames to export (check 'Only export annotated frames').")

    output_root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(dataset_path).name).strip("_") or "dataset"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{slug}_coco_{stamp}"

    def _populate_dir(target_dir: Path) -> Tuple[int, int]:
        vis_dir = target_dir / "images" / "vis"
        son_dir = target_dir / "images" / "sonar"
        vis_dir.mkdir(parents=True, exist_ok=True)
        son_dir.mkdir(parents=True, exist_ok=True)

        vis_sizes: Dict[str, Tuple[int, int]] = {}
        son_sizes: Dict[str, Tuple[int, int]] = {}
        paired_index = []

        for idx, fr in enumerate(export_frames, start=1):
            fid = fr["frame_id"]
            vis_im, _ = render_optical_image(fr["optical_path"], cfg, max_preview_w=None)
            vis_im.save(vis_dir / f"{fid}.png", format="PNG")
            vis_sizes[fid] = vis_im.size

            son_im = render_sonar_npz(fr["sonar_npz_path"], cfg)
            son_im.save(son_dir / f"{fid}.png", format="PNG")
            son_sizes[fid] = son_im.size

            paired_index.append({
                "pair_id": idx,
                "frame_id": fid,
                "vis_image": f"images/vis/{fid}.png",
                "sonar_image": f"images/sonar/{fid}.png",
                "vis_size": list(vis_sizes[fid]),
                "sonar_size": list(son_sizes[fid]),
                "env": load_env_summary(fr.get("env_path")),
            })

        coco_vis = build_coco_dict(export_frames, annotations_map, classes, "vis", vis_sizes, "images/vis")
        coco_son = build_coco_dict(export_frames, annotations_map, classes, "sonar", son_sizes, "images/sonar")

        with open(target_dir / "annotations_vis.json", "w", encoding="utf-8") as f:
            json.dump(coco_vis, f, ensure_ascii=False, indent=2)
        with open(target_dir / "annotations_sonar.json", "w", encoding="utf-8") as f:
            json.dump(coco_son, f, ensure_ascii=False, indent=2)
        with open(target_dir / "paired_index.json", "w", encoding="utf-8") as f:
            json.dump(paired_index, f, ensure_ascii=False, indent=2)
        with open(target_dir / "render_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

        return len(coco_vis["annotations"]), len(coco_son["annotations"])

    if pkg == "zip":
        zip_path = output_root / f"{base_name}.zip"
        with tempfile.TemporaryDirectory() as tmp_dir:
            stage_dir = Path(tmp_dir) / base_name
            vis_boxes, sonar_boxes = _populate_dir(stage_dir)
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(stage_dir.rglob("*")):
                    if file_path.is_file():
                        zf.write(file_path, arcname=str(file_path.relative_to(stage_dir)))
        return {
            "export_package": "zip",
            "export_path": str(zip_path),
            "export_dir": None,
            "zip_name": zip_path.name,
            "frames_exported": len(export_frames),
            "vis_boxes": vis_boxes,
            "sonar_boxes": sonar_boxes,
        }

    export_dir = output_root / base_name
    vis_boxes, sonar_boxes = _populate_dir(export_dir)
    return {
        "export_package": "folder",
        "export_path": str(export_dir),
        "export_dir": str(export_dir),
        "zip_name": None,
        "frames_exported": len(export_frames),
        "vis_boxes": vis_boxes,
        "sonar_boxes": sonar_boxes,
    }


# ---------------------------------------------------------------------------
# In-memory State Manager
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "sessions").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "exports").mkdir(parents=True, exist_ok=True)
        self.current_dataset: Optional[str] = None
        self.frames: List[Dict[str, Any]] = []
        self.frame_map: Dict[str, Dict[str, Any]] = {}
        self.session: Optional[Dict[str, Any]] = None

    def load_dataset(self, raw_path: str) -> Dict[str, Any]:
        resolved = Path(raw_path).expanduser().resolve()
        frames = discover_dataset(resolved)
        session = load_or_create_session(str(resolved), self.workspace_dir)
        self.current_dataset = str(resolved)
        self.frames = frames
        self.frame_map = {f["frame_id"]: f for f in frames}
        self.session = session
        return self.summary_payload()

    def summary_payload(self) -> Dict[str, Any]:
        if not self.session or not self.current_dataset:
            return {
                "loaded": False,
                "default_export_dir": str(self.workspace_dir / "exports"),
            }
        anns = self.session.get("annotations", {})
        frame_summaries = []
        for fr in self.frames:
            fid = fr["frame_id"]
            fa = anns.get(fid, {})
            frame_summaries.append({
                "frame_id": fid,
                "vis_count": len(fa.get("vis", [])),
                "sonar_count": len(fa.get("sonar", [])),
                "env": load_env_summary(fr.get("env_path")),
            })
        return {
            "loaded": True,
            "dataset_path": self.current_dataset,
            "session_file": str(session_file_for(self.current_dataset, self.workspace_dir)),
            "default_export_dir": str(self.workspace_dir / "exports"),
            "classes": self.session["classes"],
            "render_config": self.session["render_config"],
            "annotations": anns,
            "frames": frame_summaries,
        }


# ---------------------------------------------------------------------------
# HTTP Server
# ---------------------------------------------------------------------------
def make_handler(state: AppState):
    class AnnotatorHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output clean; log only errors or API actions
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, filename: Optional[str] = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/" or path == "/index.html":
                    html_bytes = (STATIC_DIR / "index.html").read_bytes()
                    self._send_bytes(html_bytes, "text/html; charset=utf-8")
                    return

                if path == "/api/state":
                    self._send_json(state.summary_payload())
                    return

                if path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return

                if path == "/api/browse":
                    target = qs.get("path", [str(Path.home())])[0]
                    p = Path(target).expanduser().resolve() if target else Path.home()
                    if not p.exists() or not p.is_dir():
                        p = Path.home()
                    dirs = []
                    try:
                        for child in sorted(p.iterdir(), key=lambda x: natural_key(x.name)):
                            if child.is_dir() and not child.name.startswith("."):
                                dirs.append({"name": child.name, "path": str(child)})
                    except PermissionError:
                        pass
                    desktop = Path.home() / "Desktop"
                    self._send_json({
                        "current": str(p),
                        "parent": str(p.parent) if p.parent != p else None,
                        "home": str(Path.home()),
                        "desktop": str(desktop) if desktop.is_dir() else None,
                        "dirs": dirs,
                    })
                    return

                if path == "/api/image/optical":
                    if not state.session:
                        self._send_json({"error": "No dataset loaded"}, 400)
                        return
                    fid = qs.get("frame_id", [""])[0]
                    fr = state.frame_map.get(fid)
                    if not fr:
                        self._send_json({"error": f"Unknown frame: {fid}"}, 404)
                        return
                    im, _ = render_optical_image(fr["optical_path"], state.session["render_config"], max_preview_w=1280)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=88)
                    self._send_bytes(buf.getvalue(), "image/jpeg")
                    return

                if path == "/api/image/sonar":
                    if not state.session:
                        self._send_json({"error": "No dataset loaded"}, 400)
                        return
                    fid = qs.get("frame_id", [""])[0]
                    fr = state.frame_map.get(fid)
                    if not fr:
                        self._send_json({"error": f"Unknown frame: {fid}"}, 404)
                        return
                    im = render_sonar_npz(fr["sonar_npz_path"], state.session["render_config"])
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    self._send_bytes(buf.getvalue(), "image/png")
                    return

                if path.startswith("/api/download/"):
                    zip_name = os.path.basename(urllib.parse.unquote(path[len("/api/download/"):]))
                    if not zip_name.endswith(".zip"):
                        self._send_json({"error": "Invalid file"}, 400)
                        return
                    # Check default exports dir or custom export dir passed via query
                    custom_dir = qs.get("dir", [""])[0]
                    base = Path(custom_dir).expanduser().resolve() if custom_dir else (state.workspace_dir / "exports")
                    zip_path = base / zip_name
                    if not zip_path.is_file():
                        self._send_json({"error": "Archive not found"}, 404)
                        return
                    self._send_bytes(zip_path.read_bytes(), "application/zip", filename=zip_name)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json()

                if path == "/api/mkdir":
                    parent_str = str(body.get("parent", "")).strip()
                    folder_name = str(body.get("name", "")).strip()
                    if not parent_str or not folder_name or "/" in folder_name or "\\" in folder_name or folder_name in (".", ".."):
                        self._send_json({"error": "Invalid folder name."}, 400)
                        return
                    parent = Path(parent_str).expanduser().resolve()
                    if not parent.is_dir():
                        self._send_json({"error": "Parent directory does not exist."}, 400)
                        return
                    # Guard: never create folders inside the currently loaded raw dataset
                    if state.current_dataset:
                        raw_root = Path(state.current_dataset).resolve()
                        if parent == raw_root or raw_root in parent.parents:
                            self._send_json({"error": "Cannot create folders inside the read-only raw dataset."}, 400)
                            return
                    new_dir = parent / folder_name
                    new_dir.mkdir(parents=False, exist_ok=True)
                    self._send_json({"ok": True, "path": str(new_dir)})
                    return

                if path == "/api/load":
                    raw_path = str(body.get("dataset_path", "")).strip()
                    if not raw_path:
                        self._send_json({"error": "Please enter a dataset directory path."}, 400)
                        return
                    payload = state.load_dataset(raw_path)
                    self._send_json(payload)
                    return

                if not state.session or not state.current_dataset:
                    self._send_json({"error": "No dataset loaded yet."}, 400)
                    return

                if path == "/api/save_frame":
                    fid = str(body.get("frame_id", ""))
                    if fid not in state.frame_map:
                        self._send_json({"error": f"Unknown frame: {fid}"}, 404)
                        return
                    vis_boxes = body.get("vis", [])
                    sonar_boxes = body.get("sonar", [])
                    state.session["annotations"][fid] = {
                        "vis": vis_boxes,
                        "sonar": sonar_boxes,
                    }
                    save_session(state.current_dataset, state.session, state.workspace_dir)
                    self._send_json({"ok": True, "updated_at": state.session["updated_at"]})
                    return

                if path == "/api/update_classes":
                    classes = body.get("classes", [])
                    if not isinstance(classes, list) or not classes:
                        self._send_json({"error": "At least one class is required."}, 400)
                        return
                    state.session["classes"] = classes
                    save_session(state.current_dataset, state.session, state.workspace_dir)
                    self._send_json({"ok": True, "classes": classes})
                    return

                if path == "/api/update_render_config":
                    cfg = dict(state.session["render_config"])
                    for k, v in body.items():
                        if k in DEFAULT_RENDER_CONFIG:
                            cfg[k] = v
                    state.session["render_config"] = cfg
                    save_session(state.current_dataset, state.session, state.workspace_dir)
                    self._send_json({"ok": True, "render_config": cfg})
                    return

                if path == "/api/export":
                    export_root_str = str(body.get("export_dir", "")).strip()
                    export_root = (
                        Path(export_root_str).expanduser().resolve()
                        if export_root_str
                        else (state.workspace_dir / "exports")
                    )
                    # Safety guard: refuse to write inside the raw dataset directory
                    raw_root = Path(state.current_dataset).resolve()
                    if export_root == raw_root or raw_root in export_root.parents:
                        self._send_json(
                            {"error": "Export folder must be separate from the raw dataset folder."},
                            400,
                        )
                        return
                    only_annotated = bool(body.get("only_annotated", False))
                    export_package = str(body.get("export_package", "folder")).strip().lower()
                    # Allow setting optical export resolution directly from the Export modal
                    cfg_changed = False
                    for key in ("export_optical_mode", "export_custom_width", "export_custom_height"):
                        if key in body:
                            state.session["render_config"][key] = body[key]
                            cfg_changed = True
                    if cfg_changed:
                        save_session(state.current_dataset, state.session, state.workspace_dir)
                    result = export_coco_dataset(
                        state.current_dataset,
                        state.frames,
                        state.session,
                        export_root,
                        only_annotated=only_annotated,
                        export_package=export_package,
                    )
                    result["export_root"] = str(export_root)
                    self._send_json(result)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)

    return AnnotatorHandler


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sonar-Camera Multimodal Annotator")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (use 0.0.0.0 for LAN sharing)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="Isolated folder for sessions & exports")
    args = parser.parse_args()

    state = AppState(Path(args.workspace).expanduser().resolve())
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    print("=" * 64)
    print("  Sonar-Camera Multimodal Annotator")
    print(f"  Local URL : http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        print(f"  LAN URL   : http://{get_lan_ip()}:{args.port}")
    print(f"  Workspace : {state.workspace_dir}")
    print("  Raw datasets are strictly read-only. Press Ctrl+C to stop.")
    print("=" * 64)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
