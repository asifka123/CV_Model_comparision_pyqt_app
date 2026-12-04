"""Image discovery and YOLO label loading (detection boxes and segmentation polygons)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from models.prediction import Prediction

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTS


def list_images(folder: str, recursive: bool = True) -> List[str]:
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(str(p) for p in it if p.is_file() and is_image(p))


def read_image(path: str) -> Optional[np.ndarray]:
    """cv2.imread replacement that also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def find_label_path(image_path: str, labels_root: Optional[str] = None) -> Optional[Path]:
    p = Path(image_path)
    if labels_root:
        c = Path(labels_root) / (p.stem + ".txt")
        return c if c.is_file() else None
    parts = list(p.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        c = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if c.is_file():
            return c
    c = p.with_suffix(".txt")
    return c if c.is_file() else None


def load_dataset_yaml(folder: str) -> Dict[int, str]:
    """Class names from a data.yaml found in folder or its parents (empty dict if none)."""
    root = Path(folder)
    for d in [root, *root.parents[:2]]:
        for name in ("data.yaml", "dataset.yaml", "data.yml"):
            f = d / name
            if f.is_file():
                try:
                    names = yaml.safe_load(f.read_text(encoding="utf-8")).get("names", {})
                    if isinstance(names, list):
                        return {i: str(n) for i, n in enumerate(names)}
                    return {int(k): str(v) for k, v in names.items()}
                except Exception:
                    return {}
    return {}


def load_yolo_labels(label_path: Optional[Path], width: int, height: int,
                     names: Dict[int, str]) -> List[Prediction]:
    """Return ground-truth objects as Prediction(confidence=1.0). Polygons become masks."""
    out: List[Prediction] = []
    if label_path is None:
        return out
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        name = names.get(cid, f"class_{cid}")
        mask = None
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            box = ((cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height)
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            pts = np.array(vals, dtype=np.float64).reshape(-1, 2) * [width, height]
            box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
            m = np.zeros((height, width), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            mask = m.astype(bool)
        else:
            continue
        out.append(Prediction(cid, name, 1.0, tuple(float(x) for x in box), mask))
    return out
