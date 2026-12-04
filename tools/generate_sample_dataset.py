"""Generates a small synthetic YOLO dataset (images + detection AND segmentation labels).

Usage:  python tools/generate_sample_dataset.py [output_dir] [count]

The shapes are synthetic test fixtures for exercising the application (viewer, ground-truth
evaluation, reports). They are NOT meant to train models.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["packet", "scissor"]


def generate(out: str = "sample_dataset", count: int = 20, size: int = 480, seed: int = 0) -> Path:
    rng = np.random.RandomState(seed)
    root = Path(out)
    for sub in ("images", "labels", "labels_seg"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names:\n  0: packet\n  1: scissor\n", encoding="utf-8")
    for n in range(count):
        img = np.full((size, size, 3), rng.randint(200, 245), np.uint8)
        img += rng.randint(0, 12, img.shape, dtype=np.uint8)
        det, seg = [], []
        for _ in range(rng.randint(1, 4)):
            cls = int(rng.randint(0, 2))
            w, h = rng.randint(60, 160), rng.randint(60, 160)
            x, y = rng.randint(10, size - w - 10), rng.randint(10, size - h - 10)
            if cls == 0:   # "packet": filled rectangle
                cv2.rectangle(img, (x, y), (x + w, y + h), (40, 90, 200), -1)
                poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
            else:          # "scissor": filled triangle
                poly = np.array([[x + w // 2, y], [x + w, y + h], [x, y + h]], float)
                cv2.fillPoly(img, [poly.astype(np.int32)], (200, 60, 60))
            det.append(f"{cls} {(x + w / 2) / size:.6f} {(y + h / 2) / size:.6f} {w / size:.6f} {h / size:.6f}")
            seg.append(f"{cls} " + " ".join(f"{px / size:.6f} {py / size:.6f}" for px, py in poly))
        name = f"img_{n:04d}"
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), img)
        (root / "labels" / f"{name}.txt").write_text("\n".join(det) + "\n")
        (root / "labels_seg" / f"{name}.txt").write_text("\n".join(seg) + "\n")
    return root


if __name__ == "__main__":
    d = generate(sys.argv[1] if len(sys.argv) > 1 else "sample_dataset", int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    print(f"Sample dataset written to {d.resolve()} (labels/ = detection, labels_seg/ = segmentation)")
