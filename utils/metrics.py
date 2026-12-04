"""IoU helpers and small statistics utilities (no GUI dependencies)."""
from __future__ import annotations

from typing import Dict, Sequence

import cv2
import numpy as np


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = (np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])).clip(0)
    ih = (np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])).clip(0)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    ab = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def align_mask(m: np.ndarray, shape) -> np.ndarray:
    if m.shape == tuple(shape):
        return m
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    b = align_mask(b, a.shape)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union > 0 else 0.0


def mask_iou_matrix(ma: Sequence[np.ndarray], mb: Sequence[np.ndarray]) -> np.ndarray:
    out = np.zeros((len(ma), len(mb)))
    for i, a in enumerate(ma):
        for j, b in enumerate(mb):
            out[i, j] = mask_iou(a, b)
    return out


def summarize_times(times_ms: Sequence[float]) -> Dict[str, float]:
    """avg/min/max/median/p95 (ms) and FPS derived from the mean time."""
    t = np.asarray([x for x in times_ms if x is not None], dtype=np.float64)
    if len(t) == 0:
        return dict(count=0, mean=0.0, min=0.0, max=0.0, median=0.0, p95=0.0, fps=0.0)
    mean = float(t.mean())
    return dict(count=int(len(t)), mean=mean, min=float(t.min()), max=float(t.max()),
                median=float(np.median(t)), p95=float(np.percentile(t, 95)),
                fps=float(1000.0 / mean) if mean > 0 else 0.0)


def fps_from_timestamps(timestamps: Sequence[float]) -> float:
    """Rate (events / second) from a list of event timestamps in seconds."""
    if len(timestamps) < 2:
        return 0.0
    span = timestamps[-1] - timestamps[0]
    return float((len(timestamps) - 1) / span) if span > 0 else 0.0
