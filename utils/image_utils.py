from __future__ import annotations

import cv2
import numpy as np


def imwrite(path: str, img: np.ndarray) -> bool:
    """cv2.imwrite replacement that works with non-ASCII Windows paths."""
    ext = "." + str(path).rsplit(".", 1)[-1] if "." in str(path) else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def make_thumbnail(img: np.ndarray, size: int = 96) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def bgr_to_qimage(img: np.ndarray):
    from PyQt6.QtGui import QImage
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def bgr_to_qpixmap(img: np.ndarray):
    from PyQt6.QtGui import QPixmap
    return QPixmap.fromImage(bgr_to_qimage(img))
