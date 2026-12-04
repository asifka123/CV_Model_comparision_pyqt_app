"""ONNX Runtime adapter for Ultralytics-exported YOLO detection / segmentation models.

Supports the standard (1, 4+nc[+32], N) output layout. Models exported with
NMS baked in (end-to-end) are rejected with a clear message.
"""
from __future__ import annotations

import ast
import time
from typing import List, Tuple

import cv2
import numpy as np

from models.model_info import InferenceConfig
from models.prediction import ModelOutput, Prediction
from .model_adapter import InferenceError, ModelAdapter, ModelLoadError, is_oom


def letterbox(img: np.ndarray, new_hw: Tuple[int, int], color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_hw[0] / h, new_hw[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top = (new_hw[0] - nh) // 2
    left = (new_hw[1] - nw) // 2
    out = cv2.copyMakeBorder(resized, top, new_hw[0] - nh - top, left, new_hw[1] - nw - left,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, left, top


class OnnxAdapter(ModelAdapter):
    format_name = "YOLO ONNX (.onnx)"

    def __init__(self, path: str, config: InferenceConfig):
        super().__init__(path, config)
        self._sess = None
        self._in_hw = (config.imgsz, config.imgsz)
        self._nc = 0

    def load(self):
        self._check_file()
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ModelLoadError("The 'onnxruntime' package is not installed.") from e
        t = time.perf_counter()
        want_cuda = self.config.device.startswith("cuda")
        avail = ort.get_available_providers()
        if want_cuda and "CUDAExecutionProvider" not in avail:
            raise ModelLoadError("CUDA requested but onnxruntime has no CUDAExecutionProvider "
                                 "(install onnxruntime-gpu) - select CPU.")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if want_cuda else ["CPUExecutionProvider"]
        try:
            self._sess = ort.InferenceSession(str(self.path), providers=providers)
        except Exception as e:
            raise ModelLoadError(f"Could not load '{self.path.name}': {e}") from e
        meta = self._sess.get_modelmeta().custom_metadata_map or {}
        shape = self._sess.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self._in_hw = (shape[2], shape[3])
        else:
            self._in_hw = (self.config.imgsz, self.config.imgsz)
        outs = self._sess.get_outputs()
        task = meta.get("task") or ("segment" if len(outs) >= 2 else "detect")
        if task not in ("detect", "segment"):
            raise ModelLoadError(f"Unsupported ONNX task '{task}'.")
        names = None
        if "names" in meta:
            try:
                names = {int(k): str(v) for k, v in ast.literal_eval(meta["names"]).items()}
            except Exception:
                names = None
        o = outs[0].shape
        if names is None:
            ch = None
            if len(o) == 3 and all(isinstance(x, int) for x in o[1:]):
                ch = min(o[1], o[2])
            if ch is None:
                raise ModelLoadError("ONNX model has no class-name metadata and a dynamic output shape.")
            nc = ch - 4 - (32 if task == "segment" else 0)
            names = {i: f"class_{i}" for i in range(nc)}
        self._nc = len(names)
        self.info.task = "segmentation" if task == "segment" else "detection"
        self.info.class_names = names
        self.info.imgsz = self._in_hw[0]
        self.info.load_time_s = time.perf_counter() - t
        self.info.status = "loaded"
        return self.info

    def predict(self, image_bgr: np.ndarray) -> ModelOutput:
        if self._sess is None:
            raise InferenceError("Model is not loaded.")
        c = self.config
        h, w = image_bgr.shape[:2]
        t0 = time.perf_counter()
        lb, ratio, padx, pady = letterbox(image_bgr, self._in_hw)
        blob = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        in0 = self._sess.get_inputs()[0]
        if "float16" in in0.type:
            blob = blob.astype(np.float16)
        t1 = time.perf_counter()
        with self.lock:
            try:
                outputs = self._sess.run(None, {in0.name: blob})
            except Exception as e:
                raise InferenceError("GPU out of memory." if is_oom(e) else str(e)) from e
        t2 = time.perf_counter()
        preds = self._decode(outputs, (h, w), ratio, padx, pady)
        t3 = time.perf_counter()
        return ModelOutput(preds, (h, w), (t2 - t1) * 1000, (t1 - t0) * 1000, (t3 - t2) * 1000,
                           (t3 - t0) * 1000, self.info.name, timestamp=time.time())

    def _decode(self, outputs, hw, ratio, padx, pady) -> List[Prediction]:
        c, nc = self.config, self._nc
        seg = self.info.task == "segmentation"
        out = np.asarray(outputs[0], dtype=np.float32)[0]
        need = 4 + nc + (32 if seg else 0)
        if out.shape[0] == need:
            out = out.T  # (C, N) -> (N, C)
        if out.shape[1] != need:
            raise InferenceError(f"Unexpected ONNX output with {out.shape[1]} channels (expected {need}). "
                                 "End-to-end/NMS-embedded exports are not supported - export without nms.")
        scores = out[:, 4:4 + nc]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = conf >= c.conf
        out, cls, conf = out[keep], cls[keep], conf[keep]
        if len(out) == 0:
            return []
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        off = cls[:, None].astype(np.float32) * 7680.0  # class-aware NMS
        xywh = np.stack([xyxy[:, 0], xyxy[:, 1], bw, bh], 1) + np.concatenate(
            [off, off, np.zeros_like(off), np.zeros_like(off)], 1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), c.conf, c.iou)
        idx = np.array(idx).reshape(-1)[: c.max_det]
        if len(idx) == 0:
            return []
        out, cls, conf, xyxy = out[idx], cls[idx], conf[idx], xyxy[idx]
        h, w = hw
        xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - padx) / ratio).clip(0, w)
        xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - pady) / ratio).clip(0, h)
        masks = [None] * len(idx)
        if seg:
            proto = np.asarray(outputs[1], dtype=np.float32)[0]  # (32, mh, mw)
            m = 1 / (1 + np.exp(-(out[:, 4 + nc:] @ proto.reshape(32, -1))))
            m = m.reshape(-1, proto.shape[1], proto.shape[2])
            ih, iw = self._in_hw
            for i in range(len(idx)):
                mm = cv2.resize(m[i], (iw, ih), interpolation=cv2.INTER_LINEAR)
                mm = mm[pady:ih - pady if pady else ih, padx:iw - padx if padx else iw]
                mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
                x1, y1, x2, y2 = map(int, np.round(xyxy[i]))
                crop = np.zeros_like(mm)
                crop[max(y1, 0):y2, max(x1, 0):x2] = mm[max(y1, 0):y2, max(x1, 0):x2]
                masks[i] = crop
        names = self.info.class_names
        return [Prediction(int(cls[i]), names.get(int(cls[i]), str(cls[i])), float(conf[i]),
                           tuple(map(float, xyxy[i])), masks[i]) for i in range(len(idx))]

    def unload(self) -> None:
        self._sess = None
        self.info.status = "not loaded"
