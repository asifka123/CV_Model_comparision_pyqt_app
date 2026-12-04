from __future__ import annotations

import time
from typing import List

import cv2
import numpy as np

from models.model_info import InferenceConfig
from models.prediction import ModelOutput, Prediction
from .model_adapter import InferenceError, ModelAdapter, ModelLoadError, is_oom

_TASKS = {"detect": "detection", "segment": "segmentation"}


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        try:
            import torch
            torch.cuda.synchronize()
        except Exception:
            pass


class UltralyticsAdapter(ModelAdapter):
    format_name = "Ultralytics YOLO (.pt)"

    def __init__(self, path: str, config: InferenceConfig):
        super().__init__(path, config)
        self._model = None

    def load(self):
        self._check_file()
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ModelLoadError("The 'ultralytics' package is not installed.") from e
        t = time.perf_counter()
        try:
            self._model = YOLO(str(self.path))
        except Exception as e:
            raise ModelLoadError(f"Could not load '{self.path.name}': {e}") from e
        task = getattr(self._model, "task", None)
        if task not in _TASKS:
            self._model = None
            raise ModelLoadError(f"Unsupported model task '{task}'. Only detect and segment are supported.")
        if self.config.device.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                self._model = None
                raise ModelLoadError("CUDA was requested but is not available. Select CPU.")
        self.info.task = _TASKS[task]
        names = self._model.names
        self.info.class_names = {int(k): str(v) for k, v in dict(names).items()}
        self.info.load_time_s = time.perf_counter() - t
        self.info.status = "loaded"
        return self.info

    def _convert(self, res, image_shape, total_ms: float, infer_ms: float) -> ModelOutput:
        h, w = image_shape
        names = self.info.class_names
        preds: List[Prediction] = []
        boxes = res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            polys = res.masks.xy if getattr(res, "masks", None) is not None else None
            for i in range(len(xyxy)):
                mask = None
                if polys is not None and i < len(polys) and len(polys[i]) >= 3:
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [np.round(polys[i]).astype(np.int32)], 1)
                    mask = mask.astype(bool)
                elif polys is not None:
                    mask = np.zeros((h, w), bool)
                preds.append(Prediction(int(cls[i]), names.get(int(cls[i]), str(cls[i])),
                                        float(conf[i]), tuple(map(float, xyxy[i])), mask))
        sp = getattr(res, "speed", {}) or {}
        return ModelOutput(preds, (h, w), infer_ms,
                           float(sp.get("preprocess", 0.0)), float(sp.get("postprocess", 0.0)),
                           total_ms, self.info.name, timestamp=time.time())

    def _run(self, source):
        c = self.config
        return self._model.predict(source, conf=c.conf, iou=c.iou, imgsz=c.imgsz,
                                   max_det=c.max_det, device=c.device, verbose=False)

    def predict(self, image_bgr: np.ndarray) -> ModelOutput:
        if self._model is None:
            raise InferenceError("Model is not loaded.")
        with self.lock:
            try:
                _sync(self.config.device)
                t0 = time.perf_counter()
                res = self._run(image_bgr)[0]
                _sync(self.config.device)
                total = (time.perf_counter() - t0) * 1000
            except RuntimeError as e:
                if is_oom(e):
                    self._free_cache()
                    raise InferenceError("GPU out of memory. Reduce image size, use CPU or sequential mode.") from e
                raise InferenceError(str(e)) from e
        infer = float((getattr(res, "speed", {}) or {}).get("inference", total))
        return self._convert(res, image_bgr.shape[:2], total, infer)

    def predict_batch(self, images: List[np.ndarray]) -> List[ModelOutput]:
        if self._model is None:
            raise InferenceError("Model is not loaded.")
        if len(images) == 1:
            return [self.predict(images[0])]
        with self.lock:
            try:
                _sync(self.config.device)
                t0 = time.perf_counter()
                results = self._run(list(images))
                _sync(self.config.device)
                total = (time.perf_counter() - t0) * 1000
            except RuntimeError as e:
                if is_oom(e):
                    self._free_cache()
                    raise InferenceError("GPU out of memory. Lower the batch size.") from e
                raise InferenceError(str(e)) from e
        per = total / len(images)  # batch time is shared; timing is an average per image
        return [self._convert(r, im.shape[:2], per,
                              float((getattr(r, "speed", {}) or {}).get("inference", per)))
                for r, im in zip(results, images)]

    def _free_cache(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self) -> None:
        self._model = None
        self.info.status = "not loaded"
        import gc
        gc.collect()
        self._free_cache()
