"""Common interface for all model formats."""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import numpy as np

from models.model_info import InferenceConfig, ModelInfo
from models.prediction import ModelOutput


class ModelLoadError(RuntimeError):
    pass


class InferenceError(RuntimeError):
    pass


def available_devices() -> List[str]:
    """Return ['cpu', 'cuda:0', ...] without assuming CUDA exists."""
    devices = ["cpu"]
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            devices += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
            return devices
    except Exception:
        pass
    try:
        import onnxruntime as ort  # type: ignore
        if "CUDAExecutionProvider" in ort.get_available_providers():
            devices.append("cuda:0")
    except Exception:
        pass
    return devices


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


class ModelAdapter(ABC):
    format_name = "unknown"

    def __init__(self, path: str, config: InferenceConfig):
        self.path = Path(path)
        self.config = config
        self.info = ModelInfo(name=self.path.name, path=str(self.path),
                              format=self.format_name, imgsz=config.imgsz,
                              device=config.device)
        self.lock = threading.Lock()  # a model instance is never run by two threads at once

    @abstractmethod
    def load(self) -> ModelInfo: ...

    @abstractmethod
    def predict(self, image_bgr: np.ndarray) -> ModelOutput: ...

    def predict_batch(self, images: List[np.ndarray]) -> List[ModelOutput]:
        return [self.predict(im) for im in images]

    @abstractmethod
    def unload(self) -> None: ...

    def _check_file(self) -> None:
        if not self.path.is_file():
            raise ModelLoadError(f"Model file not found: {self.path}")

    def warmup(self, n: int = 2) -> float:
        """Run dummy inferences so steady-state timing excludes warm-up cost."""
        import time
        dummy = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        t = time.perf_counter()
        for _ in range(n):
            self.predict(dummy)
        self.info.warmup_time_s = time.perf_counter() - t
        return self.info.warmup_time_s
