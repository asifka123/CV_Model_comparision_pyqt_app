"""Loads models, checks compatibility, and holds the shared application state."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import AppSettings
from models.model_info import InferenceConfig, ModelInfo
from .model_adapter import ModelAdapter, ModelLoadError
from .onnx_adapter import OnnxAdapter
from .ultralytics_adapter import UltralyticsAdapter


def canon(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


def create_adapter(path: str, config: InferenceConfig) -> ModelAdapter:
    ext = Path(path).suffix.lower()
    if ext == ".pt":
        return UltralyticsAdapter(path, config)
    if ext == ".onnx":
        return OnnxAdapter(path, config)
    raise ModelLoadError(f"Unsupported model format '{ext}'. Version 1 supports .pt and .onnx.")


@dataclass
class CompatibilityReport:
    task_match: bool = True
    same_names: bool = True
    same_order: bool = True
    mapping: Dict[str, str] = field(default_factory=dict)  # Model B class name -> Model A class name
    unmatched_a: List[str] = field(default_factory=list)
    unmatched_b: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def needs_manual_mapping(self) -> bool:
        return bool(self.unmatched_b) or bool(self.unmatched_a)

    @property
    def ok(self) -> bool:
        return self.task_match and not self.needs_manual_mapping


def build_compatibility(a: ModelInfo, b: ModelInfo, user_map: Optional[Dict[str, str]] = None) -> CompatibilityReport:
    r = CompatibilityReport()
    user_map = user_map or {}
    if a.task != b.task:
        r.task_match = False
        r.warnings.append(f"Task mismatch: Model A is {a.task}, Model B is {b.task}. "
                          "Mask metrics are not comparable between detection and segmentation models.")
    a_by_canon = {canon(n): n for n in a.class_names.values()}
    used_a = set()
    for bn in b.class_names.values():
        target = user_map.get(bn)
        if target is not None and canon(target) in a_by_canon:
            r.mapping[bn] = a_by_canon[canon(target)]
            used_a.add(canon(target))
        elif canon(bn) in a_by_canon:
            r.mapping[bn] = a_by_canon[canon(bn)]
            used_a.add(canon(bn))
        else:
            r.unmatched_b.append(bn)
    r.unmatched_a = [n for c, n in a_by_canon.items() if c not in used_a]
    r.same_names = {canon(n) for n in a.class_names.values()} == {canon(n) for n in b.class_names.values()}
    r.same_order = [canon(a.class_names[k]) for k in sorted(a.class_names)] == \
                   [canon(b.class_names[k]) for k in sorted(b.class_names)]
    if r.same_names and not r.same_order:
        r.warnings.append("Class order differs between the models. Comparison uses class NAMES, not IDs.")
    if r.unmatched_b or r.unmatched_a:
        r.warnings.append("Some classes could not be matched by name. Configure the mapping "
                          "(one 'ModelB_name=ModelA_name' per line) or the unmatched classes will "
                          "show up as disagreements.")
    return r


class ModelManager:
    SLOTS = ("A", "B")

    def __init__(self, settings: Optional[AppSettings] = None):
        s = settings or AppSettings()
        self.adapters: Dict[str, Optional[ModelAdapter]] = {"A": None, "B": None}
        self.configs: Dict[str, InferenceConfig] = {
            k: InferenceConfig(s.conf, s.iou, s.imgsz, s.max_det, s.device, s.batch_size) for k in self.SLOTS}
        self.paths: Dict[str, str] = {"A": "", "B": ""}
        self.user_class_map: Dict[str, str] = {}

    def load(self, slot: str, path: str, config: Optional[InferenceConfig] = None, warmup: bool = True) -> ModelInfo:
        self.unload(slot)
        if config is not None:
            self.configs[slot] = config
        adapter = create_adapter(path, self.configs[slot])
        adapter.load()
        if warmup:
            try:
                adapter.warmup()
            except Exception as e:  # warm-up failure must not hide a successful load
                adapter.info.status = f"loaded (warm-up failed: {e})"
        self.adapters[slot] = adapter
        self.paths[slot] = str(path)
        return adapter.info

    def reload(self, slot: str) -> ModelInfo:
        if not self.paths[slot]:
            raise ModelLoadError("No model has been loaded in this slot.")
        return self.load(slot, self.paths[slot])

    def unload(self, slot: str) -> None:
        a = self.adapters.get(slot)
        if a is not None:
            a.unload()
        self.adapters[slot] = None

    def unload_all(self) -> None:
        for s in self.SLOTS:
            self.unload(s)

    def update_config(self, slot: str, config: InferenceConfig) -> None:
        self.configs[slot] = config
        a = self.adapters.get(slot)
        if a is not None:
            a.config = config  # thresholds apply on the next call; device/imgsz changes need a reload

    def info(self, slot: str) -> Optional[ModelInfo]:
        a = self.adapters.get(slot)
        return a.info if a else None

    @property
    def both_loaded(self) -> bool:
        return all(self.adapters[s] is not None for s in self.SLOTS)

    def compatibility(self) -> Optional[CompatibilityReport]:
        a, b = self.info("A"), self.info("B")
        if a is None or b is None:
            return None
        return build_compatibility(a, b, self.user_class_map)

    def class_map_b_to_a(self) -> Dict[str, str]:
        rep = self.compatibility()
        return dict(rep.mapping) if rep else {}


class AppContext:
    """Shared state passed to every GUI view."""

    def __init__(self):
        from storage.database import Database
        from config.settings import DB_FILE
        self.settings = AppSettings.load()
        self.manager = ModelManager(self.settings)
        self.db = Database(DB_FILE)
        self.session_name = "No active session"
        self.dataset_status = "No dataset"
        self.image_results = []       # List[ImageResult] of the last image comparison
        self.evaluations: Dict[str, object] = {}   # {'A': EvaluationResult, 'B': ...}
        self.session_meta: Dict[str, object] = {}  # info about the last finished session
        self.live_summary: Dict[str, object] = {}
        self.last_session_dir: Optional[str] = None
        self.busy: str = ""            # non-empty while a comparison / live session uses the models
