"""Offline (image / folder) batch comparison worker."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from core.comparison_engine import ComparisonConfig, ComparisonEngine
from core.dataset_loader import find_label_path, load_dataset_yaml, load_yolo_labels, read_image
from core.detection_evaluator import evaluate_dataset
from core.inference_engine import InferenceEngine
from core.model_adapter import InferenceError
from core.segmentation_evaluator import evaluate_segmentation
from models.comparison_result import ImageResult


class BatchComparisonWorker(QThread):
    progress = pyqtSignal(int, int, str)           # done, total, current filename
    finished_ok = pyqtSignal(list, dict, bool)     # results, evaluations, cancelled
    error = pyqtSignal(str)

    def __init__(self, manager, paths: List[str], cmp_cfg: ComparisonConfig, mode: str,
                 gt_enabled: bool = False, labels_root: Optional[str] = None, gt_iou: float = 0.5,
                 parent=None):
        super().__init__(parent)
        self.manager, self.paths, self.cmp_cfg, self.mode = manager, paths, cmp_cfg, mode
        self.gt_enabled, self.labels_root, self.gt_iou = gt_enabled, labels_root, gt_iou
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        a, b = self.manager.adapters["A"], self.manager.adapters["B"]
        if a is None or b is None:
            self.error.emit("Load both models first.")
            return
        class_map = self.manager.class_map_b_to_a()
        comp = ComparisonEngine(self.cmp_cfg, class_map)
        engine = InferenceEngine(a, b, self.mode)
        chunk = max(1, min(a.config.batch_size, b.config.batch_size))
        results: List[ImageResult] = []
        gts, skipped = [], []
        names = {}
        if self.gt_enabled and self.paths:
            names = load_dataset_yaml(str(Path(self.paths[0]).parent)) or dict(a.info.class_names)
        total = len(self.paths)
        try:
            i = 0
            while i < total and not self._cancel:
                batch_paths, images = [], []
                for p in self.paths[i:i + chunk]:
                    img = read_image(p)
                    if img is None:
                        skipped.append(p)
                        continue
                    batch_paths.append(p)
                    images.append(img)
                if images:
                    pairs = engine.run_batch(images, first_id=len(results))
                    for p, img, (oa, ob) in zip(batch_paths, images, pairs):
                        r = ImageResult(len(results), p, oa, ob, comp.compare(oa, ob, len(results)))
                        results.append(r)
                        if self.gt_enabled:
                            h, w = img.shape[:2]
                            gts.append(load_yolo_labels(find_label_path(p, self.labels_root), w, h, names))
                i += chunk
                self.progress.emit(min(i, total), total, Path(self.paths[min(i, total) - 1]).name)
            evals: Dict[str, object] = {}
            if self.gt_enabled and results and not self._cancel:
                seg = a.info.task == "segmentation" and b.info.task == "segmentation"
                for slot, getter, cmap in (("A", lambda r: r.out_a, None), ("B", lambda r: r.out_b, class_map)):
                    items = [(getter(r).predictions, g) for r, g in zip(results, gts)]
                    conf = self.manager.configs[slot].conf
                    # Model A's names define the class space; B is mapped into it.
                    if seg:
                        evals[slot] = evaluate_segmentation(items, self.gt_iou, cmap, conf)
                    else:
                        evals[slot] = evaluate_dataset(items, "box", self.gt_iou, cmap, conf)
            if skipped:
                self.error.emit(f"{len(skipped)} file(s) could not be read and were skipped.")
            self.finished_ok.emit(results, evals, self._cancel)
        except InferenceError as e:
            self.error.emit(str(e))
        except Exception as e:
            self.error.emit(f"Comparison failed: {e}")
        finally:
            engine.close()
