# embsys model compare

Desktop application (PyQt6) for comparing two trained YOLO models - **detection or instance segmentation** -
on exactly the same images, folders or live camera frames. Works fully offline, CPU or CUDA.

## Install and run (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

GPU: install a CUDA build of PyTorch from pytorch.org *before* `pip install -r requirements.txt`
(for ONNX on GPU use `onnxruntime-gpu` instead of `onnxruntime`). Without CUDA the app runs on CPU.
Linux/macOS work too (`python3 -m venv .venv && source .venv/bin/activate`).

## Quick start

1. **Model Manager** - load Model A and Model B (`.pt` or `.onnx`). Check the compatibility panel; map classes by hand if names differ.
2. **Image Comparison** - add images / a folder / a labelled dataset, press *Start comparison*. Inspect the *Results*, *Viewer* and *Regression review* tabs.
3. **Live Camera** - choose a camera (use *Refresh*; index 0 is not assumed), press *Start camera*.
4. **Performance Analysis**, **Comparison History**, **Export Reports** (Excel, CSV, HTML, images).

Try it without your own data: `python tools/generate_sample_dataset.py sample_dataset 20` creates synthetic
images with detection (`labels/`) and segmentation (`labels_seg/`) labels. `python tools/make_example_report.py`
writes an example HTML/Excel report (from *simulated* predictions, clearly labelled).

Run tests: `python -m pytest` (no camera, GPU or trained model needed).

## Architecture

```
main.py -> gui/MainWindow (sidebar + stacked views) -> views use AppContext (core/model_manager.py)
core/      model adapters (Ultralytics, ONNX), ModelManager (+ compatibility / class mapping),
           InferenceEngine (A and B on the SAME frame; sequential or concurrent), prediction matcher
           (Hungarian, one-to-one), comparison engine, detection/segmentation evaluators,
           performance analyzer, regression detector, camera manager (single-slot latest-frame buffer),
           disagreement event logger
workers/   QThreads: CameraCaptureWorker, LiveComparisonWorker, BatchComparisonWorker,
           RecordingWorker (bounded queue), ReportWorker
models/    plain dataclasses: Prediction, ModelOutput, ComparisonResult, EvaluationResult, ModelInfo
storage/   SQLite history (metadata + file paths only)
utils/     metrics (IoU...), visualization, report generator, image/file helpers
```

Live pipeline: `Camera thread -> LatestFrameBuffer (1 slot) -> LiveComparisonWorker -> {Model A, Model B} on the same
frame object -> ComparisonEngine -> Qt signal -> GUI + DisagreementLogger + RecordingWorker`.
A slow consumer always takes the *newest* frame (stale frames are skipped and counted), so no backlog can build up.
Frame id and timestamp travel with both outputs. The GUI thread never runs inference.

### Comparison rules
* Classes are compared by **name** (case/underscore-insensitive, plus user mapping), never by ID.
* Categories: `MATCHED` (same class, IoU >= match threshold), `LOW_OVERLAP` (same class, IoU between floor and threshold),
  `CLASS_MISMATCH` (different class, IoU >= threshold), `MODEL_A_ONLY`, `MODEL_B_ONLY`.
  Without ground truth these are **disagreements**, never false positives/negatives.
* Mask IoU is reported per matched pair; matched pairs below the "mask difference IoU" count as `mask_difference`.
  Overlay colours: green = overlap, red = A only, blue = B only.
* Ground truth (optional): one-to-one greedy matching by confidence, 101-point AP, AP50/AP75/mAP50/mAP50-95,
  P/R/F1, confusion matrix, per-class table; mask metrics for segmentation. Same rules for both models.
* **Metrics depend on the confidence threshold used for inference.** Use a low threshold (e.g. 0.001) in Model Manager
  for standard mAP values; P/R/F1 are at the threshold you chose.
* Confidence is never used to declare a "better" model.

## Completed features
Model Manager (load/replace/reload/remove, parameters, device detection, compatibility + class mapping, background loading) ·
`.pt` and `.onnx` (detection + segmentation) · image/folder/dataset comparison with progress/cancel ·
side-by-side viewer with zoom, toggles, difference view, keyboard navigation (←/→, +/-, F) ·
live camera comparison with camera detection, pause/resume, screenshot, video recording, live statistics ·
disagreement collection (cooldown, minimum duration, type filter, storage cap) · segmentation mask comparison ·
ground-truth evaluation · regression review · performance analysis & charts · SQLite history ·
Excel / CSV / HTML export · settings (JSON) · 46 automated tests.

## Known limitations
* **Real `.pt`/`.onnx` weights and a physical camera were not available while this project was built.** The
  Ultralytics adapter follows the documented API but has not been run against real weights here; ONNX decoding, matching,
  evaluation, buffering, logging and the Qt worker are tested with synthetic outputs/fake models. Please run a first smoke
  test with your own models and report any adapter issue.
* ONNX: only the standard `(1, 4+nc[+32], N)` export layout (no embedded NMS / end-to-end exports).
* TensorRT `.engine` is a later extension (add a new adapter in `core/` and register it in `create_adapter`).
* More than two models are not compared at once (Model A vs Model B).
* Segmentation masks of all images stay in memory for the viewer; very large datasets with many masks need RAM.
* Batch size applies to Ultralytics offline runs; per-image time is then the batch time divided by batch size.
* Recorded video uses the measured compared-frame rate at the moment recording starts.
* Per-stage timings: ONNX measured directly; Ultralytics uses its own speed report. On CUDA the device is synchronised around timing.
* Live comparison of detection vs segmentation models shows boxes only for mask-less models; mask metrics are not claimed.
* Windows: camera probing uses DirectShow. Some virtual cameras may not report frames.

## Troubleshooting
* *"ultralytics package is not installed"* - `pip install ultralytics`.
* *CUDA requested but not available* - choose CPU, or install a CUDA PyTorch / `onnxruntime-gpu`.
* *GPU out of memory* - lower image size/batch size, choose **sequential** execution, or use CPU.
* *Class names differ* - Model Manager → mapping box (`ModelB_name = ModelA_name`).
* *No camera found* - close other apps using it, press *Refresh cameras*, try another index/resolution.
* *ONNX "Unexpected output … channels"* - re-export without `nms=True`/end-to-end.
* Settings and history live in `~/.cv_model_comparator/`; saved sessions in `comparison_results/` (configurable).
