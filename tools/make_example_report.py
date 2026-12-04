"""Writes an example report (HTML + Excel) using *synthetic stand-in predictions* on the sample dataset.

The two 'models' here are simulated by perturbing ground truth, only to show what a report looks like.
Real reports come from real models via the application.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from core.comparison_engine import ComparisonEngine
from core.dataset_loader import find_label_path, list_images, load_dataset_yaml, load_yolo_labels, read_image
from core.detection_evaluator import evaluate_dataset
from core.regression_detector import detect_regressions
from models.comparison_result import ImageResult
from models.prediction import ModelOutput, Prediction
from tools.generate_sample_dataset import generate
from utils.report_generator import ReportData, export_excel, export_html


def main(out="example_report"):
    root = generate(str(Path(out) / "dataset"), 12)
    rng = np.random.RandomState(1)
    names = load_dataset_yaml(str(root / "images"))
    results, gts = [], []
    for i, p in enumerate(list_images(str(root / "images"))):
        img = read_image(p)
        h, w = img.shape[:2]
        gt = load_yolo_labels(find_label_path(p), w, h, names)
        gts.append(gt)
        a = [Prediction(g.class_id, g.class_name, float(rng.uniform(.6, .95)), tuple(v + rng.randn() * 2 for v in g.box)) for g in gt]
        b = [Prediction(g.class_id, g.class_name, float(rng.uniform(.5, .95)), tuple(v + rng.randn() * 4 for v in g.box)) for g in gt if rng.rand() > .2]
        oa = ModelOutput(a, (h, w), 12 + rng.rand(), 1, 1, 14, "simulated A")
        ob = ModelOutput(b, (h, w), 20 + rng.rand(), 1, 1, 23, "simulated B")
        results.append(ImageResult(i, p, oa, ob, ComparisonEngine().compare(oa, ob, i)))
    ea = evaluate_dataset([(r.out_a.predictions, g) for r, g in zip(results, gts)])
    eb = evaluate_dataset([(r.out_b.predictions, g) for r, g in zip(results, gts)])
    data = ReportData(session={"title": "EXAMPLE (simulated predictions)", "source": str(root)},
                      model_info={"A": {"name": "simulated_A"}, "B": {"name": "simulated_B"}}, results=results,
                      evaluations={"A": ea, "B": eb}, regressions=detect_regressions(results, ea, eb))
    export_html(data, str(Path(out) / "example_report.html"))
    export_excel(data, str(Path(out) / "example_report.xlsx"))
    print("Example report written to", Path(out).resolve())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "example_report")
