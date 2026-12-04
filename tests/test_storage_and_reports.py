import json

import numpy as np
import cv2
from openpyxl import load_workbook

from core.comparison_engine import ComparisonEngine
from core.detection_evaluator import evaluate_dataset
from core.regression_detector import detect_regressions
from models.comparison_result import ImageResult
from models.prediction import ModelOutput
from storage.database import Database
from utils.report_generator import ReportData, export_csv, export_excel, export_html
from conftest import P


def make_results(tmp_path):
    img = np.full((60, 60, 3), 255, np.uint8)
    path = str(tmp_path / "im.png")
    cv2.imwrite(path, img)
    oa = ModelOutput([P(0, "packet", .9, (5, 5, 30, 30))], (60, 60), 5.0, total_ms=6.0)
    ob = ModelOutput([], (60, 60), 7.0, total_ms=8.0)
    cmp = ComparisonEngine().compare(oa, ob)
    return [ImageResult(0, path, oa, ob, cmp)]


def test_database_roundtrip(tmp_path):
    db = Database(tmp_path / "h.sqlite")
    sid = db.add_session("images", "a.pt", "b.pt", "folder", 3, {"conf": .25}, {"a": 1}, {"agree": 90})
    assert db.list_sessions()[0]["n_items"] == 3
    db.export_session_json(sid, str(tmp_path / "s.json"))
    assert json.loads((tmp_path / "s.json").read_text())["settings"]["conf"] == .25
    db.delete_session(sid)
    assert db.list_sessions() == []
    db.close()


def test_reports_and_regressions(tmp_path):
    res = make_results(tmp_path)
    regs = detect_regressions(res)
    assert regs and not regs[0].confirmed                       # only a *potential* regression without GT
    gt = [[P(0, "packet", 1.0, (5, 5, 30, 30))]]
    ea = evaluate_dataset([(res[0].out_a.predictions, gt[0])])
    eb = evaluate_dataset([(res[0].out_b.predictions, gt[0])])
    assert detect_regressions(res, ea, eb)[0].confirmed
    data = ReportData(session={"title": "t"}, model_info={"A": {"name": "a.pt"}, "B": {"name": "b.pt"}},
                      results=res, evaluations={"A": ea, "B": eb}, regressions=regs)
    x = export_excel(data, str(tmp_path / "r.xlsx"))
    names = load_workbook(x).sheetnames
    assert {"Summary", "Image Results", "Ground Truth Evaluation", "Inference Timing"} <= set(names)
    h = export_html(data, str(tmp_path / "r.html"))
    text = open(h, encoding="utf-8").read()
    assert "data:image/png;base64" in text and "http://" not in text and "https://" not in text
    assert len(export_csv(data, str(tmp_path / "csv"))) >= 5


def test_no_gt_sheet_without_ground_truth(tmp_path):
    from utils.report_generator import build_tables
    t = build_tables(ReportData(results=make_results(tmp_path), model_info={"A": {}, "B": {}}))
    assert "Ground Truth Evaluation" not in t
