"""Excel / CSV / standalone-HTML report generation (works offline)."""
from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.performance_analyzer import analyze_outputs
from models.comparison_result import Category, ImageResult


@dataclass
class ReportData:
    mode: str = "images"                                   # "images" | "live"
    session: Dict[str, Any] = field(default_factory=dict)  # title, date, dataset/camera
    model_info: Dict[str, dict] = field(default_factory=dict)   # {'A': ModelInfo.to_dict(), 'B': ...}
    settings: Dict[str, Any] = field(default_factory=dict)
    results: List[ImageResult] = field(default_factory=list)
    evaluations: Dict[str, Any] = field(default_factory=dict)   # {'A': EvaluationResult, 'B': ...}
    regressions: list = field(default_factory=list)
    live_summary: Dict[str, Any] = field(default_factory=dict)


def _perf(data: ReportData, slot: str):
    outs = [getattr(r, "out_a" if slot == "A" else "out_b") for r in data.results]
    return analyze_outputs(outs) if outs else {}


def build_tables(d: ReportData) -> Dict[str, pd.DataFrame]:
    t: Dict[str, pd.DataFrame] = {}
    rows = [("Mode", d.mode)] + [(k, v) for k, v in d.session.items()]
    if d.results:
        n = len(d.results)
        agree = float(np.mean([r.comparison.agreement for r in d.results]))
        rows += [("Images compared", n), ("Mean agreement (%)", round(agree, 2)),
                 ("Images with disagreement", sum(r.comparison.has_disagreement for r in d.results))]
    rows += [(f"live: {k}", round(v, 3) if isinstance(v, float) else v) for k, v in d.live_summary.items()]
    rows.append(("Note", "Confidence/agreement alone does not show which model is more accurate."
                 if not d.evaluations else "Accuracy metrics come from the supplied ground truth."))
    t["Summary"] = pd.DataFrame(rows, columns=["Item", "Value"])
    t["Model Information"] = pd.DataFrame([
        {"Slot": s, **{k: (", ".join(f"{i}:{n}" for i, n in v.items()) if k == "class_names" else v)
                       for k, v in info.items()}} for s, info in d.model_info.items()])
    if d.settings:
        t["Model Information"] = pd.concat([t["Model Information"], pd.DataFrame(
            [{"Slot": f"settings {s}", "path": str(v)} for s, v in d.settings.items()])], ignore_index=True)
    if d.results:
        t["Image Results"] = pd.DataFrame([{
            "index": r.index, "file": Path(r.path).name, "A detections": len(r.out_a.predictions),
            "B detections": len(r.out_b.predictions), "A ms": round(r.out_a.inference_ms, 2),
            "B ms": round(r.out_b.inference_ms, 2), "agreement %": round(r.comparison.agreement, 1),
            "disagreement types": ", ".join(sorted(r.comparison.disagreement_types)),
            **{c.value: r.comparison.count(c) for c in Category}} for r in d.results])
        pm = []
        for r in d.results:
            for p in r.comparison.pairs:
                pm.append({"file": Path(r.path).name, "category": p.category.value,
                           "A class": p.a.class_name if p.a else "", "B class": p.b.class_name if p.b else "",
                           "A conf": round(p.a.confidence, 4) if p.a else None,
                           "B conf": round(p.b.confidence, 4) if p.b else None,
                           "conf diff (B-A)": round(p.conf_diff, 4) if p.conf_diff is not None else None,
                           "box IoU": round(p.iou, 4) if p.a and p.b else None,
                           "mask IoU": round(p.mask_iou, 4) if p.mask_iou is not None else None})
        t["Prediction Matching"] = pd.DataFrame(pm)
        for slot in ("A", "B"):
            per = _perf(d, slot)
            t[f"Model {slot} Performance"] = pd.DataFrame(
                [{"stage": k, **{kk: round(vv, 3) for kk, vv in v.items()}} for k, v in per.items()])
        dis = t["Image Results"][t["Image Results"]["disagreement types"] != ""]
        t["Disagreements"] = dis[["index", "file", "disagreement types", "agreement %"]]
        cls_rows: Dict[str, Dict[str, int]] = {}
        for r in d.results:
            for p in r.comparison.pairs:
                name = (p.a or p.b).class_name
                row = cls_rows.setdefault(name, {c.value: 0 for c in Category})
                row[p.category.value] += 1
        t["Class Statistics"] = pd.DataFrame([{"class": k, **v} for k, v in cls_rows.items()])
        t["Inference Timing"] = pd.DataFrame([{"file": Path(r.path).name, "A pre": r.out_a.preprocess_ms,
                                               "A inf": r.out_a.inference_ms, "A post": r.out_a.postprocess_ms,
                                               "B pre": r.out_b.preprocess_ms, "B inf": r.out_b.inference_ms,
                                               "B post": r.out_b.postprocess_ms} for r in d.results]).round(3)
    if d.evaluations:
        rows = []
        for slot, ev in d.evaluations.items():
            rows.append({"model": slot, "class": "ALL", "GT": ev.tp + ev.fn, "TP": ev.tp, "FP": ev.fp, "FN": ev.fn,
                         "precision": ev.precision, "recall": ev.recall, "F1": ev.f1, "AP50": ev.map50,
                         "AP75": ev.ap75, "mAP50-95": ev.map50_95, "IoU type": ev.iou_type,
                         "conf threshold": ev.conf_threshold})
            for m in ev.per_class.values():
                rows.append({"model": slot, "class": m.name, "GT": m.n_gt, "TP": m.tp, "FP": m.fp, "FN": m.fn,
                             "precision": m.precision, "recall": m.recall, "F1": m.f1, "AP50": m.ap50,
                             "AP75": m.ap75, "mAP50-95": m.ap50_95})
        t["Ground Truth Evaluation"] = pd.DataFrame(rows).round(4)
    if d.regressions:
        t["Regressions"] = pd.DataFrame([{"index": r.index, "file": Path(r.path).name, "kind": r.kind,
                                          "detail": r.detail} for r in d.regressions])
    return t


def export_excel(d: ReportData, path: str) -> str:
    tables = build_tables(d)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
    return path


def export_csv(d: ReportData, folder: str) -> List[str]:
    out = []
    Path(folder).mkdir(parents=True, exist_ok=True)
    for name, df in build_tables(d).items():
        p = Path(folder) / f"{name.lower().replace(' ', '_')}.csv"
        df.to_csv(p, index=False)
        out.append(str(p))
    return out


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_charts(d: ReportData) -> Dict[str, Any]:
    """Return {title: matplotlib Figure}. Accuracy charts only when ground truth exists."""
    from matplotlib.figure import Figure
    charts: Dict[str, Any] = {}
    if d.results:
        ta = [r.out_a.inference_ms for r in d.results]
        tb = [r.out_b.inference_ms for r in d.results]
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        ax.bar(["Model A", "Model B"], [np.mean(ta), np.mean(tb)], color=["#4c8bf5", "#f5a14c"])
        ax.set_ylabel("Mean inference time (ms)")
        ax.set_title("Inference time")
        charts["Average inference time"] = f
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        ax.bar(["Model A", "Model B"], [1000 / max(np.mean(ta), 1e-9), 1000 / max(np.mean(tb), 1e-9)],
               color=["#4c8bf5", "#f5a14c"])
        ax.set_ylabel("Inference FPS (from mean time)")
        charts["FPS"] = f
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        ca = [p.confidence for r in d.results for p in r.out_a.predictions]
        cb = [p.confidence for r in d.results for p in r.out_b.predictions]
        if ca or cb:
            ax.hist([ca, cb], bins=10, range=(0, 1), label=["Model A", "Model B"], color=["#4c8bf5", "#f5a14c"])
            ax.legend()
        ax.set_xlabel("Confidence")
        ax.set_title("Confidence distribution")
        charts["Confidence distribution"] = f
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        ax.bar(["Model A", "Model B"], [sum(len(r.out_a.predictions) for r in d.results),
                                         sum(len(r.out_b.predictions) for r in d.results)],
               color=["#4c8bf5", "#f5a14c"])
        ax.set_title("Total detections")
        charts["Detection count"] = f
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        counts = {c.value: sum(r.comparison.count(c) for r in d.results) for c in Category}
        ax.bar(list(counts), list(counts.values()), color="#6aa84f")
        ax.tick_params(axis="x", rotation=30)
        ax.set_title("Comparison categories")
        charts["Disagreement breakdown"] = f
    if d.evaluations.get("A") is not None and d.evaluations.get("B") is not None:
        ea, eb = d.evaluations["A"], d.evaluations["B"]
        names = sorted(set(ea.per_class) | set(eb.per_class))
        for key, title in (("precision", "Class-wise precision"), ("recall", "Class-wise recall")):
            f = Figure(figsize=(6, 3.2))
            ax = f.subplots()
            x = np.arange(len(names))
            ax.bar(x - 0.2, [getattr(ea.per_class[n], key) if n in ea.per_class else 0 for n in names], 0.4, label="A")
            ax.bar(x + 0.2, [getattr(eb.per_class[n], key) if n in eb.per_class else 0 for n in names], 0.4, label="B")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=30)
            ax.set_ylim(0, 1)
            ax.legend()
            ax.set_title(title)
            charts[title] = f
        f = Figure(figsize=(5, 3.2))
        ax = f.subplots()
        x = np.arange(2)
        ax.bar(x - 0.2, [ea.map50, ea.map50_95], 0.4, label="A")
        ax.bar(x + 0.2, [eb.map50, eb.map50_95], 0.4, label="B")
        ax.set_xticks(x)
        ax.set_xticklabels(["mAP50", "mAP50-95"])
        ax.legend()
        ax.set_ylim(0, 1)
        charts["mAP comparison"] = f
    return charts


def export_html(d: ReportData, path: str, max_examples: int = 12) -> str:
    esc = html.escape
    parts = ["<!doctype html><meta charset='utf-8'><title>embsys model compare Report</title>",
             "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}"
             "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px}"
             "th{background:#eee}img{max-width:100%}.grid{display:flex;flex-wrap:wrap;gap:12px}"
             ".card{background:#fff;border:1px solid #ddd;padding:8px;border-radius:6px}</style>",
             "<h1>embsys model compare - Report</h1>"]
    tables = build_tables(d)

    def tbl(name, limit=None):
        if name in tables:
            df = tables[name] if limit is None else tables[name].head(limit)
            parts.append(f"<h2>{esc(name)}</h2>" + df.to_html(index=False, border=0, escape=True))
    tbl("Summary")
    tbl("Model Information")
    charts = make_charts(d)
    if charts:
        parts.append("<h2>Charts</h2><div class='grid'>")
        for title, fig in charts.items():
            parts.append(f"<div class='card'><img alt='{esc(title)}' src='data:image/png;base64,{_fig_b64(fig)}'></div>")
        parts.append("</div>")
    for name in ("Model A Performance", "Model B Performance", "Class Statistics", "Ground Truth Evaluation"):
        tbl(name)
    if "Disagreements" in tables:
        tbl("Disagreements", 100)
    tbl("Regressions", 100)
    if d.results:
        import cv2
        from core.dataset_loader import read_image
        from utils.visualization import draw_comparison
        hard = sorted([r for r in d.results if r.comparison.has_disagreement],
                      key=lambda r: r.comparison.agreement)[:max_examples]
        if hard:
            parts.append("<h2>Difficult image examples (lowest agreement)</h2><div class='grid'>")
            for r in hard:
                img = read_image(r.path)
                if img is None:
                    continue
                vis = draw_comparison(img, r.comparison, title="")
                s = 480 / max(vis.shape[:2])
                vis = cv2.resize(vis, None, fx=min(s, 1), fy=min(s, 1))
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    parts.append(f"<div class='card'><img src='data:image/jpeg;base64,{base64.b64encode(buf).decode()}'>"
                                 f"<div>{esc(Path(r.path).name)} - agreement {r.comparison.agreement:.0f}%</div></div>")
            parts.append("</div>")
    parts.append("<p><small>Without ground truth, differences are disagreements, not errors. "
                 "Higher confidence does not imply higher accuracy.</small></p>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
    return path
