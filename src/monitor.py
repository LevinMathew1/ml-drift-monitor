"""
Drift monitor — loads reference data, generates a (possibly drifted) production batch,
runs Evidently drift detection, exports Prometheus metrics, saves an HTML report.

Usage:
    python src/monitor.py --mode clean       # baseline, no drift
    python src/monitor.py --mode drift       # full dataset drift
    python src/monitor.py --mode partial     # only a few features drift
    python src/monitor.py --mode drift --serve   # also start metrics HTTP server
"""

import argparse
import json
import os
import sys
import time

import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine

from evidently import Report, Dataset
from evidently.presets import DataDriftPreset

sys.path.insert(0, os.path.dirname(__file__))
from inject import inject_drift, inject_partial_drift
from metrics import (
    DATASET_DRIFT_SHARE,
    FEATURE_DRIFT_SCORE,
    PREDICTION_DRIFT_SCORE,
    MONITOR_RUNS_TOTAL,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")

PARTIAL_DRIFT_COLS = ["alcohol", "flavanoids", "color_intensity", "proline"]


def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "model.pkl"))
    ref = pd.read_csv(os.path.join(ARTIFACTS_DIR, "reference.csv"))
    baseline = pd.read_csv(os.path.join(ARTIFACTS_DIR, "test_baseline.csv"))
    return model, ref, baseline


def build_production_batch(baseline: pd.DataFrame, ref: pd.DataFrame, mode: str) -> pd.DataFrame:
    feature_cols = [c for c in ref.columns if c not in ("target", "prediction")]
    prod = baseline[feature_cols].copy()

    if mode == "drift":
        prod = inject_drift(prod, drift_magnitude=2.0)
    elif mode == "partial":
        prod = inject_partial_drift(prod, cols=PARTIAL_DRIFT_COLS)

    return prod


def run_report(ref: pd.DataFrame, prod: pd.DataFrame, mode: str) -> dict:
    os.makedirs(REPORTS_DIR, exist_ok=True)

    feature_cols = [c for c in ref.columns if c not in ("target", "prediction")]
    ref_features = ref[feature_cols]

    report = Report([DataDriftPreset()])
    snapshot = report.run(current_data=prod, reference_data=ref_features)

    out_path = os.path.join(REPORTS_DIR, f"drift_report_{mode}.html")
    snapshot.save_html(out_path)
    print(f"  Saved HTML report -> {out_path}")

    return json.loads(snapshot.json())


def parse_drift_result(result: dict) -> dict:
    """Extract drift share and per-feature p-values from Evidently 0.7.x JSON output."""
    summary = {"features": {}}
    for metric in result.get("metrics", []):
        name = metric.get("metric_name", "")
        value = metric.get("value")

        if "DriftedColumnsCount" in name and isinstance(value, dict):
            summary["drift_share"] = value.get("share", 0.0)
            summary["n_drifted"] = int(value.get("count", 0))

        elif "ValueDrift" in name and isinstance(value, (float, int)):
            # config holds the column name
            col = metric.get("config", {}).get("column", "")
            if col:
                # value is K-S p-value: low = detected drift. store 1-p for intuitive viz.
                summary["features"][col] = 1.0 - float(value)

    summary.setdefault("drift_share", 0.0)
    summary.setdefault("n_drifted", 0)
    summary["n_total"] = len(summary["features"])
    return summary


def export_metrics(summary: dict, model, ref: pd.DataFrame, prod: pd.DataFrame):
    MONITOR_RUNS_TOTAL.inc()
    DATASET_DRIFT_SHARE.set(summary.get("drift_share", 0.0))

    for feat, score in summary.get("features", {}).items():
        FEATURE_DRIFT_SCORE.labels(feature=feat).set(score)

    feature_cols = [c for c in ref.columns if c not in ("target", "prediction")]
    ref_preds = ref["prediction"].value_counts(normalize=True).sort_index()
    prod_preds = pd.Series(model.predict(prod[feature_cols])).value_counts(normalize=True).sort_index()

    all_classes = set(ref_preds.index) | set(prod_preds.index)
    tvd = sum(abs(ref_preds.get(c, 0) - prod_preds.get(c, 0)) for c in all_classes) / 2
    PREDICTION_DRIFT_SCORE.set(tvd)
    return tvd


def print_summary(summary: dict, pred_drift: float, mode: str):
    print(f"\n{'='*55}")
    print(f"  Drift Monitor — mode: {mode}")
    print(f"{'='*55}")
    drift_share = summary.get("drift_share", 0.0)
    n_drifted = summary.get("n_drifted", 0)
    n_total = summary.get("n_total", 0)
    alert = "YES" if drift_share > 0.5 else "no"
    print(f"  Dataset drift detected:  {alert}")
    print(f"  Drifted features:        {n_drifted} / {n_total}  ({drift_share:.1%})")
    print(f"  Prediction drift (TVD):  {pred_drift:.4f}")
    print()
    features = summary.get("features", {})
    if features:
        sorted_feats = sorted(features.items(), key=lambda x: x[1], reverse=True)
        print(f"  Top drifted features (1 - K-S p-value):")
        for feat, score in sorted_feats[:8]:
            bar = "#" * int(score * 20)
            print(f"    {feat:<30} {score:.4f}  {bar}")
    print(f"{'='*55}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["clean", "drift", "partial"], default="drift")
    parser.add_argument("--serve", action="store_true", help="Start Prometheus metrics HTTP server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        from prometheus_client import start_http_server
        start_http_server(args.port)
        print(f"Prometheus metrics server started on :{args.port}")

    print(f"Loading artifacts from {ARTIFACTS_DIR}/...")
    model, ref, baseline = load_artifacts()

    print(f"Building production batch (mode={args.mode})...")
    prod = build_production_batch(baseline, ref, args.mode)

    print("Running Evidently drift report...")
    result = run_report(ref, prod, args.mode)

    summary = parse_drift_result(result)
    pred_drift = export_metrics(summary, model, ref, prod)
    print_summary(summary, pred_drift, args.mode)

    if args.serve:
        print(f"Metrics at http://localhost:{args.port}/metrics — Ctrl+C to stop")
        try:
            while True:
                time.sleep(5)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
