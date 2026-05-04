"""Prometheus metric definitions for the drift monitor."""

from prometheus_client import Gauge, Counter

DATASET_DRIFT_SHARE = Gauge(
    "ml_dataset_drift_share",
    "Fraction of features that are drifting (Evidently threshold-based)",
)

FEATURE_DRIFT_SCORE = Gauge(
    "ml_feature_drift_score",
    "Per-feature drift score (Jensen-Shannon distance or similar)",
    ["feature"],
)

PREDICTION_DRIFT_SCORE = Gauge(
    "ml_prediction_drift_score",
    "Drift score on model predictions",
)

MONITOR_RUNS_TOTAL = Counter(
    "ml_monitor_runs_total",
    "Total number of drift monitor runs",
)
