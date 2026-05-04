# ml-drift-monitor

Production-style ML monitoring system that detects feature and prediction drift, exports metrics to Prometheus, and visualizes them in a Grafana dashboard.

Built around the UCI Wine dataset with synthetic drift injection so you can actually watch things break — and then watch the alerts fire.

## What it does

A RandomForest model is trained on the Wine dataset (13 physicochemical features, 3 classes). A monitoring script simulates production batches with three modes:

- **clean** — same distribution as training, no drift
- **partial** — a few features shift (alcohol, flavanoids, color intensity, proline)
- **drift** — full dataset shift, 2σ mean displacement across all features

Evidently runs a K-S test per feature and computes a dataset-level drift share. Results get exported as Prometheus metrics which Grafana picks up.

## Results

| Mode    | Drifted Features | Drift Share | Prediction Drift (TVD) |
|---------|-----------------|-------------|------------------------|
| clean   | 0 / 13          | 0.0%        | 0.014                  |
| partial | 4 / 13          | 30.8%       | 0.466                  |
| drift   | 13 / 13         | 100.0%      | 0.669                  |

In partial drift mode the four injected features (alcohol, flavanoids, color_intensity, proline) all hit K-S scores of 1.0 — the test correctly isolates them while the remaining 9 features stay clean.

## Architecture

```
Wine dataset
    |
    v
train.py  -->  model.pkl + reference.csv + test_baseline.csv
    |
    v
monitor.py  (inject_drift / inject_partial_drift / clean)
    |
    +---> Evidently Report  -->  drift_report_<mode>.html
    |
    +---> prometheus_client  -->  :8000/metrics
                                       |
                              Prometheus scrape (15s)
                                       |
                              Grafana dashboard  -->  :3000
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
python src/train.py
```

**Run drift detection:**
```bash
python src/monitor.py --mode clean    # baseline — should not alert
python src/monitor.py --mode partial  # 4 features drift
python src/monitor.py --mode drift    # everything drifts
```

HTML reports land in `reports/`.

**Run with the Prometheus metrics server (for Grafana):**
```bash
python src/monitor.py --mode drift --serve --port 8000
```

**Full stack with Docker (Prometheus + Grafana):**
```bash
docker-compose up -d
```

Then open:
- Grafana: http://localhost:3000 (auto-logged in, no password)
- Prometheus: http://localhost:9090
- Metrics endpoint: http://localhost:8000/metrics

**Run tests:**
```bash
python -m pytest tests/ -v
```

## Metrics exposed

| Metric | Type | Description |
|--------|------|-------------|
| `ml_dataset_drift_share` | Gauge | Fraction of drifted features (Evidently threshold) |
| `ml_feature_drift_score{feature}` | Gauge | 1 - K-S p-value per feature |
| `ml_prediction_drift_score` | Gauge | Total variation distance on class distribution |
| `ml_monitor_runs_total` | Counter | Total monitor runs |

## What I'd do next

A few things left on the table: plugging in a real data stream (Kafka consumer instead of batch files), adding statistical significance control for multiple testing (Bonferroni or BH correction across 13 features), and wiring up Alertmanager rules so the Prometheus side actually pages on threshold breach. The retraining trigger is the obvious next piece too — once drift share crosses 50%, kick off a new training job.
