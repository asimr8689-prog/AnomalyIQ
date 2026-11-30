# AnomalyIQ — Unsupervised Industrial Equipment Anomaly Detection

AnomalyIQ flags unusual behaviour in industrial equipment sensor streams
(temperature, vibration, pressure, rotational speed, operating load) using
**unsupervised** anomaly detection, to support predictive maintenance —
catching developing faults before they cause downtime.

> **Portfolio project. This is a demonstration built on synthetic data.**
> It does not connect to real equipment, PLCs, or historian systems, and
> has not been validated against real sensor data or deployed in any
> industrial setting. See [Limitations](#limitations-and-honest-scope).

## Why unsupervised?

In real predictive-maintenance settings, labeled failure data is scarce —
most faults are rare and novel failure modes are, by definition, unseen.
AnomalyIQ instead learns what *normal* operation looks like and flags
readings that deviate from it, without ever being told which readings are
faulty during training.

The synthetic dataset **does** carry ground-truth `is_anomaly` /
`anomaly_type` labels, but they are used strictly for:

1. **Evaluation** — scoring each trained model's precision/recall/F1 on a
   held-out validation split.
2. **Hyperparameter selection** — picking the config with the best
   validation F1 across the Isolation Forest / LOF / One-Class SVM grids.

They are never included in the feature matrix passed to `.fit()`. See
`src/features.feature_columns` (excludes label columns) and
`src/train.py` (fits on unlabeled, scaled features only).

## Project structure

```
37_AnomalyIQ/
├── config.py                 # paths, dataset + model hyperparameters
├── main.py                   # CLI: generate / train / serve
├── data/
│   ├── generate_dataset.py   # synthetic sensor data + injected faults
│   ├── sensor_data.csv       # generated dataset (reproducible, seed=42)
│   └── README.md
├── src/
│   ├── data_loading.py       # load + validate + chronological split
│   ├── features.py           # rolling stats, deltas, cross-sensor ratios
│   ├── preprocessing.py      # StandardScaler fit/transform/persist
│   ├── models.py             # Isolation Forest / LOF / One-Class SVM
│   ├── evaluate.py           # precision/recall/F1/confusion matrix
│   ├── train.py              # full training + model-selection pipeline
│   └── predict.py            # load artifacts, score new readings
├── app/
│   ├── main.py                # FastAPI app (health/detect/batch/info)
│   └── schemas.py             # request/response models
├── artifacts/                 # persisted best model, scaler, metadata
├── reports/                    # evaluation report + diagnostic plots
└── tests/                      # unit + API tests
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py generate   # build data/sensor_data.csv
python main.py train      # compare models, persist the best one, write reports
python main.py serve      # run the API on http://localhost:8000
```

Or directly:

```bash
python data/generate_dataset.py
python -m src.train
uvicorn app.main:app --reload
```

## Approach

1. **Synthetic data generation** (`data/generate_dataset.py`) — a
   correlated, autocorrelated normal operating profile (load drives speed,
   speed drives vibration, load drives temperature via thermal inertia),
   with five injected fault *episodes* (3–15 consecutive readings each, not
   single-point spikes): overheating, bearing-wear vibration, pressure
   drop, drive stall and a stuck sensor.
2. **Validation & preprocessing** (`src/data_loading.py`) — schema and
   dtype checks, missing-value and duplicate-timestamp checks, and a
   **chronological** train/validation split (shuffling a sensor stream
   would leak future context into the past).
3. **Feature engineering** (`src/features.py`) — per-sensor rolling mean /
   std / delta (5-sample window) plus two cross-sensor ratios
   (vibration-per-speed, temperature-per-load), computed identically at
   train and inference time.
4. **Modeling** (`src/models.py`) — Isolation Forest, Local Outlier Factor
   (novelty mode) and One-Class SVM, each fit on scaled, unlabeled
   training features across a small hyperparameter grid (27 candidates
   total).
5. **Model selection & evaluation** (`src/train.py`, `src/evaluate.py`) —
   every candidate is scored on the validation split against ground truth;
   the candidate with the best F1 is persisted.
6. **Diagnostics** (`reports/`) — model/hyperparameter comparison bar
   chart, confusion matrix heatmap, anomaly-score distribution by class,
   and a 2D PCA scatter of detected vs. missed anomalies.
7. **Inference** (`src/predict.py`, `app/main.py`) — the same feature
   pipeline and persisted scaler/model score new single readings or
   batches; a single reading degrades gracefully (rolling stats reduce to
   the point value) since no history is available yet.

## Results (current run, seed = 42)

27 candidates (Isolation Forest × 12, LOF × 9, One-Class SVM × 6) were
compared on a 1,200-row chronological validation split (78 true anomalies,
1,122 normal readings). Full numbers for every candidate are in
`reports/evaluation_report.json`; the winner:

| Model | Params | Precision | Recall | F1 | Anomaly detection rate |
|---|---|---|---|---|---|
| Isolation Forest | `n_estimators=100, contamination=0.06, max_features=0.8` | 0.754 | 0.667 | 0.708 | 0.667 |

See `reports/model_comparison.png`, `reports/confusion_matrix_best_model.png`,
`reports/anomaly_score_distribution.png` and `reports/pca_anomaly_scatter.png`
for the visual breakdown.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness + whether trained artifacts are loaded |
| `/detect` | POST | Score one sensor reading |
| `/detect/batch` | POST | Score up to 5,000 readings in one call |
| `/model/info` | GET | Metadata about the loaded model (params, feature list, validation metrics) |

Example:

```bash
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"reading": {"temperature_c": 95, "vibration_mm_s": 9.0, "pressure_bar": 8.0, "rotational_speed_rpm": 1490, "operating_load_pct": 72}}'
```

Input validation (missing fields, non-numeric values, out-of-range load)
returns HTTP 422 with a descriptive error; a request before the model is
trained returns HTTP 503.

## Testing

```bash
pytest
ruff check .
```

## Limitations and honest scope

- **Synthetic data only.** Fault signatures (magnitude, duration, sensor
  correlations) are hand-designed to be plausible, not drawn from a real
  fleet. Real equipment failure modes are messier and model performance
  here (F1 ≈ 0.71) should not be read as a benchmark for real deployment.
- **No real industrial deployment.** There is no integration with PLCs,
  historians, SCADA, or OPC-UA; this is a standalone, locally-run
  demonstration.
- **Single equipment stream.** The generator and feature pipeline model
  one machine at a time; multi-asset fleets would need per-asset scaling
  and likely per-asset or fleet-aware models.
- **Environment-verified testing scope.** This project was built and
  tested in a sandboxed environment with no outbound network access for
  package installation. `pandas`, `numpy`, `scikit-learn`, `matplotlib`,
  `seaborn`, `joblib` and `pytest` were available and all 31 non-API unit
  tests (data loading, feature engineering, preprocessing, all three
  model families, evaluation metrics, and prediction/inference logic)
  were **executed and passed**. `fastapi`, `uvicorn`, `httpx` and `ruff`
  could not be installed in that sandbox, so:
  - The FastAPI endpoints were written and manually reviewed against the
    FastAPI/Pydantic v2 API, and every module (`app/main.py`,
    `app/schemas.py`) passed `python -m py_compile` with no syntax
    errors, but `tests/test_api.py` (6 tests using `fastapi.testclient`)
    could not be executed and was only verified to skip cleanly via
    `pytest.importorskip`, not to pass against a live app.
  - `ruff` lint could not be run; a manual AST-based unused-import sweep
    was performed instead across every module and the flagged unused
    imports were removed.
  - **Before relying on the API in a real environment**, run
    `pip install -r requirements.txt && pytest -v` to confirm
    `tests/test_api.py` passes and `ruff check .` is clean.
