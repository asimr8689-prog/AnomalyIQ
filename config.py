"""Central configuration for the AnomalyIQ project.

All paths, dataset parameters and model hyperparameter grids live here so
every script (data generation, training, the API) shares one source of
truth.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"

DATASET_PATH = DATA_DIR / "sensor_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_SAMPLES = 6000
ANOMALY_FRACTION = 0.06  # ~6% of readings are injected anomalies

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rotational_speed_rpm",
    "operating_load_pct",
]

# Normal operating envelope: (mean, std) per sensor, sampled with mild
# autocorrelation to mimic a running machine rather than pure white noise.
NORMAL_PARAMS = {
    "temperature_c": {"mean": 65.0, "std": 4.0, "min": 20.0, "max": 120.0},
    "vibration_mm_s": {"mean": 2.2, "std": 0.4, "min": 0.0, "max": 20.0},
    "pressure_bar": {"mean": 8.0, "std": 0.5, "min": 0.0, "max": 20.0},
    "rotational_speed_rpm": {"mean": 1500.0, "std": 40.0, "min": 0.0, "max": 3000.0},
    "operating_load_pct": {"mean": 70.0, "std": 8.0, "min": 0.0, "max": 100.0},
}

# Anomaly archetypes injected into the synthetic stream, each with a
# relative weight controlling how often it occurs among anomalous rows.
ANOMALY_TYPES = {
    "overheat_spike": 0.25,
    "bearing_wear_vibration": 0.25,
    "pressure_drop": 0.2,
    "speed_stall": 0.15,
    "sensor_stuck": 0.15,
}

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_WINDOW = 5

# ---------------------------------------------------------------------------
# Train/validation split (time-respecting, since data is a sensor stream)
# ---------------------------------------------------------------------------
VALIDATION_FRACTION = 0.2

# ---------------------------------------------------------------------------
# Model hyperparameter search grids
# ---------------------------------------------------------------------------
ISOLATION_FOREST_GRID = {
    "n_estimators": [100, 200],
    "contamination": [0.04, 0.06, 0.08],
    "max_features": [0.8, 1.0],
}

LOF_GRID = {
    "n_neighbors": [10, 20, 35],
    "contamination": [0.04, 0.06, 0.08],
}

ONE_CLASS_SVM_GRID = {
    "nu": [0.04, 0.06, 0.08],
    "gamma": ["scale", "auto"],
}

API_TITLE = "AnomalyIQ API"
API_DESCRIPTION = (
    "Unsupervised anomaly detection for industrial equipment sensor readings."
)
API_VERSION = "1.0.0"
