"""Synthetic industrial sensor dataset generator.

Produces a reproducible stream of multi-sensor readings for one piece of
rotating equipment (e.g. a pump or motor), with injected anomalous episodes
representing realistic fault modes: overheating, bearing wear, pressure
loss, a stalling drive and a stuck sensor.

Ground-truth labels (`is_anomaly`, `anomaly_type`) are written to the CSV
for evaluation only. They must never be used as model input features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    ANOMALY_FRACTION,
    ANOMALY_TYPES,
    DATASET_PATH,
    N_SAMPLES,
    NORMAL_PARAMS,
    RANDOM_SEED,
    SENSOR_COLUMNS,
)


def _clip(values: np.ndarray, name: str) -> np.ndarray:
    bounds = NORMAL_PARAMS[name]
    return np.clip(values, bounds["min"], bounds["max"])


def _simulate_normal_stream(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate correlated, mildly autocorrelated normal sensor behaviour."""
    data: dict[str, np.ndarray] = {}

    # Slow-moving operating load profile (shift-based duty cycle).
    load_base = 70 + 15 * np.sin(np.linspace(0, 6 * np.pi, n))
    load_noise = rng.normal(0, NORMAL_PARAMS["operating_load_pct"]["std"], n)
    load = _clip(load_base + load_noise, "operating_load_pct")
    data["operating_load_pct"] = load

    # Speed tracks load with its own noise.
    speed_mean = NORMAL_PARAMS["rotational_speed_rpm"]["mean"]
    speed = speed_mean * (0.6 + 0.4 * load / 100.0)
    speed += rng.normal(0, NORMAL_PARAMS["rotational_speed_rpm"]["std"], n)
    data["rotational_speed_rpm"] = _clip(speed, "rotational_speed_rpm")

    # Temperature rises gently with load, with thermal inertia (AR(1)).
    temp = np.zeros(n)
    temp_target = NORMAL_PARAMS["temperature_c"]["mean"] + 0.15 * (load - 70)
    temp[0] = temp_target[0]
    phi = 0.85
    for i in range(1, n):
        temp[i] = (
            phi * temp[i - 1]
            + (1 - phi) * temp_target[i]
            + rng.normal(0, NORMAL_PARAMS["temperature_c"]["std"] * 0.4)
        )
    data["temperature_c"] = _clip(temp, "temperature_c")

    # Vibration correlates weakly with speed.
    vib_mean = NORMAL_PARAMS["vibration_mm_s"]["mean"]
    vib = vib_mean * (0.8 + 0.4 * speed / speed_mean)
    vib += rng.normal(0, NORMAL_PARAMS["vibration_mm_s"]["std"], n)
    data["vibration_mm_s"] = _clip(vib, "vibration_mm_s")

    # Pressure inversely tracks load slightly (system backpressure).
    pressure_mean = NORMAL_PARAMS["pressure_bar"]["mean"]
    pressure = pressure_mean + 0.01 * (70 - load)
    pressure += rng.normal(0, NORMAL_PARAMS["pressure_bar"]["std"], n)
    data["pressure_bar"] = _clip(pressure, "pressure_bar")

    return pd.DataFrame(data)[SENSOR_COLUMNS]


def _inject_anomalies(
    df: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    n = len(df)
    is_anomaly = np.zeros(n, dtype=int)
    anomaly_type = ["normal"] * n

    n_anomalous = int(n * ANOMALY_FRACTION)
    types = list(ANOMALY_TYPES.keys())
    weights = np.array(list(ANOMALY_TYPES.values()))
    weights = weights / weights.sum()

    # Anomalies occur in short episodes (3-15 consecutive readings) rather
    # than isolated points, which better matches real equipment faults.
    covered = 0
    attempts = 0
    used_mask = np.zeros(n, dtype=bool)
    while covered < n_anomalous and attempts < n_anomalous * 20:
        attempts += 1
        episode_len = int(rng.integers(3, 16))
        start = int(rng.integers(50, n - episode_len - 1))
        span = slice(start, start + episode_len)
        if used_mask[span].any():
            continue
        used_mask[span] = True
        a_type = rng.choice(types, p=weights)
        df = _apply_fault(df, span, a_type, rng)
        is_anomaly[span] = 1
        for i in range(start, start + episode_len):
            anomaly_type[i] = a_type
        covered += episode_len

    return df, is_anomaly, anomaly_type


def _apply_fault(
    df: pd.DataFrame, span: slice, a_type: str, rng: np.random.Generator
) -> pd.DataFrame:
    df = df.copy()
    if a_type == "overheat_spike":
        bump = rng.uniform(25, 45)
        df.loc[df.index[span], "temperature_c"] += bump
        df.loc[df.index[span], "vibration_mm_s"] *= rng.uniform(1.1, 1.3)
    elif a_type == "bearing_wear_vibration":
        bump = rng.uniform(4, 9)
        df.loc[df.index[span], "vibration_mm_s"] += bump
        df.loc[df.index[span], "temperature_c"] += rng.uniform(3, 8)
    elif a_type == "pressure_drop":
        drop = rng.uniform(3, 6)
        df.loc[df.index[span], "pressure_bar"] -= drop
    elif a_type == "speed_stall":
        factor = rng.uniform(0.3, 0.55)
        df.loc[df.index[span], "rotational_speed_rpm"] *= factor
        df.loc[df.index[span], "vibration_mm_s"] *= rng.uniform(1.2, 1.6)
    elif a_type == "sensor_stuck":
        # Sensor freezes at its last good value (zero variance plateau).
        col = rng.choice(["temperature_c", "pressure_bar", "vibration_mm_s"])
        start = df.index[span.start]
        frozen_value = df.loc[start, col]
        df.loc[df.index[span], col] = frozen_value

    for col in SENSOR_COLUMNS:
        df.loc[df.index[span], col] = _clip(
            df.loc[df.index[span], col].to_numpy(), col
        )
    return df


def generate_dataset(
    n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _simulate_normal_stream(n_samples, rng)
    df, is_anomaly, anomaly_type = _inject_anomalies(df, rng)

    timestamps = pd.date_range("2026-01-01", periods=n_samples, freq="5min")
    df.insert(0, "timestamp", timestamps)
    df.insert(1, "equipment_id", "PUMP-07")
    df["is_anomaly"] = is_anomaly
    df["anomaly_type"] = anomaly_type
    return df


def main() -> None:
    df = generate_dataset()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    rate = df["is_anomaly"].mean()
    print(f"Wrote {len(df)} rows to {DATASET_PATH} ({rate:.2%} anomalous)")
    print(df["anomaly_type"].value_counts())


if __name__ == "__main__":
    main()
