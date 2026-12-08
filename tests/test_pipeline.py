"""Tests for physics features, missing-value imputation, and predictions."""

import numpy as np
import pandas as pd
import pytest

from machine_failure.step4_features import add_physics_features
from machine_failure.step6_predict import get_risk_level, predict_records


def test_physics_features_math():
    df = pd.DataFrame([
        {
            "type": "M",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500.0,
            "torque": 40.0,
            "tool_wear": 10.0,
        }
    ])
    out = add_physics_features(df)

    assert out.loc[0, "temp_diff"] == pytest.approx(10.0)
    assert out.loc[0, "power_w"] == pytest.approx(40.0 * 1500.0 * 2.0 * np.pi / 60.0)
    assert out.loc[0, "wear_torque"] == pytest.approx(400.0)


def test_risk_levels():
    assert get_risk_level(0.75, 0.5) == "HIGH"
    assert get_risk_level(0.30, 0.5) == "MEDIUM"
    assert get_risk_level(0.10, 0.5) == "LOW"


def test_predict_with_valid_and_missing_sensors(fitted_bundle):
    records = [
        {
            "type": "M",
            "air_temperature": 298.9,
            "process_temperature": 310.6,
            "rotational_speed": 1679,
            "torque": 35.8,
            "tool_wear": 14,
        },
        {
            "type": None,
            "air_temperature": 303.2,
            "process_temperature": 311.2,
            "rotational_speed": 1340,
            "torque": None,
            "tool_wear": 190,
        },
    ]

    results = predict_records(records, bundle=fitted_bundle, log_predictions=False)

    assert len(results) == 2
    for item in results:
        assert 0.0 <= item["failure_probability"] <= 1.0
        assert item["prediction"] in (0, 1)
        assert item["risk_level"] in ("LOW", "MEDIUM", "HIGH")
