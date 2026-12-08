"""Tests for physics features, missing-value imputation, and predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from machine_failure import step6_predict
from machine_failure.step4_features import add_physics_features, build_preprocessor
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


def test_pipeline_works_without_tool_wear():
    cat_cols = ["type"]
    num_cols = ["air_temperature", "process_temperature", "rotational_speed", "torque"]
    cols = cat_cols + num_cols

    train_df = pd.DataFrame(
        [
            ("L", 298.0, 308.5, 1550, 40.0, 0),
            ("M", 299.0, 309.5, 1600, 38.0, 0),
            ("L", 303.0, 311.0, 1320, 60.0, 1),
            ("M", 303.5, 311.5, 1300, 62.0, 1),
        ],
        columns=cols + ["machine_failure"],
    )

    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(cat_cols, num_cols, enable_physics=True)),
            ("model", RandomForestClassifier(n_estimators=5, random_state=42)),
        ]
    )
    pipe.fit(train_df[cols], train_df["machine_failure"])

    bundle = {
        "pipeline": pipe,
        "threshold": 0.5,
        "feature_cols": cols,
        "categorical_cols": cat_cols,
    }
    results = predict_records(
        [
            {
                "type": "M",
                "air_temperature": 298.9,
                "process_temperature": 310.6,
                "rotational_speed": 1650,
                "torque": None,
                "tool_wear": 99,
            }
        ],
        bundle=bundle,
        log_predictions=False,
    )
    assert len(results) == 1
    assert results[0]["prediction"] in (0, 1)


def test_log_inference_rotates_on_schema_change(tmp_path, monkeypatch):
    log_file = tmp_path / "inference_logs.csv"
    monkeypatch.setattr(step6_predict, "INFERENCE_LOG_PATH", str(log_file))

    df6 = pd.DataFrame([{"type": "M", "air_temperature": 298.9, "torque": 35.8}])
    step6_predict.log_inference(df6, [0.1], [0])

    df5 = pd.DataFrame([{"air_temperature": 298.9, "torque": 35.8}])
    step6_predict.log_inference(df5, [0.2], [0])

    assert (tmp_path / "inference_logs_previous.csv").exists()
    latest = pd.read_csv(log_file)
    assert "type" not in latest.columns
    assert len(latest) == 1
