"""Shared in-memory model fixture so tests run fast without disk data or .joblib files."""

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from machine_failure.step4_features import build_preprocessor


@pytest.fixture(scope="session")
def fitted_bundle():
    cat_cols = ["type"]
    num_cols = [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    ]
    feature_cols = cat_cols + num_cols

    # Small sample covering normal (0) and failure (1) cases across L/M/H types
    rows = [
        ("L", 298.0, 308.5, 1550, 40.0, 20, 0),
        ("M", 298.5, 309.0, 1600, 38.0, 40, 0),
        ("H", 299.0, 309.8, 1650, 35.0, 60, 0),
        ("L", 297.5, 308.2, 1500, 42.0, 80, 0),
        ("M", 299.2, 310.1, 1580, 39.0, 50, 0),
        ("H", 298.1, 309.0, 1700, 30.0, 30, 0),
        ("L", 303.2, 311.2, 1340, 55.0, 190, 1),
        ("M", 303.5, 311.5, 1310, 60.0, 210, 1),
        ("H", 302.8, 310.9, 1330, 58.0, 200, 1),
        ("L", 303.0, 311.0, 1320, 61.0, 220, 1),
        ("M", 302.9, 311.1, 1350, 56.0, 195, 1),
        ("H", 303.4, 311.3, 1300, 62.0, 215, 1),
    ]
    df = pd.DataFrame(rows, columns=feature_cols + ["machine_failure"])

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(cat_cols, num_cols)),
        ("model", RandomForestClassifier(n_estimators=10, random_state=42)),
    ])
    pipeline.fit(df[feature_cols], df["machine_failure"])

    return {
        "pipeline": pipeline,
        "threshold": 0.5,
        "feature_cols": feature_cols,
    }
