"""Step 4: Build the leakage-free preprocessing pipeline (imputation, physics features, encoding)."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from machine_failure.config import load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

PHYSICS_COLS = ["temp_diff", "power_w", "wear_torque"]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain physics features inside the pipeline to prevent training-serving skew."""
    out = df.copy()
    out["temp_diff"] = out["process_temperature"] - out["air_temperature"]
    out["power_w"] = out["torque"] * (out["rotational_speed"] * 2.0 * np.pi / 60.0)
    out["wear_torque"] = out["tool_wear"] * out["torque"]
    return out


def _physics_feature_names(_transformer, input_features):
    """Return output column names after adding physics features."""
    return list(input_features) + PHYSICS_COLS


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> Pipeline:
    """Create a scikit-learn preprocessing Pipeline: impute -> physics features -> encode."""
    # Step 1: Fill missing values before computing physics features (mode for text, median for numbers)
    imputer = ColumnTransformer(
        transformers=[
            ("cat", SimpleImputer(strategy="most_frequent"), categorical_cols),
            ("num", SimpleImputer(strategy="median"), numeric_cols),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    # Step 2: Add domain physics features
    physics = FunctionTransformer(
        add_physics_features,
        validate=False,
        feature_names_out=_physics_feature_names,
    )

    # Step 3: One-hot encode categoricals and pass through all numeric + physics features
    all_numeric_cols = list(numeric_cols) + PHYSICS_COLS
    encoder = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            ("num", "passthrough", all_numeric_cols),
        ],
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("imputer", imputer),
            ("physics", physics),
            ("encoder", encoder),
        ]
    )


if __name__ == "__main__":
    config = load_config()
    train_path = resolve_path(config["data"]["processed_dir"]) / "train.csv"
    train_df = pd.read_csv(train_path)

    cat_cols = config["features"]["categorical_cols"]
    num_cols = config["features"]["numeric_cols"]
    preprocessor = build_preprocessor(cat_cols, num_cols)

    X_train = train_df[cat_cols + num_cols]
    X_transformed = preprocessor.fit_transform(X_train)
    logging.info("Transformed train shape: %s | features: %s", X_transformed.shape, list(preprocessor.get_feature_names_out()))
