"""Step 4: Build the leakage-free preprocessing pipeline driven by active features in config.yaml."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from machine_failure.config import load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def get_physics_cols(numeric_cols: list[str], enable_physics: bool = True) -> list[str]:
    """Return physics features whose required input columns are active."""
    if not enable_physics:
        return []

    cols = set(numeric_cols)
    physics = []
    if {"process_temperature", "air_temperature"}.issubset(cols):
        physics.append("temp_diff")
    if {"torque", "rotational_speed"}.issubset(cols):
        physics.append("power_w")
    if {"tool_wear", "torque"}.issubset(cols):
        physics.append("wear_torque")
    return physics


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain physics features for whichever source columns exist."""
    out = df.copy()
    cols = set(out.columns)

    if {"process_temperature", "air_temperature"}.issubset(cols):
        out["temp_diff"] = out["process_temperature"] - out["air_temperature"]
    if {"torque", "rotational_speed"}.issubset(cols):
        out["power_w"] = out["torque"] * (out["rotational_speed"] * 2.0 * np.pi / 60.0)
    if {"tool_wear", "torque"}.issubset(cols):
        out["wear_torque"] = out["tool_wear"] * out["torque"]
    return out


def _physics_feature_names(_transformer, input_features):
    """Return output column names after adding active physics features."""
    return list(input_features) + get_physics_cols(list(input_features), enable_physics=True)


def build_preprocessor(
    categorical_cols: list[str],
    numeric_cols: list[str],
    enable_physics: bool = True,
) -> Pipeline:
    """Create preprocessing Pipeline: impute -> optional physics features -> encode."""
    imputer_parts = []
    if categorical_cols:
        imputer_parts.append(("cat", SimpleImputer(strategy="most_frequent"), categorical_cols))
    if numeric_cols:
        imputer_parts.append(("num", SimpleImputer(strategy="median"), numeric_cols))

    imputer = ColumnTransformer(
        transformers=imputer_parts,
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    steps = [("imputer", imputer)]

    physics_cols = get_physics_cols(numeric_cols, enable_physics=enable_physics)
    if physics_cols:
        steps.append(
            (
                "physics",
                FunctionTransformer(
                    add_physics_features,
                    validate=False,
                    feature_names_out=_physics_feature_names,
                ),
            )
        )

    encoder_parts = []
    if categorical_cols:
        encoder_parts.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
        )
    all_numeric_cols = list(numeric_cols) + physics_cols
    if all_numeric_cols:
        encoder_parts.append(("num", "passthrough", all_numeric_cols))

    encoder = ColumnTransformer(
        transformers=encoder_parts,
        verbose_feature_names_out=False,
    )
    steps.append(("encoder", encoder))

    return Pipeline(steps=steps)


if __name__ == "__main__":
    config = load_config()
    train_path = resolve_path(config["data"]["processed_dir"]) / "train.csv"
    train_df = pd.read_csv(train_path)

    cat_cols = config["features"]["categorical_cols"]
    num_cols = config["features"]["numeric_cols"]
    enable_physics = config["features"].get("enable_physics", True)
    preprocessor = build_preprocessor(cat_cols, num_cols, enable_physics=enable_physics)

    X_train = train_df[cat_cols + num_cols]
    preprocessor.fit_transform(X_train)
    logging.info("Features built: %s", list(preprocessor.get_feature_names_out()))
