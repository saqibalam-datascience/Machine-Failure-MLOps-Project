"""Step 2: Pandera validation schemas for raw data and inference inputs."""

import logging

import pandas as pd
import pandera.pandas as pa

from machine_failure.config import load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

ALLOWED_TYPES = ["L", "M", "H"]


def check_temp_invariant(df: pd.DataFrame) -> bool:
    """Check that process_temperature > air_temperature when both values exist."""
    if "process_temperature" not in df.columns or "air_temperature" not in df.columns:
        return True

    pairs = df[["process_temperature", "air_temperature"]].dropna()
    if pairs.empty:
        return True

    return bool((pairs["process_temperature"] > pairs["air_temperature"]).all())


def get_feature_schema(allow_nulls: bool = False) -> pa.DataFrameSchema:
    """Build schema for the 6 input features (strict for training, null-tolerant for API)."""
    count_dtype = float if allow_nulls else int

    return pa.DataFrameSchema(
        columns={
            "type": pa.Column(str, pa.Check.isin(ALLOWED_TYPES), nullable=allow_nulls),
            "air_temperature": pa.Column(float, pa.Check.in_range(250.0, 350.0), nullable=allow_nulls),
            "process_temperature": pa.Column(float, pa.Check.in_range(250.0, 360.0), nullable=allow_nulls),
            "rotational_speed": pa.Column(count_dtype, pa.Check.gt(0), nullable=allow_nulls),
            "torque": pa.Column(float, pa.Check.ge(0.0), nullable=allow_nulls),
            "tool_wear": pa.Column(count_dtype, pa.Check.ge(0), nullable=allow_nulls),
        },
        checks=[
            pa.Check(lambda df: len(df) > 0, error="DataFrame cannot be empty."),
            pa.Check(check_temp_invariant, error="process_temperature must exceed air_temperature."),
        ],
        strict=True,
        coerce=True,
    )


RAW_DATA_SCHEMA = get_feature_schema(allow_nulls=False).add_columns(
    {"machine_failure": pa.Column(int, pa.Check.isin([0, 1]), nullable=False)}
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw dataset (6 features + binary target)."""
    try:
        return RAW_DATA_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        logging.error("Raw data validation failed:\n%s", err.failure_cases)
        raise


def validate_features(df: pd.DataFrame, allow_nulls: bool = False) -> pd.DataFrame:
    """Validate feature-only DataFrame before prediction."""
    schema = get_feature_schema(allow_nulls=allow_nulls)
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        logging.error("Feature validation failed:\n%s", err.failure_cases)
        raise


if __name__ == "__main__":
    config = load_config()
    raw_path = resolve_path(config["data"]["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found at {raw_path}. Run step1_ingest.py first.")

    df = pd.read_csv(raw_path)
    df = validate_raw_data(df)
    logging.info("Validation passed for %s (%s rows).", raw_path, len(df))
