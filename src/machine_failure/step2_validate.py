"""Step 2: Pandera validation schemas driven by active features in config.yaml."""

import logging

import pandas as pd
import pandera.pandas as pa

from machine_failure.config import get_feature_lists, load_config, resolve_path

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


def _build_column_rules(allow_nulls: bool) -> dict[str, pa.Column]:
    """Column-level Pandera rules for supported AI4I sensor features."""
    count_dtype = float if allow_nulls else int
    return {
        "type": pa.Column(str, pa.Check.isin(ALLOWED_TYPES), nullable=allow_nulls),
        "air_temperature": pa.Column(float, pa.Check.in_range(250.0, 350.0), nullable=allow_nulls),
        "process_temperature": pa.Column(float, pa.Check.in_range(250.0, 360.0), nullable=allow_nulls),
        "rotational_speed": pa.Column(count_dtype, pa.Check.gt(0), nullable=allow_nulls),
        "torque": pa.Column(float, pa.Check.ge(0.0), nullable=allow_nulls),
        "tool_wear": pa.Column(count_dtype, pa.Check.ge(0), nullable=allow_nulls),
    }


def get_active_feature_cols(config: dict | None = None) -> list[str]:
    """Read active categorical and numeric feature names from config.yaml."""
    cat_cols, num_cols = get_feature_lists(config)
    return cat_cols + num_cols


def get_feature_schema(
    allow_nulls: bool = False,
    feature_cols: list[str] | None = None,
) -> pa.DataFrameSchema:
    """Build validation schema dynamically for the selected features."""
    active_cols = feature_cols if feature_cols is not None else get_active_feature_cols()
    all_rules = _build_column_rules(allow_nulls=allow_nulls)
    columns = {col: all_rules[col] for col in active_cols if col in all_rules}
    if not columns:
        raise ValueError("At least one valid feature column must be enabled in config.yaml.")

    checks = [pa.Check(lambda df: len(df) > 0, error="DataFrame cannot be empty.")]
    if {"air_temperature", "process_temperature"}.issubset(columns):
        checks.append(
            pa.Check(check_temp_invariant, error="process_temperature must exceed air_temperature.")
        )

    return pa.DataFrameSchema(columns=columns, checks=checks, strict=True, coerce=True)


def get_raw_schema(
    feature_cols: list[str] | None = None,
    target_col: str | None = None,
) -> pa.DataFrameSchema:
    """Build strict raw-data schema (active features + binary target)."""
    cfg = load_config()
    target = target_col or cfg["data"]["target_col"]
    cols = feature_cols if feature_cols is not None else get_active_feature_cols(cfg)

    return get_feature_schema(allow_nulls=False, feature_cols=cols).add_columns(
        {target: pa.Column(int, pa.Check.isin([0, 1]), nullable=False)}
    )


def validate_raw_data(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Validate raw dataset against active features and binary target."""
    schema = get_raw_schema(feature_cols=feature_cols, target_col=target_col)
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        logging.error("Raw data validation failed:\n%s", err.failure_cases)
        raise


def validate_features(
    df: pd.DataFrame,
    allow_nulls: bool = False,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Validate feature-only DataFrame before prediction."""
    schema = get_feature_schema(allow_nulls=allow_nulls, feature_cols=feature_cols)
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
