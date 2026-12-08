"""Tests for Pandera validation rules in step2_validate.py."""

import pandas as pd
import pandera.pandas as pa
import pytest

from machine_failure.step2_validate import (
    get_active_feature_cols,
    validate_features,
    validate_raw_data,
)

SAMPLE_ROW = {
    "type": "M",
    "air_temperature": 298.9,
    "process_temperature": 310.6,
    "rotational_speed": 1679,
    "torque": 35.8,
    "tool_wear": 14,
}
ALL_COLS = list(SAMPLE_ROW.keys())


def _active_sample() -> dict:
    """Build a sample row containing only the features currently enabled in config.yaml."""
    return {col: SAMPLE_ROW[col] for col in get_active_feature_cols()}


def test_raw_data_valid_and_null_rejected():
    valid_row = _active_sample()
    valid_row["machine_failure"] = 0
    assert len(validate_raw_data(pd.DataFrame([valid_row]))) == 1

    null_row = valid_row.copy()
    first_feature = get_active_feature_cols()[0]
    null_row[first_feature] = None
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw_data(pd.DataFrame([null_row]))


def test_inference_allows_missing_values():
    row = _active_sample()
    first_feature = get_active_feature_cols()[0]
    row[first_feature] = None

    df = validate_features(pd.DataFrame([row]), allow_nulls=True)
    assert len(df) == 1


def test_temp_invariant_fails_when_air_exceeds_process():
    row = SAMPLE_ROW.copy()
    row["air_temperature"] = 312.0
    row["process_temperature"] = 310.0

    with pytest.raises(pa.errors.SchemaErrors):
        validate_features(pd.DataFrame([row]), allow_nulls=True, feature_cols=ALL_COLS)


def test_invalid_values_and_extra_column_rejected():
    bad_type = SAMPLE_ROW.copy()
    bad_type["type"] = "X"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_features(pd.DataFrame([bad_type]), allow_nulls=True, feature_cols=ALL_COLS)

    neg_torque = SAMPLE_ROW.copy()
    neg_torque["torque"] = -5.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_features(pd.DataFrame([neg_torque]), allow_nulls=True, feature_cols=ALL_COLS)

    extra_col = SAMPLE_ROW.copy()
    extra_col["UID"] = 1
    with pytest.raises(pa.errors.SchemaErrors):
        validate_features(pd.DataFrame([extra_col]), allow_nulls=True, feature_cols=ALL_COLS)


def test_schema_adapts_when_feature_is_removed():
    subset_cols = ["type", "air_temperature", "process_temperature", "rotational_speed", "torque"]
    row = {col: SAMPLE_ROW[col] for col in subset_cols}

    df = validate_features(pd.DataFrame([row]), allow_nulls=True, feature_cols=subset_cols)
    assert list(df.columns) == subset_cols
