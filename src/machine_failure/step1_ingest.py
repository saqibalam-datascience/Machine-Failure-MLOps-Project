"""Step 1: Fetch the AI4I 2020 dataset from UCI, clean columns, validate, and save to CSV."""

import logging
import time

import pandas as pd
from ucimlrepo import fetch_ucirepo

from machine_failure.config import get_feature_lists, load_config, resolve_path
from machine_failure.step2_validate import validate_raw_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

COLUMN_RENAME_MAP = {
    "Type": "type",
    "Air temperature": "air_temperature",
    "Process temperature": "process_temperature",
    "Rotational speed": "rotational_speed",
    "Torque": "torque",
    "Tool wear": "tool_wear",
    "Machine failure": "machine_failure",
}


def fetch_dataset(uci_id: int, retries: int = 3):
    """Fetch dataset from UCI with simple retries in case of a network timeout."""
    for attempt in range(1, retries + 1):
        try:
            logging.info("Fetching UCI dataset id=%s (attempt %s/%s)...", uci_id, attempt, retries)
            return fetch_ucirepo(id=uci_id)
        except Exception as err:
            logging.warning("Attempt %s failed: %s", attempt, err)
            if attempt == retries:
                raise
            time.sleep(2)


def ingest_data():
    """Download, clean, validate, and save the raw dataset."""
    config = load_config()
    raw_path = resolve_path(config["data"]["raw_path"])
    expected_rows = config["data"]["expected_rows"]
    target_col = config["data"]["target_col"]
    cat_cols, num_cols = get_feature_lists(config)
    feature_cols = cat_cols + num_cols

    dataset = fetch_dataset(config["data"]["uci_id"])

    # Keep only active physical features and the binary target (drop IDs and TWF..RNF)
    df = pd.concat([dataset.data.features, dataset.data.targets[["Machine failure"]]], axis=1)
    rename_map = {**COLUMN_RENAME_MAP, "Machine failure": target_col}
    df = df.rename(columns=rename_map)
    df = df[feature_cols + [target_col]].copy()
    if "type" in df.columns:
        df["type"] = df["type"].astype(str).str.strip()

    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}.")

    # Enforce Pandera data contract before writing to disk
    df = validate_raw_data(df)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    logging.info("Saved %s (%s rows, failure rate: %.2f%%)", raw_path, len(df), df[target_col].mean() * 100)
    return raw_path


if __name__ == "__main__":
    ingest_data()
