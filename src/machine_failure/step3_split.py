"""Step 3: Split validated raw data into stratified train, validation, and test CSVs."""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from machine_failure.config import load_config, resolve_path
from machine_failure.step2_validate import validate_raw_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def split_data():
    """Load raw data, split into train/val/test sets, and save to data/processed/."""
    config = load_config()
    raw_path = resolve_path(config["data"]["raw_path"])
    processed_dir = resolve_path(config["data"]["processed_dir"])
    target_col = config["data"]["target_col"]
    split_cfg = config["split"]

    df = validate_raw_data(pd.read_csv(raw_path))

    stratify_all = df[target_col] if split_cfg["stratify"] else None
    train_val_df, test_df = train_test_split(
        df, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"], stratify=stratify_all
    )

    val_ratio = split_cfg["val_size"] / (1.0 - split_cfg["test_size"])
    stratify_tv = train_val_df[target_col] if split_cfg["stratify"] else None
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_ratio, random_state=split_cfg["random_state"], stratify=stratify_tv
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = processed_dir / f"{name}.csv"
        part.to_csv(out_path, index=False)
        logging.info("Saved %s (%s rows, %.2f%% failures) -> %s", name, len(part), part[target_col].mean() * 100, out_path)

    return processed_dir


if __name__ == "__main__":
    split_data()
