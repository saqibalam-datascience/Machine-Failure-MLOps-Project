"""Step 7: Generate an Evidently data drift report comparing inference logs to training data."""

import json
import logging
from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
import pandas as pd

from machine_failure.config import load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

DEFAULT_CURRENT_PATH = "data/monitoring/inference_logs.csv"
DEFAULT_HTML_PATH = "reports/monitoring_report.html"
DEFAULT_SUMMARY_PATH = "reports/monitoring_summary.json"


def _extract_drift_stats(snapshot_dict: dict) -> tuple[int, float]:
    """Read drifted column count and share from an Evidently snapshot dictionary."""
    for item in snapshot_dict.get("metrics", []):
        if str(item.get("metric_name", "")).startswith("DriftedColumnsCount"):
            value = item.get("value", {})
            return int(value.get("count", 0)), round(float(value.get("share", 0.0)), 4)
    return 0, 0.0


def run_monitoring(
    current_path: str | Path = DEFAULT_CURRENT_PATH,
    reference_path: str | Path | None = None,
    html_path: str | Path = DEFAULT_HTML_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
    drift_share: float = 0.5,
) -> dict:
    """Compare live/batch features against training baseline and save HTML + JSON reports."""
    config = load_config()
    feature_cols = config["features"]["categorical_cols"] + config["features"]["numeric_cols"]

    if reference_path is None:
        reference_path = Path(config["data"]["processed_dir"]) / "train.csv"

    ref_file = resolve_path(reference_path)
    cur_file = resolve_path(current_path)

    if not ref_file.exists():
        raise FileNotFoundError(f"Reference data not found at {ref_file}. Run step3_split.py first.")
    if not cur_file.exists():
        raise FileNotFoundError(f"Current inference data not found at {cur_file}. Run API predictions first.")

    ref_df = pd.read_csv(ref_file)[feature_cols]
    cur_raw = pd.read_csv(cur_file)
    if cur_raw.empty:
        raise ValueError(f"Inference log at {cur_file} is empty.")
    cur_df = cur_raw[feature_cols]

    report = Report([DataSummaryPreset(), DataDriftPreset(drift_share=drift_share)])
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)

    html_file = resolve_path(html_path)
    html_file.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_file))

    drifted_count, drifted_share = _extract_drift_stats(snapshot.dict())
    summary = {
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": drifted_share,
        "dataset_drift_detected": drifted_share >= drift_share,
        "html_report": str(html_path),
    }
    if "prediction" in cur_raw.columns:
        summary["predicted_failure_rate"] = round(float(cur_raw["prediction"].mean()), 4)

    summary_file = resolve_path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logging.info("Saved HTML report -> %s", html_file)
    logging.info("Monitoring summary: %s", summary)
    return summary


if __name__ == "__main__":
    run_monitoring()
