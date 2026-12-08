"""Step 7: Generate an Evidently data drift report driven by settings in config.yaml."""

import json
import logging
from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
import pandas as pd

from machine_failure.config import get_feature_lists, load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _extract_drift_stats(snapshot_dict: dict) -> tuple[int, float]:
    """Read drifted column count and share from an Evidently snapshot dictionary."""
    for item in snapshot_dict.get("metrics", []):
        if str(item.get("metric_name", "")).startswith("DriftedColumnsCount"):
            value = item.get("value", {})
            return int(value.get("count", 0)), round(float(value.get("share", 0.0)), 4)
    return 0, 0.0


def run_monitoring(
    current_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    html_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    drift_share: float | None = None,
) -> dict:
    """Compare live/batch features against training baseline and save HTML + JSON reports."""
    config = load_config()
    mon_cfg = config.get("monitoring", {})
    cat_cols, num_cols = get_feature_lists(config)
    feature_cols = cat_cols + num_cols

    reference_path = reference_path or (Path(config["data"]["processed_dir"]) / "train.csv")
    current_path = current_path or mon_cfg.get("inference_log_path", "data/monitoring/inference_logs.csv")
    html_path = html_path or mon_cfg.get("html_report_path", "reports/monitoring_report.html")
    summary_path = summary_path or mon_cfg.get("summary_path", "reports/monitoring_summary.json")
    share_limit = float(drift_share if drift_share is not None else mon_cfg.get("drift_share", 0.5))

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

    report = Report([DataSummaryPreset(), DataDriftPreset(drift_share=share_limit)])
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
        "dataset_drift_detected": drifted_share >= share_limit,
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
