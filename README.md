# Machine Failure Prediction (AI4I 2020)

End-to-end machine learning project that predicts industrial machine failures before they happen using sensor telemetry from the UCI AI4I 2020 Predictive Maintenance dataset.

## Live Demo

- Web App (Streamlit): https://machine-failure-ui.onrender.com
- API Docs (FastAPI Swagger): https://machine-failure-api-baek.onrender.com/docs
- API Health Check: https://machine-failure-api-baek.onrender.com/health

Note: Hosted on Render free tier. If a service has been idle for 15 minutes, the first request can take 30 to 60 seconds while the container wakes up.

## Problem Statement

Unplanned equipment downtime is expensive, and in real factory environments machine failures are rare (around 3.4% of rows in this dataset). A simple accuracy metric is misleading here, and several columns in the raw dataset (`UID`, `Product ID`, and the failure-type flags `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) either carry no predictive signal or leak the target directly.

This project solves that problem by:
- Removing identifier and target-leaking columns at ingestion time.
- Enforcing strict schema and physical sanity checks (`process_temperature > air_temperature`) before splitting or training.
- Using a stratified 70/15/15 split (`train`, `val`, `test`) so rare failure cases keep the same proportion across every split.
- Building all preprocessing (missing-value imputation, physics feature engineering, and one-hot encoding) inside a single `scikit-learn` pipeline so training and live serving run identical transformations.
- Tuning the classification decision threshold (`0.5359`) on validation PR-AUC rather than using a default `0.5` cutoff.
- Monitoring live production feature drift against the training distribution with Evidently.

## Solution Architecture and Flow

The project is split into three connected layers: an offline training pipeline (DVC + MLflow), an online serving layer (FastAPI + Streamlit in Docker), and post-deployment drift monitoring (Evidently).

```text
UCI Dataset (id=601)
   |
   v
step1_ingest.py  ---> data/raw/ai4i_2020_raw.csv
   |
   v
step2_validate.py (Pandera schema checks)
   |
   v
step3_split.py   ---> data/processed/{train,val,test}.csv
   |
   v
step4_features.py + step5_train.py
   |-- logs params, metrics, and model to MLflow (sqlite:///mlflow.db)
   |-- saves metrics to reports/metrics.json
   |-- saves pipeline + threshold bundle to models/predictive_maintenance_pipeline.joblib
   |
   v
step6_predict.py (shared validation + inference + logging)
   |-- imported by app/api.py (FastAPI: /, /health, /predict, /predict/batch)
   |-- called by app/ui.py (Streamlit dashboard -> FastAPI)
   |-- appends live requests to data/monitoring/inference_logs.csv
   |
   v
step7_monitor.py (Evidently drift check: train.csv vs inference_logs.csv)
   |-- writes reports/monitoring_report.html and reports/monitoring_summary.json
```

How the pieces connect:
- `configs/config.yaml` and `src/machine_failure/config.py` act as the central configuration source for paths, active features, `enable_physics`, split ratios, model hyperparameters, tuned threshold, monitoring settings, and MLflow URIs.
- `dvc.yaml` and `dvc.lock` wire `step1_ingest.py` through `step5_train.py` into a reproducible 4-stage DAG (`ingest -> validate -> split -> train`).
- `step2_validate.py` builds strict (`allow_nulls=False`) and inference (`allow_nulls=True`) schemas dynamically from active features in `config.yaml`, allowing `SimpleImputer` inside the saved pipeline to fill missing sensor readings.
- `app/api.py` loads `models/predictive_maintenance_pipeline.joblib` at startup, validates JSON structure via Pydantic, passes records to `step6_predict.py`, and returns probability, binary prediction (`0` or `1`), and risk level (`LOW`, `MEDIUM`, `HIGH`).
- `app/ui.py` queries `/health` for active `feature_cols` (falling back to `config.yaml`) and adapts both the Single Check form and Batch CSV checks automatically (`API_URL` defaults to `http://127.0.0.1:8000` locally or `http://api:8000` inside Docker Compose).
- `tests/` runs fast automated checks in CI (`.github/workflows/ci.yaml`) using an in-memory pipeline fixture so GitHub Actions does not depend on gitignored data or model binaries.

## Tech Stack

- **Language and Packaging:** Python 3.13, `uv`, `hatchling`
- **Data and Validation:** `ucimlrepo`, `pandas`, `numpy`, `pandera`
- **Modeling and Pipelines:** `scikit-learn`, `joblib`
- **Pipeline and Experiment Tracking:** `dvc`, `mlflow` (SQLite backend)
- **API and Frontend:** `fastapi`, `uvicorn`, `pydantic`, `streamlit`, `requests`
- **Monitoring:** `evidently`
- **Testing, CI and Deployment:** `pytest`, `httpx2`, GitHub Actions, Docker, Docker Compose, Render

## Pipeline Stages

1. **Ingestion (`src/machine_failure/step1_ingest.py`)**
   Fetches UCI dataset `601` with retry logic, renames columns to snake_case, drops IDs and `TWF`..`RNF` leakage columns, validates 10,000 rows, and writes `data/raw/ai4i_2020_raw.csv`.
2. **Validation (`src/machine_failure/step2_validate.py`)**
   Builds schemas dynamically for whichever features are active in `config.yaml`, covering machine type (`L`, `M`, `H`), temperature ranges, positive rotational speed, non-negative torque and tool wear, and `process_temperature > air_temperature`.
3. **Splitting (`src/machine_failure/step3_split.py`)**
   Creates stratified splits in `data/processed/`: `train.csv` (7,000 rows), `val.csv` (1,500 rows), and `test.csv` (1,500 rows).
4. **Feature Engineering (`src/machine_failure/step4_features.py`)**
   Constructs a `ColumnTransformer` + `Pipeline` that imputes missing categorical values (most frequent) and numeric values (median), conditionally builds domain physics features (`temp_diff`, `power_w`, `wear_torque`) when enabled and source columns exist, and one-hot encodes categorical columns.
5. **Training (`src/machine_failure/step5_train.py`)**
   Fits a `RandomForestClassifier` (`n_estimators=300`, `max_depth=12`, `class_weight="balanced_subsample"`), evaluates validation and test sets at threshold `0.5359`, logs the run to MLflow, writes `reports/metrics.json`, and saves the model bundle.
6. **Inference and Serving (`src/machine_failure/step6_predict.py`, `app/api.py`, `app/ui.py`)**
   Runs validated predictions for live API calls (logging inputs and outputs to `data/monitoring/inference_logs.csv`) and standalone batch scoring on `test.csv`.
7. **Drift Monitoring (`src/machine_failure/step7_monitor.py`)**
   Runs Evidently `DataSummaryPreset` and `DataDriftPreset` comparing `data/processed/train.csv` against `data/monitoring/inference_logs.csv`, exporting `reports/monitoring_report.html` and `reports/monitoring_summary.json`.

## Current Model Performance

From `reports/metrics.json` at decision threshold `0.5359`:

| Split | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Validation | 0.8458 | 0.9503 | 0.8571 | 0.9750 | 0.7647 |
| Test | 0.9449 | 0.9887 | 0.9149 | 1.0000 | 0.8431 |

## Project Structure

```text
Machine_Failure/
|-- .github/workflows/
|   `-- ci.yaml                      # Runs uv sync --locked and pytest on push/PR
|-- app/
|   |-- api.py                       # FastAPI service (/, /health, /predict, /predict/batch)
|   |-- start.py                     # Container/Render startup script
|   `-- ui.py                        # Streamlit web interface
|-- configs/
|   `-- config.yaml                  # Central config: features, physics toggle, split, model, monitoring, MLflow
|-- data/
|   |-- monitoring/                  # Live inference logs (ignored by Git/DVC)
|   |-- notebook_data/               # Cleaned notebook export (ignored by Git/DVC)
|   |-- processed/                   # train/val/test CSVs (generated by DVC, ignored by Git)
|   `-- raw/                         # ai4i_2020_raw.csv (generated by DVC, ignored by Git)
|-- models/                          # Saved joblib pipeline bundle (ignored binary + .gitkeep)
|-- reports/
|   |-- metrics.json                 # DVC-tracked validation and test metrics
|   `-- monitoring_summary.json      # Latest Evidently drift summary
|-- src/machine_failure/
|   |-- notebooks/                   # EDA and experimentation notebooks
|   |-- config.py                    # YAML loader and project-root path helper
|   |-- step1_ingest.py
|   |-- step2_validate.py
|   |-- step3_split.py
|   |-- step4_features.py
|   |-- step5_train.py
|   |-- step6_predict.py
|   `-- step7_monitor.py
|-- tests/
|   |-- conftest.py
|   |-- test_api.py
|   |-- test_pipeline.py
|   `-- test_validation.py
|-- Dockerfile
|-- docker-compose.yml
|-- dvc.yaml
|-- dvc.lock
|-- pyproject.toml
|-- render.yaml
`-- requirements.txt
```

## Setup and Usage

### 1. Install dependencies

```bash
uv sync --link-mode=copy
```

### 2. Run the training pipeline with DVC

```bash
uv run dvc repro
```

### 3. View experiment runs in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Start the prediction API and Streamlit UI locally

Terminal 1 (FastAPI):

```bash
uv run uvicorn app.api:app --reload
```

Terminal 2 (Streamlit):

```bash
uv run streamlit run app/ui.py
```

API interactive docs are available at `http://127.0.0.1:8000/docs` and the UI runs at `http://localhost:8501`.

### 5. Run Evidently drift monitoring

After sending predictions through the API/UI so `data/monitoring/inference_logs.csv` exists:

```bash
uv run python -m machine_failure.step7_monitor
```

### 6. Run automated tests

```bash
uv run pytest -v
```

### 7. Run with Docker Compose

Make sure `models/predictive_maintenance_pipeline.joblib` has been generated via `uv run dvc repro`, then start both containers:

```bash
docker compose up --build
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

### 8. Deploy on Render

Connect your GitHub repository in Render as a **Blueprint** using `render.yaml`:
- `machine-failure-api` builds from `Dockerfile`, trains the pipeline on first boot if the `.joblib` artifact is absent, and serves FastAPI with `/health` checks.
- `machine-failure-ui` runs Streamlit; set its `API_URL` environment variable to the deployed `https://machine-failure-api...onrender.com` URL.
