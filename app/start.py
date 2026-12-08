"""Startup helper for container/Render deployments (bootstraps model if missing)."""

import os
import subprocess
import sys

from machine_failure.config import load_config, resolve_path


def start_api() -> None:
    model_path = resolve_path(load_config()["model"]["artifact_path"])

    # Train the model in short-lived subprocesses so memory is freed before serving
    if not model_path.exists():
        for module in (
            "machine_failure.step1_ingest",
            "machine_failure.step3_split",
            "machine_failure.step5_train",
        ):
            subprocess.run([sys.executable, "-m", module], check=True)

    port = os.environ.get("PORT", "8000")
    os.execv(
        sys.executable,
        [sys.executable, "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", port],
    )


def start_ui() -> None:
    port = os.environ.get("PORT", "8501")
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/ui.py",
            "--server.address=0.0.0.0",
            f"--server.port={port}",
            "--server.headless=true",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
        ],
    )


if __name__ == "__main__":
    service = sys.argv[1] if len(sys.argv) > 1 else "api"
    if service == "api":
        start_api()
    elif service == "ui":
        start_ui()
    else:
        raise ValueError(f"Unknown service '{service}'. Expected 'api' or 'ui'.")
