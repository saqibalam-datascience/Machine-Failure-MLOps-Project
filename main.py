"""Entry-point helper showing the main project commands."""


def main():
    print("Machine Failure MLOps Project")
    print("  Train pipeline : uv run dvc repro")
    print("  Start API      : uv run uvicorn app.api:app --reload")
    print("  Start UI       : uv run streamlit run app/ui.py")
    print("  Drift report   : uv run python -m machine_failure.step7_monitor")
    print("  Run tests      : uv run pytest -v")


if __name__ == "__main__":
    main()
