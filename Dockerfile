FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app"

# Install dependencies first for better Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

# Copy project source and install the local package
COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY models/ ./models/

RUN uv sync --locked

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
