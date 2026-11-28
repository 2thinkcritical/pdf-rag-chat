# One image for both the API and the UI; docker-compose.yml picks the command.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md LICENSE ./
COPY app/ ./app/
COPY frontend/ ./frontend/
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --create-home appuser
WORKDIR /app
COPY --from=build --chown=appuser:appuser /app /app
RUN mkdir -p /app/vector_db && chown appuser:appuser /app/vector_db
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
