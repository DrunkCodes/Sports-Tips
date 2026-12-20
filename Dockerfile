FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv for fast, deterministic builds
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY SYSTEM_BLUEPRINT.md ./

RUN mkdir -p /app/data /app/logs

CMD ["uv", "run", "--no-dev", "python", "-m", "src.main"]
