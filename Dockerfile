FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY models/model.bin ./models/model.bin

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]