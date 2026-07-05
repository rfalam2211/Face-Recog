# --- Face Recognition API Server ---
# Multi-stage build for production deployment.

FROM python:3.12-slim AS base

# System dependencies for OpenCV (headless) and InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy dependency files first (for layer caching)
COPY pyproject.toml uv.lock ./

# Install Python dependencies
RUN uv sync --frozen --no-dev

# Copy source code
COPY src/ ./src/

# Expose the API port
EXPOSE 8000

# InsightFace models are cached in ~/.insightface
# Mount a volume to persist across rebuilds
VOLUME ["/root/.insightface"]

# Run the API server
CMD ["uv", "run", "uvicorn", "src.server:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--log-level", "info"]
