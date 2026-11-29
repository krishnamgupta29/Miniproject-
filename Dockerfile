# Hugging Face Spaces (Docker SDK) — DENTRACE Backend API (FastAPI + ONNX Runtime)
FROM python:3.11-slim

WORKDIR /app

# System libraries required by OpenCV, pypdfium2, curl, and unzip
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    unzip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install ONNX-only Python runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend, migrations, config, samples, and verification scripts
COPY backend/ ./backend/
COPY alembic/ ./alembic/
COPY alembic.ini ./
COPY config/ ./config/
COPY samples/ ./samples/
COPY scripts/ ./scripts/

# Writable runtime directory for SQLite DB, uploaded studies, and previews
ENV DENTRACE_DEV_MODE=0 \
    DENTRACE_DATA_DIR=/tmp/dentrace_data \
    PYTHONUNBUFFERED=1 \
    MODEL_RELEASE_BASE_URL=https://github.com/krishnamgupta29/Miniproject-/releases/download/v1.0

RUN mkdir -p /tmp/dentrace_data/storage /tmp/dentrace_data/previews /app/models/checkpoints

# Hugging Face Spaces default port
EXPOSE 7860

CMD ["sh", "-c", "\
  if [ ! -f /app/models/checkpoints/dentex_fdi_yolov8s_best.onnx ]; then \
    echo 'Downloading DENTRACE ONNX models from GitHub Release...' && \
    curl -fsSL -L \"${MODEL_RELEASE_BASE_URL}/dentrace_models_default_v1.0.zip\" -o /tmp/default.zip && \
    unzip -o /tmp/default.zip -d /app && rm -f /tmp/default.zip && \
    (curl -fsSL -L \"${MODEL_RELEASE_BASE_URL}/dentrace_models_optional_iopa_v1.0.zip\" -o /tmp/iopa.zip && \
     unzip -o /tmp/iopa.zip -d /app && rm -f /tmp/iopa.zip || true); \
  fi && \
  alembic upgrade head && \
  exec uvicorn backend.main:app --host 0.0.0.0 --port 7860 \
"]
