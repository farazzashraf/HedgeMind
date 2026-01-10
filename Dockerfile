# ============================================================================
# Vetted.ai - Multi-stage Dockerfile
# Supports: CLI, Streamlit UI, and API modes
# ============================================================================


# ============================================================================
# Vetted.ai - FastAPI Application Dockerfile
# ============================================================================

FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/fastapi_app

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the entire FastAPI application
COPY fastapi_app/ /app/fastapi_app/

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Expose FastAPI port
EXPOSE 8000

# Default command: run FastAPI app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]