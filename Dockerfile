# ============================================================================
# Vetted.ai - Multi-stage Dockerfile
# Supports: CLI, Streamlit UI, and API modes
# ============================================================================

FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY api/ ./api/
COPY langgraph_agents.py .
COPY cli.py .
COPY app_langgraph.py .

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ============================================================================
# CLI Mode (Default) - For backend assessments
# ============================================================================
FROM base AS cli

# Default command: show help
CMD ["python", "cli.py", "--help"]

# Usage examples:
# docker run vetted-cli --repo https://github.com/user/repo
# docker run vetted-cli --batch url1 url2 --output /data/results.json

# ============================================================================
# Streamlit UI Mode
# ============================================================================
FROM base AS streamlit

EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app_langgraph.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]

# ============================================================================
# API Mode (FastAPI backend - future)
# ============================================================================
FROM base AS api

EXPOSE 8000

# Placeholder for FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]