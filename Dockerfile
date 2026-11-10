# ── Base image ────────────────────────────────────────────────
# Python 3.12 matches the Colab training environment; xgboost 3.4.1 needs Python >= 3.12
FROM python:3.12-slim

# ── Set working directory ─────────────────────────────────────
WORKDIR /app

# ── Install system dependencies ───────────────────────────────
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (Docker cache optimisation) ───────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────
COPY *.py ./
#COPY *.py .
# ── Copy ML model files ───────────────────────────────────────
COPY models/ ./models/

# ── Cloud Run uses PORT environment variable (default 8080) ───
ENV PORT=8080
EXPOSE 8080

# ── Start FastAPI with uvicorn ────────────────────────────────
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
