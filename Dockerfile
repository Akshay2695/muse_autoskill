# ============================================================
# MUSE-Autoskill: Agent Service Image
# ============================================================
#
# Containerises the MUSE-Autoskill agent so it can be deployed
# as a service (e.g. FastAPI endpoint, batch job, etc.)
#
# Build:
#   docker build -t muse-autoskill:latest .
#
# Run (one-shot task):
#   docker run --rm \
#     -e OPENAI_API_KEY=$OPENAI_API_KEY \
#     -v /var/run/docker.sock:/var/run/docker.sock \
#     -v muse-data:/root/.autoskill \
#     muse-autoskill:latest \
#     "Summarise the top 10 rows of /data/sales.csv"
#
# Notes:
#   - The Docker socket is mounted so the agent can spin up sandbox
#     containers for skill evaluation (Docker-in-Docker via socket).
#   - Persist /root/.autoskill via a named volume to keep the skill
#     bank and memory across container restarts.
# ============================================================

FROM python:3.11-slim

LABEL maintainer="MUSE-Autoskill"
LABEL description="MUSE-Autoskill self-evolving agent"

# ---------- system deps ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---------- app ----------
WORKDIR /app

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# ---------- runtime config ----------
# All paths default under /root/.autoskill — override via AUTOSKILL_HOME
ENV AUTOSKILL_HOME=/root/.autoskill
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Persist skill bank, memory, and sessions across container restarts
VOLUME ["/root/.autoskill"]

# ---------- entrypoint ----------
# Default: CLI mode.  Pass a task string as CMD arg, or override with your own entrypoint.
ENTRYPOINT ["python", "-m", "muse_autoskill"]
CMD ["--help"]
