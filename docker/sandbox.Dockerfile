# ============================================================
# MUSE-Autoskill: Skill Evaluation Sandbox Image
# ============================================================
#
# This image is used by SkillEvaluator (skills/skill_evaluator.py)
# to run pytest tests for each generated skill in isolation.
#
# Paper §3.2 / Appendix C requirements:
#   - Fully isolated (no network during evaluation)
#   - Deterministic Python environment
#   - Common data-science / utility packages pre-installed to avoid
#     per-evaluation pip install latency
#
# Build:
#   docker build -f docker/sandbox.Dockerfile -t muse-autoskill-sandbox:latest .
#
# Override at runtime:
#   export SANDBOX_IMAGE=muse-autoskill-sandbox:latest
# ============================================================

FROM python:3.11-slim

# Metadata
LABEL maintainer="MUSE-Autoskill"
LABEL description="Isolated skill evaluation sandbox"

# Non-root user for safety
RUN groupadd -r sandbox && useradd -r -g sandbox sandbox

# System dependencies needed by common Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Pre-install common packages that skills are likely to depend on.
# This avoids slow pip installs on every evaluation run.
# Keep this list in sync with the packages skills are allowed to use.
RUN pip install --no-cache-dir \
    # Testing
    pytest==8.3.* \
    pytest-timeout==2.3.* \
    # Data manipulation
    pandas==2.2.* \
    numpy==1.26.* \
    # HTTP / web
    requests==2.32.* \
    httpx==0.27.* \
    # Utilities
    pyyaml==6.0.* \
    python-dateutil==2.9.* \
    # Text / parsing
    beautifulsoup4==4.12.* \
    lxml==5.2.*

# Working directories (match SANDBOX_WORK_DIR / SANDBOX_INPUT_DIR / SANDBOX_OUTPUT_DIR in config.py)
RUN mkdir -p /sandbox/inputs /sandbox/outputs && \
    chown -R sandbox:sandbox /sandbox

WORKDIR /sandbox

# Default: idle (create_sandbox() uses "sleep infinity" via docker run --command)
CMD ["sleep", "infinity"]
