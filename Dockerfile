FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PINAKES_CONFIG=/data/app-config.json \
    PINAKES_MODEL_CACHE=/models/huggingface \
    HF_HOME=/models/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=False

RUN apt-get update \
    && apt-get install --yes --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system pinakes \
    && useradd --system --gid pinakes --home-dir /app pinakes \
    && mkdir -p /app /data /models/huggingface \
    && chown -R pinakes:pinakes /app /data /models

WORKDIR /app

COPY --chown=pinakes:pinakes pyproject.toml ./
COPY --chown=pinakes:pinakes deployment/constraints.txt deployment/constraints.txt
ARG TORCH_VERSION=2.13.0+cpu
RUN python -m pip install --upgrade pip \
    && python -m pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
    && python -c 'import subprocess, sys, tomllib; p=tomllib.load(open("pyproject.toml", "rb"))["project"]; subprocess.check_call([sys.executable, "-m", "pip", "install", "--constraint", "deployment/constraints.txt", *p["dependencies"], *p["optional-dependencies"]["web"]])'

COPY --chown=pinakes:pinakes README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY --chown=pinakes:pinakes src/ src/
RUN python -m pip install --no-deps ".[web]"

COPY --chown=pinakes:pinakes streamlit_app.py ./
COPY --chown=pinakes:pinakes deployment/docker_entrypoint.py deployment/docker_entrypoint.py

USER pinakes

EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=6 \
    CMD curl --fail --silent http://127.0.0.1:8501/_stcore/health || exit 1

ENTRYPOINT ["python", "/app/deployment/docker_entrypoint.py"]
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
