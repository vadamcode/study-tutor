# Autumn study tutor: hardened runtime image.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1 \
    TUTOR_DATA_DIR=/data TUTOR_MATERIALS_DIR=/materials
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY tutor ./tutor
COPY config ./config
COPY persona ./persona
COPY prompts ./prompts
COPY skills ./skills
COPY evals ./evals
# non-root user with no shell login; data and materials are volumes
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin autumn \
 && mkdir -p /data /materials && chown autumn /data
USER 10001
EXPOSE 7860 9464
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:9464/metrics')"
CMD ["python", "-m", "tutor", "web", "--host", "0.0.0.0"]
