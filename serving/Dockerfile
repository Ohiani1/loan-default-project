# Build from the project root, after `python -m training.registry export models/champion`:
#   docker build -f serving/Dockerfile -t loan-default-api .
#
# The model is baked in, so an image tag names both the code and the model, and
# rolling back a deployment means running the previous tag.
ARG PYTHON_IMAGE=python:3.13-slim
FROM ${PYTHON_IMAGE}

# LightGBM needs the OpenMP runtime, which slim images leave out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY serving/requirements.txt serving/requirements.txt
RUN pip install --no-cache-dir -r serving/requirements.txt

COPY training/__init__.py training/schema.py training/
COPY serving/ serving/
COPY models/champion/ models/champion/

RUN useradd --create-home --uid 10001 api && mkdir logs && chown api logs
USER api
VOLUME /app/logs
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# Uvicorn closes idle connections after 5 seconds. The load test caught requests that were sent
# at that very moment and got no answer, so give callers that reuse connections more time.
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-keep-alive", "75"]
