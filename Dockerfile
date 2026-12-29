FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FORGEPILOT_HOST=127.0.0.1 \
    FORGEPILOT_PORT=8000 \
    FORGEPILOT_ENABLE_SHELL=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg espeak-ng git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash agentsharp
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=agentsharp:agentsharp app ./app
COPY --chown=agentsharp:agentsharp static ./static
COPY --chown=agentsharp:agentsharp cli.py MEMORY.md README.md CHANGELOG.md ./

RUN mkdir -p /app/workspace /app/data && chown -R agentsharp:agentsharp /app/workspace /app/data
USER agentsharp

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host ${FORGEPILOT_HOST:-127.0.0.1} --port ${FORGEPILOT_PORT:-8000}"]
