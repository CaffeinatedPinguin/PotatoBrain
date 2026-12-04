# Simulation and server. The web UI build stage is added once web/ exists.
FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    WEB_DIR=/app/web/dist \
    PORT=8080

RUN useradd --create-home --uid 1000 potato && mkdir -p /data && chown potato /data
WORKDIR /app
COPY sim ./sim
COPY app ./app
COPY tests ./tests

USER potato
EXPOSE 8080
CMD ["python", "-m", "app.server"]
