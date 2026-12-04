# Web UI build stage.
FROM node:24.23.0-alpine AS web

WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web ./
# The codex imports the glossary with ?raw; it lives outside web/.
COPY docs/learn/slownik.md /src/docs/learn/slownik.md
RUN npm run build

# Simulation and server.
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
COPY --from=web --chown=potato:potato /src/web/dist ./web/dist

USER potato
EXPOSE 8080
CMD ["python", "-m", "app.server"]
