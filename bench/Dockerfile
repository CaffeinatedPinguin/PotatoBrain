# The only place with third-party dependencies (ADR 0006), CPU wheels only. Build context: bench/.
# runtime: what a simulation engine may depend on. train: offline training and comparison only.
FROM python:3.13.18-slim AS runtime
COPY requirements-runtime.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-runtime.txt
WORKDIR /w

FROM runtime AS train
COPY requirements-train.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-train.txt
