FROM ghcr.io/astral-sh/uv:0.11-debian-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 UV_PYTHON_INSTALL_DIR=/opt/python
ENV PATH="/app/.venv/bin:$PATH"

# AVR: no document content in traces or telemetry.
ENV AGENTS_SDK_STUDIO_TRACING_INCLUDE_CONTENT=0
ENV AGENTS_SDK_STUDIO_TRACING_ENABLED=0
ENV AGENTS_SDK_TELEMETRY_ENABLED=0

WORKDIR /app
COPY . .
RUN uv sync --no-dev && useradd --create-home agent
USER agent

CMD ["agents", "run-worker"]
