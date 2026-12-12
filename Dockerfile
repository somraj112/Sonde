FROM oven/bun:1.4.4 AS bun
FROM python:3.13-slim-bookworm AS build

COPY --from=bun /usr/local/bin/bun /usr/local/bin/bun
ENV PATH="/opt/venv/bin:$PATH" \
    REFLEX_TELEMETRY_ENABLED=false
WORKDIR /app

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && pip install --no-cache-dir -r requirements.txt

COPY rxconfig.py .
COPY sonde/ sonde/
COPY assets/ assets/
COPY reflex.lock/ reflex.lock/

# Reflex resolves the loopback API host to the browser's host after HTTPS deploy.
# Use the same port for the published and container ports during local previews.
ARG BUILD_API_PORT=10000
RUN SONDE_HOSTED=true REFLEX_API_URL="http://localhost:${BUILD_API_PORT}" \
    reflex export --frontend-only --no-zip

FROM python:3.13-slim-bookworm AS runtime

# Reflex 0.12 uses internal flags to mount an exported bundle from its ASGI app.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    REFLEX_TELEMETRY_ENABLED=false \
    REFLEX_ENV_MODE=prod \
    __REFLEX_SKIP_COMPILE=true \
    __REFLEX_MOUNT_FRONTEND_COMPILED_APP=true \
    PORT=10000 \
    SONDE_ADZUNA_CALLS_PER_RUN=2

RUN useradd --create-home --uid 10001 sonde && mkdir /app && chown sonde:sonde /app
WORKDIR /app

COPY --from=build /opt/venv /opt/venv
COPY --chown=sonde:sonde --from=build /app/rxconfig.py .
COPY --chown=sonde:sonde --from=build /app/sonde/ sonde/
COPY --chown=sonde:sonde --from=build /app/.web/backend/ .web/backend/
COPY --from=build /app/.web/build/client/ .web/build/client/
COPY --chmod=755 docker/start.sh /usr/local/bin/sonde-start

# The static mount and event backend share one listener. No JS runtime is needed here.
USER sonde
EXPOSE 10000
ENTRYPOINT ["/usr/local/bin/sonde-start"]
