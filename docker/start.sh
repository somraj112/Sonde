#!/bin/sh
set -eu

session_key=${REFLEX_SECRET_KEY:-}
if [ "${#session_key}" -lt 32 ]; then
    echo 'Set REFLEX_SECRET_KEY (32+ characters).' >&2
    exit 1
fi

export SONDE_HOSTED=true
if [ -n "${RENDER_EXTERNAL_URL:-}" ]; then
    export REFLEX_DEPLOY_URL="${REFLEX_DEPLOY_URL:-$RENDER_EXTERNAL_URL}"
    export REFLEX_TRUSTED_PROXY_HOPS="${REFLEX_TRUSTED_PROXY_HOPS:-1}"
fi

exec granian --interface asgi --factory --workers 1 --host 0.0.0.0 \
    --port "${PORT:-10000}" sonde.sonde:app
