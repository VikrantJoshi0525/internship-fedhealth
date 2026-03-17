#!/bin/bash
# Client entrypoint — waits for the FL server to be ready before starting

SERVER_HOST="${SERVER_ADDRESS%%:*}"
SERVER_PORT="${SERVER_ADDRESS##*:}"

echo "[Client ${CLIENT_ID}] Waiting for FL server at ${SERVER_ADDRESS}..."

MAX_RETRIES=60
RETRY=0
while ! nc -z "$SERVER_HOST" "$SERVER_PORT" 2>/dev/null; do
    RETRY=$((RETRY + 1))
    if [ $RETRY -ge $MAX_RETRIES ]; then
        echo "[Client ${CLIENT_ID}] ERROR: Server not available after ${MAX_RETRIES} retries"
        exit 1
    fi
    echo "[Client ${CLIENT_ID}] Server not ready, retrying in 2s... ($RETRY/$MAX_RETRIES)"
    sleep 2
done

echo "[Client ${CLIENT_ID}] Server is ready! Starting FL client..."
exec python client.py --client-id "${CLIENT_ID}" --server "${SERVER_ADDRESS}" --data-dir /app/data
