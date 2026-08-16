#!/usr/bin/env bash
set -e
NETWORK_NAME="superkart-app-network-gurajada"
docker network inspect "$NETWORK_NAME" >/dev/null 2>&1 || docker network create "$NETWORK_NAME"
docker rm -f backend frontend >/dev/null 2>&1 || true
docker build -t superkart-backend ./backend
docker build -t superkart-frontend ./frontend
docker run -d --name backend --network "$NETWORK_NAME" -p 7860:7860 superkart-backend
docker run -d --name frontend --network "$NETWORK_NAME" -p 8501:8501 -e BACKEND_URL=http://backend:7860 superkart-frontend
docker ps --filter name=backend --filter name=frontend
