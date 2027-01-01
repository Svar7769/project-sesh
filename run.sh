#!/bin/bash
# Starts Project Sesh.
#   ./run.sh            in Docker, shows the log (Ctrl+C leaves the log, the app goes on)
#   ./run.sh stop       stops it
#   ./run.sh plain      without Docker: with uv, or with your own Python: PYTHON=/path/to/python ./run.sh plain
# PORT=8001 ./run.sh uses another port. CPU=1 ./run.sh does not use the graphics card.
set -e
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
if [ "$1" = stop ]; then docker rm -f project-sesh; exit; fi
for f in reading.pt finder.pt signs_model.pt english/model.safetensors english/config.json; do [ -f "models/$f" ] || { echo "models/$f is missing. Run ./get_models.sh first, see README.md."; exit 1; }; done
mkdir -p data                                        # made here, or Docker would make it as root

if [ "$1" = plain ]; then
  export PORT SESH_MODELS="$PWD/models" SESH_DATA="$PWD/data"
  [ -n "$CPU" ] && export CUDA_VISIBLE_DEVICES=""
  if [ -n "$PYTHON" ]; then exec "$PYTHON" app/app.py; else exec uv run app/app.py; fi
fi

GPU=(); if [ -z "$CPU" ] && nvidia-smi >/dev/null 2>&1; then GPU=(--gpus all); echo "Using the graphics card."; else echo "Using the processor only. This is slower."; fi
docker build -t project-sesh .
docker rm -f project-sesh >/dev/null 2>&1 || true
# 127.0.0.1: only this computer can open it. There is no login, so do not change this to 0.0.0.0
# --user: so that the files in ./data belong to you
docker run -d --name project-sesh --restart unless-stopped "${GPU[@]}" --user "$(id -u):$(id -g)" \
  -p "127.0.0.1:$PORT:8000" -v "$PWD/models:/models:ro" -v "$PWD/data:/data" project-sesh
echo "Open http://localhost:$PORT when the log says ready."
exec docker logs -f project-sesh
