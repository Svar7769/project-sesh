#!/bin/bash
# Copies the trained models (about 1.5 GB) into ./models. They are not on GitHub.
#   ./get_models.sh /path/to/release/app                 from a folder on this computer
#   ./get_models.sh user@machine:/path/to/release/app    from another computer, over SSH
set -e
[ -n "$1" ] || { sed -n '2,4p' "$0"; exit 1; }
cd "$(dirname "$0")"
mkdir -p models/english
# on the same disk the files are linked, so that they take no extra space
FROM="${1%/}"
get() { case "$FROM" in *:*) scp "$FROM/$1" "models/$1" ;; *) cp -lf "$FROM/$1" "models/$1" 2>/dev/null || cp "$FROM/$1" "models/$1" ;; esac; echo "copied $1"; }
for f in reading.pt finder.pt signs_model.pt english/model.safetensors english/config.json english/generation_config.json; do get "$f"; done
if command -v sha256sum >/dev/null; then sha256sum -c models.sha256; else shasum -a 256 -c models.sha256; fi
