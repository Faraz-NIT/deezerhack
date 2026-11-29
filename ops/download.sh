#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p dataset artifacts
downloader=$(mktemp)
trap 'rm -f -- "$downloader"' EXIT
# The official script accepts the temporary code on an interactive prompt or stdin.
curl --fail --silent --show-error --location --retry 3 \
    https://hackdeezer.unaite.fr/download-datasets.py -o "$downloader"
python3 -u "$downloader" --output dataset "$@"
