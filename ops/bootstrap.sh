#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

sudo cloud-init status --wait
sudo apt-get -o DPkg::Lock::Timeout=120 update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -qy python3-venv libgomp1 unzip curl

if ! command -v aws >/dev/null; then
    staging=$(mktemp -d)
    trap 'rm -rf -- "$staging"' EXIT
    curl --fail --silent --show-error --location --retry 3 \
        https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o "$staging/awscliv2.zip"
    unzip -q "$staging/awscliv2.zip" -d "$staging"
    sudo "$staging/aws/install"
fi
aws --version
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
.venv/bin/python -m pip check
