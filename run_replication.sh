#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is not installed."
    exit 1
fi

if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
        echo "python3-venv is missing. Installing via apt-get (may prompt for sudo)..."
        sudo apt-get update -qq && sudo apt-get install -y python3-venv python3-pip
    else
        echo "Error: Python venv/ensurepip is missing. Install python3-venv for your OS and re-run."
        exit 1
    fi
fi

if [ ! -f "venv/bin/activate" ]; then
    rm -rf venv
    python3 -m venv venv
fi

source venv/bin/activate
python3 -m pip install --upgrade pip -q
python3 -m pip install -r requirements.txt -q

export HF_HUB_DISABLE_XET=1
echo "Starting replication server at http://127.0.0.1:8090"
python3 app.py
