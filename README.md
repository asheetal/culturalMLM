# Love Trends — VAD + SCM Masked LM Scorer (OSF Replication)

Self-contained replication package for the web app and inference backend.

## Contents
- run_replication.sh: One-command launcher that installs python3-venv if missing (Debian/Ubuntu), creates a local venv/, installs dependencies, downloads the models into models/, and starts the server.
- Dockerfile: Containerized build for reviewers using Docker.
- app.py: FastAPI backend serving the UI and scoring API on http://127.0.0.1:8090 (uses GPU if available, otherwise CPU).
- static/index.html: Single-page web UI.
- data/NRC-VAD-Lexicon.txt: NRC-VAD lexicon.
- data/SADCAT.tsv: SADCAT warmth/competence lexicon.
- requirements.txt: Python dependencies.

## Minimum System Requirements
- OS: Linux or macOS (Windows users can use WSL2 or Docker Desktop).
- RAM: 8 GB minimum (16 GB recommended if running all three models simultaneously).
- Disk Space: ~15-20 GB free (to accommodate Python packages and downloaded model weights, including bert-large-uncased, roberta-large, and dmis-lab/UltraBERT-380M).
- GPU: Optional (runs on CPU by default if no CUDA GPU is available).
- Network: Stable internet connection required for the first run.

## First-Time Installation Notice
Allow ~30 minutes for the initial setup and download. On first run, the script installs Python packages and downloads ~10+ GB of model weights from Hugging Face into models/. Subsequent runs start in seconds.

## Option 1: Local Script (macOS / Linux)
Requires python3. On Debian/Ubuntu, the script will attempt to install python3-venv via apt-get if missing (may prompt for sudo).

    chmod +x run_replication.sh
    ./run_replication.sh

## Option 2: Docker
    docker build -t love-trends-replication .
    docker run --rm -p 8090:8090 -e HF_HUB_DISABLE_XET=1 -v "$(pwd)/models:/app/models" love-trends-replication

## Usage
Once started, open http://127.0.0.1:8090 in your browser. Press Ctrl+C in the terminal to stop the server.
