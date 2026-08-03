#!/usr/bin/env bash
# Downloads Spider 1.0 (dev + train + SQLite databases).
# Source: https://yale-lily.github.io/spider
# The dataset is hosted on Google Drive by the Spider team; gdown handles the
# confirm-token dance that a plain curl/wget cannot.
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/spider1"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# Google Drive file id for spider.zip, per https://yale-lily.github.io/spider (Spider 1.0 release)
GDRIVE_ID="1TqleXec_OykOYFREKKtschzY29dUcVAQ"

if ! command -v gdown >/dev/null 2>&1; then
    echo "gdown not found; installing into the project venv..."
    uv pip install gdown
fi

if [ ! -f spider.zip ]; then
    echo "Downloading Spider 1.0 from Google Drive (id=${GDRIVE_ID}) ..."
    uv run gdown "https://drive.google.com/uc?id=${GDRIVE_ID}" -O spider.zip
else
    echo "spider.zip already present, skipping download."
fi

echo "Unzipping ..."
unzip -oq spider.zip -d .

echo "Done. Expect: $DATA_DIR/spider/{train_spider.json, dev.json, tables.json, database/}"
echo "If the Google Drive id above is stale, get the current link from https://yale-lily.github.io/spider"
echo "and re-run with: GDRIVE_ID=<new_id> bash scripts/download_spider1.sh"
