#!/usr/bin/env bash
# Downloads the BIRD dev set (SQLite databases + questions/gold SQL/evidence).
# Source: https://bird-bench.github.io/
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/bird"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

DEV_URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"

if [ ! -f dev.zip ]; then
    echo "Downloading BIRD dev set from ${DEV_URL} ..."
    curl -L -o dev.zip "$DEV_URL"
else
    echo "dev.zip already present, skipping download."
fi

echo "Unzipping ..."
unzip -oq dev.zip -d .

# dev.zip contains a nested dev_databases.zip with the actual per-db_id sqlite files
if [ -f dev_20240627/dev_databases.zip ]; then
    echo "Unzipping nested dev_databases.zip ..."
    unzip -oq dev_20240627/dev_databases.zip -d dev_20240627/
    rm -rf dev_20240627/__MACOSX
fi

echo "Done. Expect: $DATA_DIR/dev_20240627/{dev.json, dev_databases/<db_id>/<db_id>.sqlite, dev.sql, dev_tied_append.json}"
echo "If the URL above has moved, get the current link from https://bird-bench.github.io/ and re-run with:"
echo "  DEV_URL=<new_url> bash scripts/download_bird.sh"
