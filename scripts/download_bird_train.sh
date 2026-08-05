#!/usr/bin/env bash
# Downloads the BIRD *train* split (SQLite databases + questions/gold SQL/evidence),
# the SFT corpus for Phase 5. Separate from download_bird.sh because train.zip is
# far larger than dev.zip (~10GB+ vs ~150MB) and Phases 0-4 only ever needed dev.
# Source: https://bird-bench.github.io/
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/bird"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

TRAIN_URL="${TRAIN_URL:-https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip}"

if [ ! -f train.zip ]; then
    echo "Downloading BIRD train set from ${TRAIN_URL} ..."
    curl -L --fail -o train.zip.part "$TRAIN_URL"
    mv train.zip.part train.zip
else
    echo "train.zip already present, skipping download."
fi

echo "Unzipping ..."
unzip -oq train.zip -d .

# mirrors dev.zip's layout: a nested databases zip holds the per-db_id sqlite files
for nested in train/train_databases.zip train_databases.zip; do
    if [ -f "$nested" ]; then
        echo "Unzipping nested ${nested} ..."
        unzip -oq "$nested" -d "$(dirname "$nested")"
    fi
done
find . -maxdepth 3 -name __MACOSX -type d -exec rm -rf {} + 2>/dev/null || true

echo "Done. Expect: $DATA_DIR/train/{train.json, train_databases/<db_id>/<db_id>.sqlite}"
echo "If the URL has moved, get the current link from https://bird-bench.github.io/ and re-run with:"
echo "  TRAIN_URL=<new_url> bash scripts/download_bird_train.sh"
