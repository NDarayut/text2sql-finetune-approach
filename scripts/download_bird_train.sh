#!/usr/bin/env bash
# Downloads the BIRD *train* split (SQLite databases + questions/gold SQL/evidence),
# the SFT corpus for Phase 5. Separate from download_bird.sh because train.zip is
# ~8.9GB against dev's ~350MB, and Phases 0-4 only ever needed dev.
#
# Downloads in parallel byte ranges rather than one stream. The origin throttles
# per connection, not in aggregate: measured from here, one connection sustains
# ~240 KiB/s (>9h for the full file) while four concurrent range requests sustain
# ~4.2 MiB/s combined (~35min). The server advertises Accept-Ranges: bytes and
# answers 206, so this is a supported access pattern, not a workaround.
#
# Source: https://bird-bench.github.io/
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/bird"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

TRAIN_URL="${TRAIN_URL:-https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip}"
CONNECTIONS="${CONNECTIONS:-8}"

download_parallel() {
    local url="$1" out="$2" total="$3" n="$4"
    local chunk=$(( (total + n - 1) / n ))
    local parts=() pids=()

    mkdir -p .parts
    for ((i = 0; i < n; i++)); do
        local start=$(( i * chunk ))
        local end=$(( start + chunk - 1 ))
        (( end >= total )) && end=$(( total - 1 ))
        local part=".parts/chunk_${i}"
        parts+=("$part")

        # resume a partially-fetched chunk rather than restarting it
        local have=0
        [ -f "$part" ] && have=$(stat -c%s "$part")
        local want=$(( end - start + 1 ))
        if (( have >= want )); then
            continue
        fi
        curl -sS --fail --retry 5 --retry-delay 2 \
             -r "$(( start + have ))-${end}" \
             -o "$part" $( (( have > 0 )) && echo "--append" ) "$url" &
        pids+=($!)
    done

    local failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "One or more chunks failed. Re-run to resume." >&2
        return 1
    fi

    cat "${parts[@]}" > "$out"
    rm -rf .parts
}

if [ ! -f train.zip ]; then
    TOTAL=$(curl -sI --fail -m 30 "$TRAIN_URL" | awk '/[Cc]ontent-[Ll]ength/ {print $2}' | tr -d '\r')
    if [ -z "${TOTAL:-}" ]; then
        echo "Could not determine file size; falling back to a single stream." >&2
        curl -L --fail -o train.zip.part "$TRAIN_URL" && mv train.zip.part train.zip
    else
        echo "Downloading BIRD train (${TOTAL} bytes) over ${CONNECTIONS} connections ..."
        download_parallel "$TRAIN_URL" train.zip.part "$TOTAL" "$CONNECTIONS"
        got=$(stat -c%s train.zip.part)
        if [ "$got" != "$TOTAL" ]; then
            echo "Size mismatch: got ${got}, expected ${TOTAL}. Not unzipping." >&2
            exit 1
        fi
        mv train.zip.part train.zip
    fi
    rm -f train.zip.part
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
