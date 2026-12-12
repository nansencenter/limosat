#!/usr/bin/env bash
# Frames the old preprocessed archive has but neither the raw store nor the physical products do, per month:
# writes OUT_DIR/<YYYY>_<MM>.txt with one scene name per line (the old file name without extension).
# Run where NIRD is mounted (Olivia: svc01).
# Usage: missing_raw.sh OUT_DIR PRODUCTS_ROOT [NIRD_ROOT]
set -euo pipefail
out=$1 products=$2 nird=${3:-/nird/datapeak/NS2993K/seachu}
mkdir -p "$out"
tmp=$(mktemp -d)
find "$products" -name '*.tif' -printf '%f\n' | cut -c1-62 | sort -u > "$tmp/products"
for month in $(cd "$nird/s1_preprocessed" && ls -d 20??/?? | sort); do
  ls "$nird/s1_preprocessed/$month" | sed 's/\.tiff\?$//' | sort -u > "$tmp/old"
  { ls "$nird/s1_downloads/$month" 2>/dev/null | grep '\.zip$' | cut -c1-62 || true; cat "$tmp/products"; } | sort -u > "$tmp/have"
  awk 'NR == FNR {have[$1]; next} !(substr($1, 1, 62) in have)' "$tmp/have" "$tmp/old" > "$out/${month/\//_}.txt"
  [[ -s "$out/${month/\//_}.txt" ]] || rm "$out/${month/\//_}.txt"
done
rm -r "$tmp"
wc -l "$out"/*.txt | tail -1
