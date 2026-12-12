#!/usr/bin/env bash
# Download Sentinel-1 EW GRDM zips from ASF (Earthdata login in ~/.netrc) into OUT_DIR, PARALLEL at a time.
# SCENES: one scene name per line (with or without the 4-character product id). A name with a product id is fetched
# from the ASF datapool directly; otherwise, or if that fails, the product is looked up in the ASF search API.
# Every zip is tested (unzip -t); failures go to OUT_DIR/failed.txt. Already present, intact zips are kept.
# Usage: fetch_asf.sh SCENES OUT_DIR [PARALLEL]
set -uo pipefail
scenes=$1 out=$2 parallel=${3:-8}
mkdir -p "$out"
: > "$out/failed.txt"
export out
fetch() {
  local name=$1 url zip
  url=""
  if [[ ${#name} -ge 67 ]]; then
    url="https://datapool.asf.alaska.edu/GRD_MD/S${name:2:1}/${name:0:67}.zip"
  fi
  for attempt in 1 2; do
    if [[ -z $url || $attempt == 2 ]]; then          # look up the current product of this acquisition
      url=$(python3 - "${name:0:62}" <<'PY' 2>/dev/null
import json, sys, urllib.parse, urllib.request
from datetime import datetime, timedelta
stem = sys.argv[1]                                   # S1B_EW_GRDM_1SDH_<start>_<stop>_<orbit>_<datatake>
start = datetime.strptime(stem[17:32], "%Y%m%dT%H%M%S")
q = {"platform": "Sentinel-1" + stem[2], "processingLevel": "GRD_MD", "beamMode": "EW", "output": "jsonlite",
     "start": (start - timedelta(seconds=2)).isoformat() + "Z", "end": (start + timedelta(seconds=2)).isoformat() + "Z"}
with urllib.request.urlopen("https://api.daac.asf.alaska.edu/services/search/param?" + urllib.parse.urlencode(q),
                            timeout=60) as r:
    hits = [x for x in json.load(r).get("results", []) if x["productID"].startswith(stem)]
print(hits[0]["downloadUrl"] if hits else "")
PY
)
    fi
    [[ -n $url ]] || continue
    zip="$out/$(basename "$url")"
    if [[ -f $zip ]] && unzip -tqq "$zip" 2>/dev/null; then return 0; fi
    if curl -s -f -L -n -c "$out/.cookies.$$" -b "$out/.cookies.$$" --retry 3 --max-time 3600 -o "$zip.part" "$url" \
        && unzip -tqq "$zip.part" 2>/dev/null; then
      mv "$zip.part" "$zip"; rm -f "$out/.cookies.$$"; return 0
    fi
    rm -f "$zip.part"
  done
  echo "$name" >> "$out/failed.txt"
}
export -f fetch
start=$(date +%s)
grep -v '^$' "$scenes" | xargs -P "$parallel" -I{} bash -c 'fetch "$@"' _ {}
n=$(ls "$out"/*.zip 2>/dev/null | wc -l)
mb=$(du -sm "$out" | cut -f1)
echo "fetched $n zips, $(wc -l < "$out/failed.txt") failed, ${mb} MB in $(( $(date +%s) - start )) s"
