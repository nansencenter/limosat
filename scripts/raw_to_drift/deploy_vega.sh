#!/usr/bin/env bash
# Copy this checkout to Vega ($EXP/rt/limosat) with a CODE_VERSION stamp (commit + dirty flag) for product metadata.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
dest=${1:-vega.ad.nersc.no:/Home/seachu/eloftr-preproc-exp/rt/limosat}
dirty=false; [[ -n $(git -C "$root" status --porcelain --untracked-files=no) ]] && dirty=true
printf '{"code_commit": "%s", "code_dirty": %s}\n' "$(git -C "$root" rev-parse HEAD)" "$dirty" > "$root/CODE_VERSION"
rsync -a --delete --exclude .git --exclude '*.pyc' --exclude __pycache__ --exclude .claude "$root/" "$dest/"
rm "$root/CODE_VERSION"
echo "deployed $(git -C "$root" rev-parse --short HEAD) dirty=$dirty -> $dest"
