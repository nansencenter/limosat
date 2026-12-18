#!/usr/bin/env bash
# Deploy one committed version of this repository to a remote host, read-only by convention:
#   scripts/physical/deploy.sh HOST PARENT_DIR [REF]   ->   HOST:PARENT_DIR/limosat-<short sha>
# The tree is `git archive REF` (no uncommitted changes can ship) plus CODE_VERSION ({"code_commit", "code_dirty"}),
# which make_physical records in every product. Prints the deployed directory, to pass as CODE= to the Slurm array.
set -euo pipefail
host=$1 parent=$2 ref=${3:-HEAD}
root=$(git rev-parse --show-toplevel)
sha=$(git -C "$root" rev-parse "$ref")
dir=$parent/limosat-${sha:0:7}
git -C "$root" archive --format=tar "$ref" | ssh "$host" "mkdir -p '$dir' && tar -x -C '$dir' && \
  printf '{\"code_commit\": \"%s\", \"code_dirty\": false}\n' '$sha' > '$dir/CODE_VERSION'"
echo "$host:$dir"
