#!/bin/sh
# Copy the trained Spread / Reference / Comm models from the kaggle-runs branch
# (Bilal's 10-seed sweep) into game_viewer/models/, without checking out the branch.
# Only models/*.pt and DONE.json (the exact training command) are extracted, ~53 MB.
#
# Usage (from anywhere inside the repo):  sh game_viewer/fetch_models.sh [git-ref]
# Default ref: origin/kaggle-runs (fetched first).
set -e
ref=${1:-origin/kaggle-runs}
root=$(git rev-parse --show-toplevel)
dest="${root}/game_viewer/models"

case "${ref}" in
    origin/*) git -C "${root}" fetch origin "${ref#origin/}" ;;
esac

files=$(git -C "${root}" ls-tree -r --name-only "${ref}" reproduction_runs | grep -E '/models/[^/]+\.pt$|/DONE\.json$')
if [ -z "${files}" ]; then
    echo "no models found in ${ref}:reproduction_runs" >&2
    exit 1
fi
mkdir -p "${dest}"
# shellcheck disable=SC2086
git -C "${root}" archive "${ref}" ${files} | tar -x -C "${dest}" --strip-components=1
echo "extracted $(ls "${dest}" | wc -l | tr -d ' ') runs into ${dest}"
