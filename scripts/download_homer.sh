#!/usr/bin/env bash
# Download the HOMER+ dataset (https://github.com/Maithili/HOMER_PLUS) into data/HOMER_PLUS.
#
# Usage: scripts/download_homer.sh [--full] [DEST]
#   --full  fetch everything (~7.5 GB), including preprocessed data for other models.
#           By default only what scene_bench uses is fetched (~2.7 GB):
#           routines_{train,test}, scripts_{train,test}, and common_data.json.
#   DEST    target directory (default: <repo>/data/HOMER_PLUS)
set -euo pipefail

REPO_URL="https://github.com/Maithili/HOMER_PLUS.git"
# Pinned for reproducibility. Override with HOMER_COMMIT=<sha> to use a different version.
COMMIT="${HOMER_COMMIT:-7b368b3bf77f74071793580d2cab6c831592ccf2}"

full=0
dest=""
for arg in "$@"; do
  case "$arg" in
    --full) full=1 ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) dest="$arg" ;;
  esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${dest:-$repo_root/data/HOMER_PLUS}"

if [[ -e "$dest" ]]; then
  if [[ -d "$dest/.git" ]] && [[ "$(git -C "$dest" rev-parse HEAD 2>/dev/null)" == "$COMMIT" ]]; then
    echo "HOMER+ already present at $dest (commit ${COMMIT:0:7})."
    if (( full )); then
      echo "Switching to full checkout..."
      git -C "$dest" sparse-checkout disable
    fi
    exit 0
  fi
  echo "error: $dest exists but is not a HOMER+ checkout at ${COMMIT:0:7}; remove it or pass another DEST." >&2
  exit 1
fi

command -v git >/dev/null || { echo "error: git is required" >&2; exit 1; }

mkdir -p "$(dirname "$dest")"
tmp="$dest.partial"
rm -rf "$tmp"
trap 'rm -rf "$tmp"' ERR

echo "Downloading HOMER+ (${COMMIT:0:7}) into $dest ..."
git init -q "$tmp"
git -C "$tmp" remote add origin "$REPO_URL"
if (( ! full )); then
  git -C "$tmp" sparse-checkout set --no-cone \
    '/*' '!/Household*/' \
    '/Household*/routines_train/' '/Household*/routines_test/' \
    '/Household*/scripts_train/' '/Household*/scripts_test/'
fi
git -C "$tmp" fetch --depth 1 --filter=blob:none --progress origin "$COMMIT"
git -C "$tmp" -c advice.detachedHead=false checkout -q FETCH_HEAD
mv "$tmp" "$dest"
trap - ERR

for h in "$dest"/Household*; do
  printf '  %s: %s train days, %s test days\n' "$(basename "$h")" \
    "$(ls "$h/routines_train" | wc -l)" "$(ls "$h/routines_test" | wc -l)"
done
echo "Done ($(du -sh "$dest" | cut -f1))."
