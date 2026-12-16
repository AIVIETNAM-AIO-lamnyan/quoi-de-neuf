#!/usr/bin/env bash
# Snapshot figures and CSVs without copying previous snapshots or trained models.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: ./script/archive.sh"
  echo "Copy current figures and CSVs into results/archive/YYYY-MM-DD_HH-MM-SS (Vietnam time)."
  exit 0
fi
if (( $# )); then
  echo "Usage: ./script/archive.sh" >&2
  exit 2
fi
if [[ ! -d results ]]; then
  echo "No results directory to archive." >&2
  exit 1
fi

cd results
files=()
while IFS= read -r -d '' file; do
  files+=("${file#./}")
done < <(find . -path ./archive -prune -o -type f \( -path './figures/*' -o -name '*.csv' \) -print0)
if (( ${#files[@]} == 0 )); then
  echo "No figures or CSVs to archive." >&2
  exit 1
fi

mkdir -p archive
stamp=$(TZ=Asia/Ho_Chi_Minh date '+%Y-%m-%d_%H-%M-%S')
dest="archive/$stamp"
# Reserve a fresh directory even for simultaneous runs within one second.
suffix=0
until mkdir "$dest" 2>/dev/null; do
  if [[ ! -e "$dest" ]]; then
    echo "Cannot create results/$dest" >&2
    exit 1
  fi
  suffix=$((suffix + 1))
  printf -v dest 'archive/%s_%02d' "$stamp" "$suffix"
done

for file in "${files[@]}"; do
  mkdir -p "$dest/$(dirname "$file")"
  cp -p "./$file" "$dest/$file"
done
echo "Archived ${#files[@]} files in results/$dest"
