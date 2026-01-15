#!/usr/bin/env bash
set -euo pipefail

# Save as: export_las_bboxes_csv.sh
#
# Exports per-file bounding boxes (min/max X/Y/Z) for all .las/.laz files in a directory
# using lasinfo64 (LAStools), without loading full point clouds.
#
# Usage:
#   bash export_las_bboxes_csv.sh /path/to/tiles out.csv
#
# Optional env vars:
#   LASINFO_BIN=lasinfo64   # override if your binary name differs (e.g., lasinfo)
#   RECURSIVE=1             # set to 0 to only scan the top-level directory
#
# Output CSV columns:
#   file,abs_path,minx,miny,minz,maxx,maxy,maxz,points_header,points_extended,status

SRC_DIR="${1:?Usage: export_las_bboxes_csv.sh <src_dir> <out_csv>}"
OUT_CSV="${2:?Usage: export_las_bboxes_csv.sh <src_dir> <out_csv>}"

LASINFO_BIN="${LASINFO_BIN:-lasinfo64}"
RECURSIVE="${RECURSIVE:-1}"

command -v "$LASINFO_BIN" >/dev/null 2>&1 || { echo "ERROR: $LASINFO_BIN not found in PATH"; exit 2; }

# Create output dir if needed
mkdir -p "$(dirname "$OUT_CSV")"

# CSV header
echo "file,abs_path,minx,miny,minz,maxx,maxy,maxz,points_header,points_extended,status" > "$OUT_CSV"

# Find options
if [[ "$RECURSIVE" == "1" ]]; then
  FIND_ARGS=( "$SRC_DIR" -type f )
else
  FIND_ARGS=( "$SRC_DIR" -maxdepth 1 -type f )
fi

# Iterate safely (handles spaces)
while IFS= read -r -d '' f; do
  INFO="$("$LASINFO_BIN" -i "$f" -stdout 2>/dev/null || true)"
  if [[ -z "$INFO" ]]; then
    echo "$(basename "$f"),$f,,,,,,,,,error_no_lasinfo_output" >> "$OUT_CSV"
    continue
  fi

  MIN_LINE="$(echo "$INFO" | grep -i "min x y z" | head -n 1 || true)"
  MAX_LINE="$(echo "$INFO" | grep -i "max x y z" | head -n 1 || true)"

  # Parse min/max robustly: strip everything before ':' then read first 3 numbers
  if [[ -n "$MIN_LINE" && -n "$MAX_LINE" ]]; then
    MINXYZ="$(echo "$MIN_LINE" | sed 's/.*://g' | awk '{print $1 "," $2 "," $3}')"
    MAXXYZ="$(echo "$MAX_LINE" | sed 's/.*://g' | awk '{print $1 "," $2 "," $3}')"
  else
    echo "$(basename "$f"),$f,,,,,,,,,error_missing_minmax_lines" >> "$OUT_CSV"
    continue
  fi

  # Point counts (optional, but useful)
  PTS_HEADER="$(echo "$INFO" | awk -F':' 'tolower($1) ~ /number of point records/ {gsub(/ /,"",$2); print $2; exit}')"
  PTS_EXT="$(echo "$INFO" | awk -F':' 'tolower($1) ~ /extended number of point records/ {gsub(/ /,"",$2); print $2; exit}')"

  # Ensure these are not empty
  PTS_HEADER="${PTS_HEADER:-}"
  PTS_EXT="${PTS_EXT:-}"

  # Write CSV row (no quoting; assumes no commas in paths; if you have commas, tell me and I’ll add CSV quoting)
  echo "$(basename "$f"),$f,$MINXYZ,$MAXXYZ,$PTS_HEADER,$PTS_EXT,ok" >> "$OUT_CSV"

done < <(find "${FIND_ARGS[@]}" \( -iname "*.las" -o -iname "*.laz" \) -print0)

echo "Wrote: $OUT_CSV"
