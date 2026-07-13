#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 VIDEO START DURATION [OUTPUT]" >&2
  echo "Exemple: $0 /data/videos/match.mp4 00:12:00 30 data/clips/test.mp4" >&2
  exit 2
fi

video=$1
start=$2
duration=$3
output=${4:-data/clips/clip_test.mp4}
mkdir -p "$(dirname "$output")"

ffmpeg -hide_banner -y -ss "$start" -i "$video" -t "$duration" \
  -c:v libx264 -preset fast -crf 18 -an "$output"

echo "Clip created: $output"
