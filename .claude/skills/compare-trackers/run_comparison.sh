#!/usr/bin/env bash
# Run the pipeline with 4 tracker presets and compare tracking statistics.
# Usage: bash .claude/skills/compare-trackers/run_comparison.sh
set -euo pipefail

VIDEO="assets/08fd33_0.mp4"
OUTPUT_BASE="outputs/video_tracking"

PRESETS=("baseline" "aggressive_reid" "bytetrack_strict" "longrange")
CONFIGS=(
    "configs/botsort.yaml"
    "configs/botsort_aggressive.yaml"
    "configs/bytetrack.yaml"
    "configs/botsort_longrange.yaml"
)

echo "================================================================"
echo "Tracker Comparison — $(date)"
echo "Video: $VIDEO"
echo "================================================================"

for i in "${!PRESETS[@]}"; do
    PRESET="${PRESETS[$i]}"
    CONFIG="${CONFIGS[$i]}"
    RUN_NAME="compare_${PRESET}"
    RUN_DIR="${OUTPUT_BASE}/${RUN_NAME}"

    echo ""
    echo "--- Preset ${i}: ${PRESET} (${CONFIG}) ---"

    uv run python main.py \
        --video "$VIDEO" \
        --run-name "$RUN_NAME" \
        --tracker-cfg "$CONFIG" \
        --csv --report

    echo ""
    echo "Results for ${PRESET}:"
    uv run python -c "
import pandas as pd
df = pd.read_csv('${RUN_DIR}/tracks.csv', low_memory=False)
players = df[df['cls_name'].isin(['Player','Goalkeeper','Referee'])]
per_track = players.groupby('track_id')['frame'].nunique()
total = len(per_track)
mean_len = per_track.mean() if total > 0 else 0
short = int((per_track < 30).sum())
print(f'  Distinct tracks:          {total}')
print(f'  Mean track length:        {mean_len:.1f} frames')
print(f'  Short tracks (<30 frames): {short}')
"
done

echo ""
echo "================================================================"
echo "All presets complete. Run directories:"
for i in "${!PRESETS[@]}"; do
    echo "  ${OUTPUT_BASE}/compare_${PRESETS[$i]}/"
done
echo "================================================================"
