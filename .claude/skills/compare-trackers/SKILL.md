---
name: compare-trackers
description: Compare tracker configs (BoT-SORT, ByteTrack, ReID, long-range) on track count and track length. Use when tuning or evaluating tracking.
---

# Compare trackers

```bash
# from the repo root
bash .claude/skills/compare-trackers/run_comparison.sh
```

Runs the full pipeline once per preset, so expect four full runs.

| Preset | Config |
|---|---|
| `baseline` | `configs/botsort.yaml` |
| `aggressive_reid` | `configs/botsort_aggressive.yaml` |
| `bytetrack_strict` | `configs/bytetrack.yaml` |
| `longrange` | `configs/botsort_longrange.yaml` |

- Input video is set by `VIDEO` in `run_comparison.sh` (`assets/08fd33_0.mp4`).
- Each run writes to `outputs/video_tracking/compare_<preset>/` and overwrites the previous run.
- Printed per preset: distinct tracks, mean track length, tracks shorter than 30 frames. Fewer distinct and short tracks with longer mean length indicates less ID fragmentation.
