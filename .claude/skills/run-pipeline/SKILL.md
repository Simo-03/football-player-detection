---
name: run-pipeline
description: Run the video pipeline on a match video, choose devices, speed or debug flags, or pick model weights.
---

# Run the pipeline

```bash
uv run python main.py --video assets/121364_0.mp4 --run-name my_run
```

Output goes to `outputs/video_tracking/<run-name>/`. For CSVs, reports, heatmaps and other analytics, use the `match-outputs` skill.

## Common flags

| Flag | Effect (default) |
|---|---|
| `--device`, `--ball-device` | Device for tracker and ball models (`mps`) |
| `--pitch-device` | Device for pitch keypoint model (`cpu`) |
| `--vid-stride N` | Process every Nth frame (1) |
| `--disable-team-assignment` | Skip K-Means team clustering |
| `--disable-possession` | Skip ball possession detection |
| `--debug-keypoints` | Draw keypoint debug overlay on the team video (last 100 frames) |
| `--debug-homography-diag` | Print per-frame homography diagnostics |
| `--homography-keypoint-conf-threshold` | Keypoint confidence gate (0.5) |
| `--homography-min-points` | Minimum keypoints to solve homography (6) |

`uv run python main.py --help` lists the rest.

## Models (`models/`)

Not committed. Download with `bash scripts/download_models.sh`.

| Default weights | Role | Override |
|---|---|---|
| `best_players_gk_1280_s_e300.pt` | Player/goalkeeper/referee detector, imgsz 1280 | `--tracker-weights` |
| `pitch_kpts32_y8s_640_e500_AO.pt` | 32 pitch keypoints, imgsz 640 | `--pitch-weights` |
| `ball_tracking_1280_e300.pt` | Ball, 640×640 slices | `--ball-weights` |

The other `.pt` files in `models/` are experimental alternatives.
