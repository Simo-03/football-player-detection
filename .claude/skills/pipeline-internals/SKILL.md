---
name: pipeline-internals
description: Homography acceptance/fallback logic and team assignment phases. Use when debugging or changing minimap projection or team colors.
---

# Pipeline internals

Values are defaults from `src/app/app.py:run_video_pipeline()`. Check the code if they matter.

## Homography (`src/analytics/homography_simple.py`)

States:
- `valid`: new homography passed all gates.
- `fallback`: current frame rejected, previous H reused for up to 60 frames.
- `invalid`: stale budget used up, no projection until a valid frame.

Gates:

| Gate | Default |
|---|---|
| Minimum inliers | 4 |
| Minimum inlier ratio | 0.5 |
| Minimum inlier x span | 1200 cm |
| Minimum inlier y span | 1000 cm |
| Maximum reprojection error | 120 cm |

## Team assignment (`src/analytics/team_assignment.py`)

K-Means on jersey LAB (a, b) channels with grass masking. `fit()` runs every 5th frame up to frame 60, `train_model()` runs at frame 61, then `predict()` assigns teams with EMA smoothing.
