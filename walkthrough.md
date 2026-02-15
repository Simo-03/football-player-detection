# K-Means Team Assignment Walkthrough

I have implemented a robust K-means clustering system to assign players to teams based on their jersey colors.

## Features Implemented

### 1. Robust Team Assigner (`src/analytics/team_assignment.py`)
- **Center-Center Cropping**: focus on the central 50% of the upper body to avoid background and shorts.
- **Grass Masking**: HSV-based masking to remove green background pixels from the color analysis.
- **Robust Features**: Uses median LAB color statistics instead of raw pixels or simple means.
- **Two-Stage Fitting**: Collects data from the first 60 frames (subsampled) before training the model.
- **Canonicalization**: Sorts team centroids to ensure "Team 0" is consistently defined (preventing label flipping between runs).
- **Temporal Smoothing**: Uses Exponential Moving Average (EMA) on player features to ensure stable team assignments even with motion blur or partial occlusion.

### 2. Core & Vision Updates
- **`src/core/types.py`**: Added `team_id` and `team_conf` to `Track`/`Detection` and `img` to `FrameData`.
- **`src/vision/tracker.py`**: Updated to pass the video frame image to the analytic pipeline.

### 3. Integration
- **`main.py`**: Integrated `TeamAssigner` into the processing loop.

## Verification

### Unit Tests
I created `scripts/test_team_assignment.py` to test the logic in isolation.
Run with:
```bash
PYTHONPATH=. uv run scripts/test_team_assignment.py
```

### Full Pipeline
Run the main script to process the video:
```bash
PYTHONPATH=. uv run main.py
```
*Note: Dependencies are managed via `uv`.*

## Outcomes
The system now produces:
1.  **`tracks.csv`**: Contains `team_id` (0 or 1) and `team_conf` columns.
2.  **`tracking.mp4`**: Visualizes the tracking results with team-colored bounding boxes and labels.

Both files are located in `outputs/video_tracking/botsort_test/` (no nested directories).

## Evaluation Results
- **Accuracy**: 84.35% (Verified against manual ground truth).
- **Stability**: ~99% (Switch rate 1.08%).
- **Bias**: The model is highly precise for Team 1 (Blue) but misses some players, defaulting them to Team 0 (Red).

## Files to Commit
These are the files modified or created during this task:

### Modified
- `main.py` (Integration, Video Visualization, Path Fixes)
- `src/core/types.py` (Added `team_id`, `img`)
- `src/vision/tracker.py` (Yield frame image, `exist_ok=True`)
- `src/io/csv_writer.py` (Added `team_id` column)

### Created
- `src/analytics/team_assignment.py` (Core Logic)
- `scripts/test_team_assignment.py` (Unit Tests)
- `scripts/evaluate_teams.py` (Accuracy Script)
- `scripts/verify_team_stability.py` (Stability Script)
