# Football Player Detection & Tracking System - Codebase Walkthrough

This document provides a high-level overview of the current football player detection and tracking system, including the robust team assignment module.

## System Architecture

The system is designed as a linear pipeline:
`Video Input` -> `Tracker (Vision)` -> `Team Assigner (Analytics)` -> `CSV & Video Output`

```mermaid
graph TD
    A[main.py] -->|Orchestrates| B(Tracker)
    B -->|Uses| C[YOLO Model]
    B -->|Produces| D[FrameData / Tracks]
    D -->|Processed by| G(TeamAssigner)
    G -->|Updates| D
    D -->|Consumed by| E(CsvWriter)
    E -->|Writes to| F[tracks.csv]
    D -->|Visualized in| H[tracking.mp4]
```

## Component Breakdown

### 1. Core Data Structures (`src/core/types.py`)

This file defines the "language" spoken between different modules. Using frozen dataclasses ensures data immutability and type safety.

*   **`Track` (The "What")**:
    *   Represents a **single object** (Player 7, Ball, Referee) at a specific moment.
    *   Contains identity (`track_id`), location (`bbox`), and class (`cls_name`).
    *   *Properties*: `center`, `foot_position` (critical for 2D mapping).
    *   *New*: `team_id`, `team_conf`, `kit_feat_ema` (for team assignment smoothing).

*   **`FrameData` (The "When")**:
    *   Represents a **single instant of time** in the video (e.g., Frame #100).
    *   Acts as a container holding the context (`frame_idx`, `width`, `height`) and **a list of all `Track`s** visible at that moment.
    *   *New*: `img` (numpy array) to allow color extraction.

### 2. Vision Engine (`src/vision/tracker.py`)

This module encapsulates the computer vision logic, isolating the specific model implementation (YOLOv8) from the rest of the app.

*   **`Tracker` Class**:
    *   `__init__`: Loads the YOLO model and configures thresholds.
    *   `frames()`: A generator that yields `FrameData` objects one by one. Include `exist_ok=True` to ensure consistent output paths.

### 3. Analytics Engine (`src/analytics/team_assignment.py`)

The logic to classify players into teams based on jersey color.

*   **`TeamAssigner` Class**:
    *   **Preprocessing**: `crop_torso` (focus on jersey) and Grass Masking (remove background).
    *   **Feature Extraction**: Computes robust median LAB color statistics.
    *   **Training (`fit`)**: Collects data from the first 60 frames to learn the two distinct team colors (K-Means).
    *   **Prediction (`predict`)**: Assigns players to teams using EMA smoothing to prevent flickering.

### 4. Input/Output (`src/io/csv_writer.py`)

Handles data persistence.

*   **`CsvWriter` Class**:
    *   `write_frame()`: Takes `FrameData` and writes a row for every track, including `team_id` and `team_conf`.

### 5. Entry Point (`main.py`)

The glue that binds everything together.

1.  Sets up paths (models, inputs, outputs).
2.  Initializes `Tracker` and `TeamAssigner`.
3.  Loops through frames:
    *   **0-60**: Collects color data.
    *   **61**: Trains the Team Assigner.
    *   **60+**: Predicts team for every player.
4.  Writes to `tracks.csv` and draws annotated frames to `tracking.mp4`.

## Outcomes

### Final Outputs

Located in `outputs/video_tracking/botsort_test/`:

1.  **`tracking.mp4` (Team Assignment)**:
    *   **Content**: Custom visualization.
    *   **Visuals**: Bounding boxes colored by Team (Blue/Red).
    *   **Use Case**: Verifying team clustering logic.

2.  **`classico.mp4` (YOLO + BoT-SORT)**:
    *   **Content**: Native tracker output.
    *   **Visuals**: Standard bounding boxes with Track IDs and Class Names.
    *   **Use Case**: Verifying raw detection and tracking performance (ID switches, missed detections).

3.  **`tracks.csv`**:
    *   **Content**: Full numerical data including `team_id` and `team_conf`.

### Evaluation Results

- **Accuracy**: 84.35% (Verified against manual ground truth).
- **Stability**: ~99% (Switch rate 1.08%).
- **Bias**: The model is highly precise for Team 1 (Blue) but misses some players, defaulting them to Team 0 (Red).
