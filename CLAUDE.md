# CLAUDE.md

Conventions for this repository.

- Use `uv` (Python 3.13) for everything: `uv sync` to install, `uv run ...` to execute.
- Entry point: `main.py` → `src/app/app.py:run_video_pipeline()`. Each run writes a tracking video and a team/minimap video.
- Pitch coordinates are in **centimeters** (pitch 12000 × 7000), even where names end in `_m`, including the `tracks.csv` columns.
- There is no test suite. Validate by inspecting videos and CSVs in `outputs/`.
