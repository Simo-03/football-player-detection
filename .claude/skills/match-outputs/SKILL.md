---
name: match-outputs
description: Generate heatmaps, trajectory images, match report CSVs, pass networks or tracks.csv from a match video. Use for any post-match analytics output.
---

# Match outputs

Generate outputs with `main.py` flags during a pipeline run. Files go to `outputs/video_tracking/<run-name>/`.

```bash
uv run python main.py --video <video> --run-name <name> --csv --report --trajectories --heatmaps 5 --pass-network
```

| Flag | Output | Generator |
|---|---|---|
| `--csv` | `tracks.csv` (per-frame detections and homography status) | `src/io/csv_writer.py` |
| `--report` | `player_summary.csv`, `team_summary.csv` | `src/io/generate_match_report.py` |
| `--heatmaps N`, `--heatmap-track ID` | `heatmaps/` | `src/io/generate_player_heatmap.py` |
| `--trajectories`, `--trajectory-top-k K`, `--trajectory-track ID` | `trajectories/` | `src/io/generate_pitch_trajectories.py` |
| `--pass-network` | `pass_network/` | `src/io/generate_pass_network.py` |

`--pass-network` produces nothing with `--disable-possession` or `--disable-team-assignment`, or when no pass is detected.

## Known bug: do not use the standalone CLIs on `tracks.csv`

`generate_match_report`, `generate_pitch_trajectories` and `generate_player_heatmap` also have `--tracks` CLIs. They read the `pitch_x_m` / `pitch_y_m` columns as meters, but the pipeline writes centimeters. Results are wrong without any error (empty trajectories, heatmap stuck in a corner, impossible speeds). Use the `main.py` flags until the units are fixed.
