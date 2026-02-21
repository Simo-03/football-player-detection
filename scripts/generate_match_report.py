import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def _require_columns(df: pd.DataFrame, cols: Iterable[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def _parse_classes(raw: str) -> List[str]:
    classes = [x.strip() for x in raw.split(",") if x.strip()]
    if not classes:
        raise ValueError("At least one class must be provided in --classes")
    return classes


def _pitch_valid_mask(df: pd.DataFrame) -> pd.Series:
    if "pitch_point_valid" in df.columns:
        return df["pitch_point_valid"].fillna(0).astype(int) == 1

    # Fallback for older CSVs without pitch_point_valid.
    x_ok = pd.to_numeric(df["pitch_x_m"], errors="coerce").notna()
    y_ok = pd.to_numeric(df["pitch_y_m"], errors="coerce").notna()
    return x_ok & y_ok & (df["pitch_x_m"] >= 0) & (df["pitch_y_m"] >= 0)


def _stable_team_id(track_df: pd.DataFrame) -> int:
    valid = track_df["team_id"][track_df["team_id"] >= 0]
    if valid.empty:
        return -1
    return int(valid.mode().iloc[0])


def _track_metrics(track_df: pd.DataFrame, fps: float) -> Dict[str, float]:
    d = track_df.sort_values("frame").copy()
    frames_seen = int(d["frame"].nunique())
    seconds_seen = float(frames_seen / fps) if fps > 0 else 0.0

    valid = d[d["_pitch_valid"]].copy()
    valid = valid.sort_values("frame")

    total_distance_m = 0.0
    avg_speed_mps = 0.0
    max_speed_mps = 0.0
    avg_accel_mps2 = 0.0
    top_speed_time_s = np.nan
    total_elapsed_s = 0.0

    if len(valid) >= 2:
        frames = valid["frame"].to_numpy(dtype=np.int64)
        xs = valid["pitch_x_m"].to_numpy(dtype=np.float64)
        ys = valid["pitch_y_m"].to_numpy(dtype=np.float64)

        d_frames = np.diff(frames)
        dx = np.diff(xs)
        dy = np.diff(ys)
        good = d_frames > 0

        if np.any(good):
            dt = d_frames[good] / fps
            dist = np.hypot(dx[good], dy[good])
            speeds = dist / dt

            total_distance_m = float(dist.sum())
            total_elapsed_s = float(dt.sum())
            avg_speed_mps = float(total_distance_m / total_elapsed_s) if total_elapsed_s > 0 else 0.0

            i_max = int(np.argmax(speeds))
            max_speed_mps = float(speeds[i_max])
            end_frames = frames[1:][good]
            top_speed_time_s = float(end_frames[i_max] / fps)

            if len(speeds) >= 2:
                speed_times = end_frames / fps
                d_speed = np.diff(speeds)
                d_time = np.diff(speed_times)
                accel_good = d_time > 0
                if np.any(accel_good):
                    accels = np.abs(d_speed[accel_good] / d_time[accel_good])
                    avg_accel_mps2 = float(accels.mean())

    return {
        "frames_seen": frames_seen,
        "seconds_seen": seconds_seen,
        "distance_m": float(total_distance_m),
        "avg_speed_mps": float(avg_speed_mps),
        "max_speed_mps": float(max_speed_mps),
        "avg_accel_mps2": float(avg_accel_mps2),
        "top_speed_time_s": float(top_speed_time_s) if np.isfinite(top_speed_time_s) else np.nan,
        "_movement_elapsed_s": float(total_elapsed_s),
    }


def build_player_summary(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    rows = []
    for track_id, g in df.groupby("track_id", sort=True):
        metrics = _track_metrics(g, fps=fps)
        rows.append(
            {
                "track_id": int(track_id),
                "team_id": _stable_team_id(g),
                "frames_seen": metrics["frames_seen"],
                "seconds_seen": metrics["seconds_seen"],
                "distance_m": metrics["distance_m"],
                "avg_speed_mps": metrics["avg_speed_mps"],
                "max_speed_mps": metrics["max_speed_mps"],
                "avg_accel_mps2": metrics["avg_accel_mps2"],
                "top_speed_time_s": metrics["top_speed_time_s"],
                "_movement_elapsed_s": metrics["_movement_elapsed_s"],
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(
            columns=[
                "track_id",
                "team_id",
                "frames_seen",
                "seconds_seen",
                "distance_m",
                "avg_speed_mps",
                "max_speed_mps",
                "avg_accel_mps2",
                "top_speed_time_s",
                "_movement_elapsed_s",
            ]
        )

    return out.sort_values(["team_id", "track_id"]).reset_index(drop=True)


def build_team_summary(
    filtered_df: pd.DataFrame,
    player_summary: pd.DataFrame,
) -> pd.DataFrame:
    players = player_summary[player_summary["team_id"] >= 0].copy()
    if players.empty:
        return pd.DataFrame(
            columns=[
                "team_id",
                "total_distance_m",
                "mean_player_distance_m",
                "median_player_distance_m",
                "mean_team_speed_mps",
                "avg_active_players_per_frame",
            ]
        )

    # Use stable per-track team labels (mode) to avoid frame-level team flicker.
    stable_team_map = players.set_index("track_id")["team_id"].to_dict()
    active = filtered_df[filtered_df["track_id"].isin(stable_team_map.keys())].copy()
    active["stable_team_id"] = active["track_id"].map(stable_team_map)

    min_frame = int(filtered_df["frame"].min())
    max_frame = int(filtered_df["frame"].max())
    full_frame_index = pd.RangeIndex(start=min_frame, stop=max_frame + 1)

    rows = []
    for team_id, g in players.groupby("team_id", sort=True):
        total_distance_m = float(g["distance_m"].sum())
        mean_player_distance_m = float(g["distance_m"].mean())
        median_player_distance_m = float(g["distance_m"].median())

        elapsed_s = float(g["_movement_elapsed_s"].sum())
        mean_team_speed_mps = float(total_distance_m / elapsed_s) if elapsed_s > 0 else 0.0

        team_active = active[active["stable_team_id"] == team_id]
        per_frame_counts = team_active.groupby("frame")["track_id"].nunique().reindex(full_frame_index, fill_value=0)
        avg_active_players_per_frame = float(per_frame_counts.mean()) if len(per_frame_counts) else 0.0

        rows.append(
            {
                "team_id": int(team_id),
                "total_distance_m": total_distance_m,
                "mean_player_distance_m": mean_player_distance_m,
                "median_player_distance_m": median_player_distance_m,
                "mean_team_speed_mps": mean_team_speed_mps,
                "avg_active_players_per_frame": avg_active_players_per_frame,
            }
        )

    return pd.DataFrame(rows).sort_values("team_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate player/team match reports from tracks.csv"
    )
    parser.add_argument(
        "--tracks",
        required=True,
        help="Path to tracks.csv",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=25.0,
        help="Video FPS used for time-based metrics (default: 25.0)",
    )
    parser.add_argument(
        "--classes",
        default="Player,Goalkeeper",
        help="Comma-separated classes to include (default: Player,Goalkeeper)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for output CSVs (default: same directory as tracks.csv)",
    )
    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError(f"--fps must be > 0, got {args.fps}")

    tracks_path = Path(args.tracks)
    if not tracks_path.exists():
        raise FileNotFoundError(f"tracks.csv not found: {tracks_path}")

    output_dir = Path(args.output_dir) if args.output_dir else tracks_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    player_csv = output_dir / "player_summary.csv"
    team_csv = output_dir / "team_summary.csv"

    classes = _parse_classes(args.classes)
    df = pd.read_csv(tracks_path)
    _require_columns(df, ["frame", "track_id", "cls_name", "team_id", "pitch_x_m", "pitch_y_m"], str(tracks_path))

    d = df[df["cls_name"].isin(classes)].copy()
    d = d[d["track_id"] >= 0].copy()
    d["frame"] = pd.to_numeric(d["frame"], errors="coerce").fillna(-1).astype(int)
    d["track_id"] = pd.to_numeric(d["track_id"], errors="coerce").fillna(-1).astype(int)
    d["team_id"] = pd.to_numeric(d["team_id"], errors="coerce").fillna(-1).astype(int)
    d["pitch_x_m"] = pd.to_numeric(d["pitch_x_m"], errors="coerce")
    d["pitch_y_m"] = pd.to_numeric(d["pitch_y_m"], errors="coerce")
    d = d[d["frame"] >= 0].copy()
    d["_pitch_valid"] = _pitch_valid_mask(d)

    player_summary = build_player_summary(d, fps=args.fps)
    player_summary.to_csv(
        player_csv,
        index=False,
        columns=[
            "track_id",
            "team_id",
            "frames_seen",
            "seconds_seen",
            "distance_m",
            "avg_speed_mps",
            "max_speed_mps",
            "avg_accel_mps2",
            "top_speed_time_s",
        ],
    )

    team_summary = build_team_summary(filtered_df=d, player_summary=player_summary)
    team_summary.to_csv(
        team_csv,
        index=False,
        columns=[
            "team_id",
            "total_distance_m",
            "mean_player_distance_m",
            "median_player_distance_m",
            "mean_team_speed_mps",
            "avg_active_players_per_frame",
        ],
    )

    print(f"Wrote player summary: {player_csv}")
    print(f"Wrote team summary: {team_csv}")
    print(f"Players: {len(player_summary)} | Teams: {len(team_summary)}")


if __name__ == "__main__":
    main()
