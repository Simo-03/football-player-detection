import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import pandas as pd


def _parse_views(raw: str) -> set[str]:
    views = {x.strip().lower() for x in raw.split(",") if x.strip()}
    valid = {"allplayers", "team", "topk", "player"}
    unknown = sorted(views - valid)
    if unknown:
        raise ValueError(f"Unknown view(s) {unknown}. Valid: {sorted(valid)}")
    if not views:
        raise ValueError("At least one view must be provided in --views")
    return views


def _parse_classes(raw: str) -> List[str]:
    classes = [x.strip() for x in raw.split(",") if x.strip()]
    if not classes:
        raise ValueError("At least one class must be provided in --classes")
    return classes


def _require_columns(df: pd.DataFrame, cols: Iterable[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source} missing required columns: {missing}")


def _load_pitch_dims(world_points_json: Path) -> Tuple[float, float]:
    if not world_points_json.exists():
        raise FileNotFoundError(f"Pitch config not found: {world_points_json}")

    with open(world_points_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    pitch = data.get("pitch", {})
    return float(pitch.get("length_m", 105.0)), float(pitch.get("width_m", 68.0))


def _world_to_canvas(
    x_m: float,
    y_m: float,
    pitch_length_m: float,
    pitch_width_m: float,
    width_px: int,
    height_px: int,
) -> Tuple[int, int]:
    x_px = int(np.clip((x_m / pitch_length_m) * (width_px - 1), 0, width_px - 1))
    y_px = int(np.clip((y_m / pitch_width_m) * (height_px - 1), 0, height_px - 1))
    return x_px, y_px


def _draw_pitch(width_px: int, height_px: int, pitch_length_m: float, pitch_width_m: float) -> np.ndarray:
    canvas = np.full((height_px, width_px, 3), (38, 130, 56), dtype=np.uint8)
    line_color = (240, 240, 240)

    def pt(x_m: float, y_m: float) -> Tuple[int, int]:
        return _world_to_canvas(x_m, y_m, pitch_length_m, pitch_width_m, width_px, height_px)

    cv2.rectangle(canvas, pt(0.0, 0.0), pt(pitch_length_m, pitch_width_m), line_color, 2, lineType=cv2.LINE_AA)
    cv2.line(canvas, pt(pitch_length_m / 2.0, 0.0), pt(pitch_length_m / 2.0, pitch_width_m), line_color, 2, lineType=cv2.LINE_AA)

    center = pt(pitch_length_m / 2.0, pitch_width_m / 2.0)
    radius_px = max(int((9.15 / pitch_length_m) * (width_px - 1)), 1)
    cv2.circle(canvas, center, radius_px, line_color, 1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, 2, line_color, -1, lineType=cv2.LINE_AA)

    cv2.rectangle(canvas, pt(0.0, 13.84), pt(16.5, 54.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, pt(pitch_length_m - 16.5, 13.84), pt(pitch_length_m, 54.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, pt(0.0, 24.84), pt(5.5, 43.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, pt(pitch_length_m - 5.5, 24.84), pt(pitch_length_m, 43.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt(11.0, pitch_width_m / 2.0), 2, line_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt(pitch_length_m - 11.0, pitch_width_m / 2.0), 2, line_color, -1, lineType=cv2.LINE_AA)
    return canvas


def _pitch_valid_mask(df: pd.DataFrame) -> pd.Series:
    if "pitch_point_valid" in df.columns:
        return df["pitch_point_valid"].fillna(0).astype(int) == 1
    return (
        pd.to_numeric(df["pitch_x_m"], errors="coerce").notna()
        & pd.to_numeric(df["pitch_y_m"], errors="coerce").notna()
    )


def _stable_team_id(track_df: pd.DataFrame) -> int:
    valid = track_df["team_id"][track_df["team_id"] >= 0]
    if valid.empty:
        return -1
    return int(valid.mode().iloc[0])


def _build_track_data(
    df: pd.DataFrame,
    pitch_length_m: float,
    pitch_width_m: float,
    width_px: int,
    height_px: int,
    min_points: int,
    min_reliable_frames: int,
    max_gap_frames: int,
) -> pd.DataFrame:
    rows = []
    for track_id, g in df.groupby("track_id", sort=True):
        d = g.sort_values("frame").copy()

        team_id = _stable_team_id(d)
        cls_name = str(d["cls_name"].iloc[0])

        frames = d["frame"].to_numpy(dtype=np.int64)
        xs = d["pitch_x_m"].to_numpy(dtype=np.float64)
        ys = d["pitch_y_m"].to_numpy(dtype=np.float64)
        if len(xs) == 0:
            continue

        frames_seen = int(d["frame"].nunique())

        # Distance in meters from local consecutive projected points only.
        dist_m = 0.0
        if len(xs) >= 2:
            d_frames = np.diff(frames)
            dx = np.diff(xs)
            dy = np.diff(ys)
            good = (d_frames >= 1) & (d_frames <= max_gap_frames)
            if np.any(good):
                dist_m = float(np.hypot(dx[good], dy[good]).sum())

        pts = [
            _world_to_canvas(
                float(x_m),
                float(y_m),
                pitch_length_m=pitch_length_m,
                pitch_width_m=pitch_width_m,
                width_px=width_px,
                height_px=height_px,
            )
            for x_m, y_m in zip(xs, ys)
        ]

        # Remove consecutive duplicate pixels to avoid zero-length poly segments.
        dedup_pts: List[Tuple[int, int]] = []
        for p in pts:
            if not dedup_pts or dedup_pts[-1] != p:
                dedup_pts.append(p)

        if len(dedup_pts) < min_points:
            continue

        rows.append(
            {
                "track_id": int(track_id),
                "team_id": int(team_id),
                "cls_name": cls_name,
                "distance_m": dist_m,
                "num_points": int(len(dedup_pts)),
                "frames_seen": frames_seen,
                "is_reliable": int(frames_seen >= min_reliable_frames),
                "polyline": dedup_pts,
            }
        )

    return pd.DataFrame(rows)


def _draw_polylines(
    base: np.ndarray,
    tracks: pd.DataFrame,
    color_fn,
    line_thickness: int,
) -> np.ndarray:
    out = base.copy()
    for _, r in tracks.iterrows():
        pts = np.array(r["polyline"], dtype=np.int32)
        if len(pts) < 2:
            continue
        color = color_fn(r)
        cv2.polylines(out, [pts], isClosed=False, color=color, thickness=line_thickness, lineType=cv2.LINE_AA)
        cv2.circle(out, tuple(pts[-1]), 2, color, -1, lineType=cv2.LINE_AA)
    return out


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _draw_header(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, lineType=cv2.LINE_AA)
    return out


def _render_all_players_view(
    base: np.ndarray,
    track_data: pd.DataFrame,
    output_dir: Path,
    line_thickness: int,
) -> Path:
    d = track_data.copy()
    title = f"All Players Trajectories | tracks={len(d)}"
    out_path = output_dir / "all_players_trajectories.png"

    def color_fn(row):
        if row["team_id"] == 0:
            return (0, 0, 255)  # red
        if row["team_id"] == 1:
            return (255, 0, 0)  # blue
        return (180, 180, 180)  # unknown

    img = _draw_polylines(base=base, tracks=d, color_fn=color_fn, line_thickness=line_thickness)
    img = _draw_header(img, title)
    _save_image(out_path, img)
    return out_path


def _render_team_view(
    base: np.ndarray,
    team_tracks: pd.DataFrame,
    output_dir: Path,
    line_thickness: int,
    team_id: int,
) -> Path:
    d = team_tracks.copy()
    title = f"Team Trajectories | team={team_id} tracks={len(d)}"
    out_path = output_dir / f"team_{team_id}_trajectories.png"

    def color_fn(_row):
        return (0, 220, 255)  # yellow-ish

    img = _draw_polylines(base=base, tracks=d, color_fn=color_fn, line_thickness=line_thickness)
    img = _draw_header(img, title)
    _save_image(out_path, img)
    return out_path


def _render_topk_view(
    base: np.ndarray,
    track_data: pd.DataFrame,
    output_dir: Path,
    line_thickness: int,
    top_k: int,
) -> Tuple[Path, pd.DataFrame]:
    reliable = track_data[track_data["is_reliable"] == 1].copy()
    source = reliable if not reliable.empty else track_data
    d = source.sort_values("distance_m", ascending=False).head(top_k).copy()

    palette = [
        (0, 255, 255),   # yellow
        (255, 128, 0),   # orange-ish blue space
        (255, 0, 255),   # magenta
        (0, 255, 0),     # green
        (255, 255, 0),   # cyan
        (80, 80, 255),   # red-ish
    ]

    def color_fn(row):
        idx = int(np.where(d["track_id"].to_numpy() == row["track_id"])[0][0])
        return palette[idx % len(palette)]

    img = _draw_polylines(base=base, tracks=d, color_fn=color_fn, line_thickness=line_thickness)
    qualifier = "reliable" if source is reliable else "all"
    img = _draw_header(img, f"Top-{top_k} Distance Trajectories ({qualifier})")

    y = 56
    for i, (_, r) in enumerate(d.iterrows(), start=1):
        color = palette[(i - 1) % len(palette)]
        label = f"{i}) track={int(r['track_id'])} team={int(r['team_id'])} dist={r['distance_m']:.1f}m"
        cv2.putText(img, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, lineType=cv2.LINE_AA)
        y += 24

    out_path = output_dir / f"top_{top_k}_trajectories.png"
    _save_image(out_path, img)
    return out_path, d


def _render_player_view(
    base: np.ndarray,
    track_data: pd.DataFrame,
    output_dir: Path,
    line_thickness: int,
    player_track_id: int,
) -> Path:
    d = track_data[track_data["track_id"] == player_track_id].copy()
    if d.empty:
        raise ValueError(f"track_id={player_track_id} not found after filtering.")

    row = d.iloc[0]
    img = _draw_polylines(
        base=base,
        tracks=d,
        color_fn=lambda _r: (0, 255, 255),
        line_thickness=max(2, line_thickness),
    )
    title = (
        f"Player Trajectory | track={int(row['track_id'])} "
        f"team={int(row['team_id'])} dist={row['distance_m']:.1f}m points={int(row['num_points'])}"
    )
    img = _draw_header(img, title)
    out_path = output_dir / f"player_{player_track_id}_trajectory.png"
    _save_image(out_path, img)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pitch trajectory views from tracks.csv")
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument(
        "--world-points-json",
        default="configs/pitch_kpts32_world.json",
        help="Path to pitch world-points JSON (default: configs/pitch_kpts32_world.json)",
    )
    parser.add_argument(
        "--views",
        default="allplayers,team,topk,player",
        help="Comma-separated views: allplayers,team,topk,player (default: allplayers,team,topk,player)",
    )
    parser.add_argument(
        "--classes",
        default="Player,Goalkeeper",
        help="Comma-separated classes to include (default: Player,Goalkeeper)",
    )
    parser.add_argument("--output-dir", default=None, help="Output folder (default: <tracks parent>/trajectories)")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k players by distance for topk view (default: 3)")
    parser.add_argument(
        "--player-track-id",
        type=int,
        default=None,
        help="Track ID for player view. If omitted and player view requested, auto-select top-distance player.",
    )
    parser.add_argument(
        "--team-id",
        type=int,
        default=None,
        help="Team ID for team view. If omitted and team view is requested, renders one image per available team.",
    )
    parser.add_argument("--width", type=int, default=1000, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=648, help="Output height in pixels")
    parser.add_argument("--line-thickness", type=int, default=1, help="Polyline thickness (default: 1)")
    parser.add_argument(
        "--min-points",
        type=int,
        default=8,
        help="Minimum polyline points per track to include (default: 8)",
    )
    parser.add_argument(
        "--min-reliable-frames",
        type=int,
        default=25,
        help="Tracks below this frame count are marked unreliable for ranking (default: 25)",
    )
    parser.add_argument(
        "--max-gap-frames",
        type=int,
        default=1,
        help="Distance ranking uses only segments with frame gap <= this value (default: 1)",
    )
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError(f"--top-k must be > 0, got {args.top_k}")
    if args.line_thickness <= 0:
        raise ValueError(f"--line-thickness must be > 0, got {args.line_thickness}")
    if args.min_points <= 1:
        raise ValueError(f"--min-points must be > 1, got {args.min_points}")
    if args.min_reliable_frames <= 0:
        raise ValueError(f"--min-reliable-frames must be > 0, got {args.min_reliable_frames}")
    if args.max_gap_frames <= 0:
        raise ValueError(f"--max-gap-frames must be > 0, got {args.max_gap_frames}")

    tracks_path = Path(args.tracks)
    if not tracks_path.exists():
        raise FileNotFoundError(f"tracks.csv not found: {tracks_path}")

    output_dir = Path(args.output_dir) if args.output_dir else tracks_path.parent / "trajectories"
    output_dir.mkdir(parents=True, exist_ok=True)

    views = _parse_views(args.views)
    classes = _parse_classes(args.classes)
    pitch_length_m, pitch_width_m = _load_pitch_dims(Path(args.world_points_json))
    base = _draw_pitch(args.width, args.height, pitch_length_m, pitch_width_m)

    df = pd.read_csv(tracks_path)
    _require_columns(df, ["frame", "track_id", "cls_name", "team_id", "pitch_x_m", "pitch_y_m"], str(tracks_path))
    d = df[df["cls_name"].isin(classes)].copy()
    d["frame"] = pd.to_numeric(d["frame"], errors="coerce").fillna(-1).astype(int)
    d["track_id"] = pd.to_numeric(d["track_id"], errors="coerce").fillna(-1).astype(int)
    d["team_id"] = pd.to_numeric(d["team_id"], errors="coerce").fillna(-1).astype(int)
    d["pitch_x_m"] = pd.to_numeric(d["pitch_x_m"], errors="coerce")
    d["pitch_y_m"] = pd.to_numeric(d["pitch_y_m"], errors="coerce")
    d = d[d["frame"] >= 0]
    d = d[d["track_id"] >= 0]
    valid_mask = _pitch_valid_mask(d)
    d = d[valid_mask].copy()

    track_data = _build_track_data(
        df=d,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        width_px=args.width,
        height_px=args.height,
        min_points=args.min_points,
        min_reliable_frames=args.min_reliable_frames,
        max_gap_frames=args.max_gap_frames,
    )
    if track_data.empty:
        raise ValueError("No tracks left after filtering. Try lowering --min-points or checking input data.")

    saved: Dict[str, Path] = {}

    if "allplayers" in views:
        saved["allplayers"] = _render_all_players_view(
            base=base,
            track_data=track_data,
            output_dir=output_dir,
            line_thickness=args.line_thickness,
        )

    if "team" in views:
        if args.team_id is not None:
            team_tracks = track_data[track_data["team_id"] == args.team_id].copy()
            if team_tracks.empty:
                print(f"team: no tracks found for team_id={args.team_id}")
            else:
                saved[f"team_{args.team_id}"] = _render_team_view(
                    base=base,
                    team_tracks=team_tracks,
                    output_dir=output_dir,
                    line_thickness=max(2, args.line_thickness),
                    team_id=args.team_id,
                )
        else:
            teams = sorted(int(t) for t in track_data["team_id"].unique() if int(t) >= 0)
            if not teams:
                print("team: no valid team IDs found (all were -1)")
            for team_id in teams:
                team_tracks = track_data[track_data["team_id"] == team_id].copy()
                if team_tracks.empty:
                    continue
                saved[f"team_{team_id}"] = _render_team_view(
                    base=base,
                    team_tracks=team_tracks,
                    output_dir=output_dir,
                    line_thickness=max(2, args.line_thickness),
                    team_id=team_id,
                )

    topk_rows = None
    if "topk" in views:
        saved["topk"], topk_rows = _render_topk_view(
            base=base,
            track_data=track_data,
            output_dir=output_dir,
            line_thickness=max(2, args.line_thickness),
            top_k=args.top_k,
        )

    if "player" in views:
        player_track_id = args.player_track_id
        if player_track_id is None:
            if topk_rows is None:
                topk_rows = track_data.sort_values("distance_m", ascending=False).head(max(1, args.top_k)).copy()
            player_track_id = int(topk_rows.iloc[0]["track_id"])
        saved["player"] = _render_player_view(
            base=base,
            track_data=track_data,
            output_dir=output_dir,
            line_thickness=max(2, args.line_thickness),
            player_track_id=player_track_id,
        )

    for key, path in saved.items():
        print(f"{key}: {path}")
    print(f"tracks_used={len(track_data)}")


if __name__ == "__main__":
    main()
