import argparse
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd


def load_pitch_dims(world_points_json: Path) -> Tuple[float, float]:
    """Read pitch length/width (meters) from the homography world-points config."""
    if not world_points_json.exists():
        raise FileNotFoundError(f"Pitch config not found: {world_points_json}")

    with open(world_points_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    pitch = data.get("pitch", {})
    length_m = float(pitch.get("length_m", 105.0))
    width_m = float(pitch.get("width_m", 68.0))
    return length_m, width_m


def world_to_canvas(
    x_m: float,
    y_m: float,
    pitch_length_m: float,
    pitch_width_m: float,
    width_px: int,
    height_px: int,
) -> Tuple[int, int]:
    """Map pitch-space coordinates (meters) to output image pixel coordinates."""
    x_px = int(np.clip((x_m / pitch_length_m) * (width_px - 1), 0, width_px - 1))
    y_px = int(np.clip((y_m / pitch_width_m) * (height_px - 1), 0, height_px - 1))
    return x_px, y_px


def draw_pitch(width_px: int, height_px: int, pitch_length_m: float, pitch_width_m: float) -> np.ndarray:
    """Create a blank pitch image used as the background for the heatmap."""
    canvas = np.full((height_px, width_px, 3), (38, 130, 56), dtype=np.uint8)
    line_color = (240, 240, 240)

    def pt(x_m: float, y_m: float) -> Tuple[int, int]:
        return world_to_canvas(x_m, y_m, pitch_length_m, pitch_width_m, width_px, height_px)

    # Outer boundary.
    cv2.rectangle(canvas, pt(0.0, 0.0), pt(pitch_length_m, pitch_width_m), line_color, 2, lineType=cv2.LINE_AA)

    # Halfway line.
    cv2.line(canvas, pt(pitch_length_m / 2.0, 0.0), pt(pitch_length_m / 2.0, pitch_width_m), line_color, 2, lineType=cv2.LINE_AA)

    # Center circle and spot.
    center = pt(pitch_length_m / 2.0, pitch_width_m / 2.0)
    radius_px = max(int((9.15 / pitch_length_m) * (width_px - 1)), 1)
    cv2.circle(canvas, center, radius_px, line_color, 1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, 2, line_color, -1, lineType=cv2.LINE_AA)

    # Penalty boxes.
    cv2.rectangle(canvas, pt(0.0, 13.84), pt(16.5, 54.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, pt(pitch_length_m - 16.5, 13.84), pt(pitch_length_m, 54.16), line_color, 1, lineType=cv2.LINE_AA)

    # Goal boxes.
    cv2.rectangle(canvas, pt(0.0, 24.84), pt(5.5, 43.16), line_color, 1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, pt(pitch_length_m - 5.5, 24.84), pt(pitch_length_m, 43.16), line_color, 1, lineType=cv2.LINE_AA)

    # Penalty spots.
    cv2.circle(canvas, pt(11.0, pitch_width_m / 2.0), 2, line_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt(pitch_length_m - 11.0, pitch_width_m / 2.0), 2, line_color, -1, lineType=cv2.LINE_AA)

    return canvas


def build_density_map(
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    pitch_length_m: float,
    pitch_width_m: float,
    width_px: int,
    height_px: int,
    blur_sigma_px: float,
) -> np.ndarray:
    """Convert player samples into a normalized 2D density map (0..1)."""
    density = np.zeros((height_px, width_px), dtype=np.float32)

    # Accumulate one vote per projected player position.
    for x_m, y_m in zip(xs_m, ys_m):
        x_px, y_px = world_to_canvas(
            float(x_m),
            float(y_m),
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
            width_px=width_px,
            height_px=height_px,
        )
        density[y_px, x_px] += 1.0

    # Smooth sparse points into a continuous heatmap.
    if blur_sigma_px > 0:
        density = cv2.GaussianBlur(density, ksize=(0, 0), sigmaX=blur_sigma_px, sigmaY=blur_sigma_px)

    # Normalize so color scale is stable across players.
    max_val = float(density.max())
    if max_val > 0:
        density = density / max_val
    return density


def choose_track(df: pd.DataFrame, cls_name: str) -> int:
    """Auto-select a track: class-matching player with the most valid samples."""
    d = df[(df["cls_name"] == cls_name) & (df["pitch_point_valid"] == 1)]
    if d.empty:
        raise ValueError(f"No valid projected points found for class '{cls_name}'.")

    counts = d.groupby("track_id").size().sort_values(ascending=False)
    return int(counts.index[0])


def make_player_heatmap(
    tracks_csv: Path,
    output_path: Path,
    world_points_json: Path,
    track_id: int | None = None,
    cls_name: str = "Player",
    width_px: int = 1000,
    height_px: int = 648,
    blur_sigma_px: float = 14.0,
) -> Tuple[int, int]:
    """
    Build and save one player heatmap image.

    Returns:
        (track_id_used, num_samples_used)
    """
    if not tracks_csv.exists():
        raise FileNotFoundError(f"Tracks CSV not found: {tracks_csv}")

    df = pd.read_csv(tracks_csv)
    required_cols = {"track_id", "cls_name", "pitch_point_valid", "pitch_x_m", "pitch_y_m", "frame", "team_id"}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {tracks_csv}: {missing}")

    if track_id is None:
        # Convenience mode: auto-pick a stable player track.
        track_id = choose_track(df, cls_name=cls_name)

    d = df[
        (df["track_id"] == track_id)
        & (df["cls_name"] == cls_name)
        & (df["pitch_point_valid"] == 1)
    ].copy()
    d = d.sort_values("frame")
    if d.empty:
        raise ValueError(f"No valid projected points for track_id={track_id} and cls_name={cls_name}.")

    pitch_length_m, pitch_width_m = load_pitch_dims(world_points_json)
    base = draw_pitch(width_px, height_px, pitch_length_m, pitch_width_m)

    density = build_density_map(
        xs_m=d["pitch_x_m"].to_numpy(dtype=np.float32),
        ys_m=d["pitch_y_m"].to_numpy(dtype=np.float32),
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        width_px=width_px,
        height_px=height_px,
        blur_sigma_px=blur_sigma_px,
    )

    heat_u8 = (density * 255.0).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)

    alpha = 0.62
    mask = heat_u8 > 0
    out = base.copy()
    # Blend only where density exists, so untouched pitch stays clean.
    out[mask] = cv2.addWeighted(base[mask], 1.0 - alpha, heat_color[mask], alpha, 0)

    team_mode = int(d["team_id"].mode().iloc[0]) if not d["team_id"].mode().empty else -1
    title = f"Player Heatmap | track_id={track_id} team={team_mode} samples={len(d)}"
    cv2.putText(out, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), out)
    if not ok:
        raise RuntimeError(f"Failed to write heatmap image to: {output_path}")

    return track_id, len(d)


def main() -> None:
    """CLI entrypoint for generating per-player heatmaps from tracks.csv."""
    parser = argparse.ArgumentParser(description="Generate per-player heatmap from projected pitch coordinates.")

    # Input files.
    
    parser.add_argument(
        "--tracks",
        default="outputs/video_tracking/botsort_test/tracks.csv",
        help="Path to tracks CSV (default: outputs/video_tracking/botsort_test/tracks.csv)",
    )
    parser.add_argument(
        "--world-points-json",
        default="configs/pitch_kpts32_world.json",
        help="Path to pitch world-points JSON (default: configs/pitch_kpts32_world.json)",
    )

    # Player selection.
    parser.add_argument(
        "--track-id",
        type=int,
        default=None,
        help="Track ID to render. If omitted, auto-selects the player with most valid points.",
    )
    parser.add_argument(
        "--class-name",
        default="Player",
        help="Class filter for heatmap generation (default: Player)",
    )

    # Output controls.
    parser.add_argument(
        "--output",
        default="outputs/video_tracking/botsort_test/heatmaps/player_heatmap.png",
        help="Output image path",
    )
    parser.add_argument("--width", type=int, default=1000, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=648, help="Output height in pixels")
    parser.add_argument("--blur-sigma", type=float, default=14.0, help="Gaussian blur sigma in pixels")
    args = parser.parse_args()

    track_id, num_samples = make_player_heatmap(
        tracks_csv=Path(args.tracks),
        output_path=Path(args.output),
        world_points_json=Path(args.world_points_json),
        track_id=args.track_id,
        cls_name=args.class_name,
        width_px=args.width,
        height_px=args.height,
        blur_sigma_px=args.blur_sigma,
    )
    print(f"Saved heatmap to: {args.output}")
    print(f"track_id={track_id}, class={args.class_name}, samples={num_samples}")


if __name__ == "__main__":
    main()
