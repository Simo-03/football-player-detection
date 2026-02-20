import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


DEFAULT_CLASSES = ["Player", "Goalkeeper", "Referee"]


def _require_columns(df: pd.DataFrame, cols: Iterable[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def load_tracks(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Tracks CSV not found: {path}")
    df = pd.read_csv(path)
    _require_columns(
        df,
        [
            "frame",
            "track_id",
            "cls_name",
            "pitch_point_valid",
            "homography_valid",
            "homography_used_fallback",
            "homography_stale_frames",
            "homography_inlier_ratio",
            "homography_reproj_error_m",
            "pitch_x_m",
            "pitch_y_m",
        ],
        str(path),
    )
    return df


def build_jumps(df: pd.DataFrame, classes: List[str]) -> pd.DataFrame:
    d = df[(df["cls_name"].isin(classes)) & (df["pitch_point_valid"] == 1)].copy()
    if d.empty:
        return d

    d = d.sort_values(["track_id", "frame"])
    d["prev_frame"] = d.groupby("track_id")["frame"].shift(1)
    d["prev_x"] = d.groupby("track_id")["pitch_x_m"].shift(1)
    d["prev_y"] = d.groupby("track_id")["pitch_y_m"].shift(1)
    d["jump_m"] = np.hypot(d["pitch_x_m"] - d["prev_x"], d["pitch_y_m"] - d["prev_y"])
    d = d[(d["frame"] - d["prev_frame"]) == 1].copy()
    return d


def scalar_metrics(df: pd.DataFrame, classes: List[str]) -> Dict[str, float]:
    frame_df = (
        df.groupby("frame", as_index=False)
        .agg(
            homography_valid=("homography_valid", "max"),
            homography_used_fallback=("homography_used_fallback", "max"),
            homography_stale_frames=("homography_stale_frames", "max"),
            homography_inlier_ratio=("homography_inlier_ratio", "max"),
            homography_reproj_error_m=("homography_reproj_error_m", "max"),
        )
        .sort_values("frame")
    )

    player_df = df[df["cls_name"].isin(classes)]
    projected_ratio = (
        float((player_df["pitch_point_valid"] == 1).mean() * 100.0)
        if len(player_df)
        else 0.0
    )

    jumps = build_jumps(df, classes)
    has_jumps = len(jumps) > 0

    metrics = {
        "frames": int(frame_df["frame"].nunique()),
        "tracks_rows": int(len(df)),
        "homography_valid_pct": float(frame_df["homography_valid"].mean() * 100.0),
        "fallback_pct": float(frame_df["homography_used_fallback"].mean() * 100.0),
        "avg_stale_frames": float(frame_df["homography_stale_frames"].mean()),
        "projected_points_pct": projected_ratio,
        "jump_pairs": int(len(jumps)),
        "jump_p50_m": float(jumps["jump_m"].quantile(0.50)) if has_jumps else 0.0,
        "jump_p90_m": float(jumps["jump_m"].quantile(0.90)) if has_jumps else 0.0,
        "jump_p95_m": float(jumps["jump_m"].quantile(0.95)) if has_jumps else 0.0,
        "jump_p99_m": float(jumps["jump_m"].quantile(0.99)) if has_jumps else 0.0,
        "jump_max_m": float(jumps["jump_m"].max()) if has_jumps else 0.0,
        "jump_ge_5m_pct": float((jumps["jump_m"] >= 5).mean() * 100.0) if has_jumps else 0.0,
        "jump_ge_8m_pct": float((jumps["jump_m"] >= 8).mean() * 100.0) if has_jumps else 0.0,
        "jump_ge_12m_pct": float((jumps["jump_m"] >= 12).mean() * 100.0) if has_jumps else 0.0,
        "jump_ge_20m_pct": float((jumps["jump_m"] >= 20).mean() * 100.0) if has_jumps else 0.0,
    }
    return metrics


def print_metrics(title: str, metrics: Dict[str, float]) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Frames: {metrics['frames']}")
    print(f"Rows: {metrics['tracks_rows']}")
    print(f"Homography valid rate: {metrics['homography_valid_pct']:.2f}%")
    print(f"Homography fallback rate: {metrics['fallback_pct']:.2f}%")
    print(f"Average stale frames: {metrics['avg_stale_frames']:.3f}")
    print(f"Projected point rate (selected classes): {metrics['projected_points_pct']:.2f}%")
    print(f"Jump pairs: {metrics['jump_pairs']}")
    print(f"Jump p50 / p90 / p95 / p99 (m): {metrics['jump_p50_m']:.3f} / {metrics['jump_p90_m']:.3f} / {metrics['jump_p95_m']:.3f} / {metrics['jump_p99_m']:.3f}")
    print(f"Jump max (m): {metrics['jump_max_m']:.3f}")
    print(f"Jump >=5m: {metrics['jump_ge_5m_pct']:.2f}%")
    print(f"Jump >=8m: {metrics['jump_ge_8m_pct']:.2f}%")
    print(f"Jump >=12m: {metrics['jump_ge_12m_pct']:.2f}%")
    print(f"Jump >=20m: {metrics['jump_ge_20m_pct']:.2f}%")


def print_comparison(base: Dict[str, float], current: Dict[str, float]) -> None:
    keys = [
        "homography_valid_pct",
        "fallback_pct",
        "projected_points_pct",
        "jump_ge_8m_pct",
        "jump_ge_12m_pct",
        "jump_ge_20m_pct",
        "jump_p95_m",
        "jump_max_m",
    ]
    print("=" * 60)
    print("Comparison (Current - Baseline)")
    print("=" * 60)
    for k in keys:
        delta = current[k] - base[k]
        sign = "+" if delta >= 0 else ""
        print(f"{k}: {current[k]:.3f} vs {base[k]:.3f} ({sign}{delta:.3f})")


def print_worst_frames(df: pd.DataFrame, classes: List[str], top_k: int = 15) -> None:
    jumps = build_jumps(df, classes)
    if jumps.empty:
        print("No jump data available for worst-frame analysis.")
        return

    by_frame = (
        jumps.groupby("frame", as_index=False)
        .agg(
            jump_ge_8m=("jump_m", lambda s: int((s >= 8).sum())),
            jump_ge_12m=("jump_m", lambda s: int((s >= 12).sum())),
            jump_ge_20m=("jump_m", lambda s: int((s >= 20).sum())),
            jump_max_m=("jump_m", "max"),
            jump_median_m=("jump_m", "median"),
        )
        .sort_values(["jump_ge_12m", "jump_ge_20m", "jump_max_m"], ascending=False)
        .head(top_k)
    )

    frame_meta = (
        df.groupby("frame", as_index=False)
        .agg(
            homography_valid=("homography_valid", "max"),
            homography_used_fallback=("homography_used_fallback", "max"),
            homography_stale_frames=("homography_stale_frames", "max"),
            homography_inlier_ratio=("homography_inlier_ratio", "max"),
            homography_reproj_error_m=("homography_reproj_error_m", "max"),
        )
    )
    report = by_frame.merge(frame_meta, on="frame", how="left")

    print("=" * 60)
    print("Worst Frames (Jump Instability)")
    print("=" * 60)
    print(report.to_string(index=False))


def parse_classes(raw: str) -> List[str]:
    return [c.strip() for c in raw.split(",") if c.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate homography and projected-track stability metrics.")
    parser.add_argument("--tracks", required=True, help="Path to current tracks.csv")
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional path to baseline tracks.csv for before-vs-after comparison",
    )
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="Comma-separated classes to include for jump metrics (default: Player,Goalkeeper,Referee)",
    )
    parser.add_argument(
        "--top-k-frames",
        type=int,
        default=15,
        help="How many worst frames to print",
    )
    args = parser.parse_args()

    classes = parse_classes(args.classes)
    current_df = load_tracks(args.tracks)
    current_metrics = scalar_metrics(current_df, classes)
    print_metrics("Current", current_metrics)
    print_worst_frames(current_df, classes, top_k=args.top_k_frames)

    if args.baseline:
        baseline_df = load_tracks(args.baseline)
        baseline_metrics = scalar_metrics(baseline_df, classes)
        print_metrics("Baseline", baseline_metrics)
        print_comparison(baseline_metrics, current_metrics)


if __name__ == "__main__":
    main()
