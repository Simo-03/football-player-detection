import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


MIRROR_MODES = ("identity", "mirror_x", "mirror_y", "mirror_xy")


@dataclass
class HomographyCandidate:
    mode: str
    h_img_to_pitch: Optional[np.ndarray]
    inlier_mask: Optional[np.ndarray]
    num_inliers: int
    inlier_ratio: float
    reproj_error_m: float
    dst_pts: np.ndarray


def _resolve(path_value: str, project_root: Path) -> Path:
    p = Path(path_value).expanduser()
    if not p.is_absolute():
        p = project_root / p
    return p


def _load_world_points(path: Path) -> tuple[float, float, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pitch = data.get("pitch", {})
    pitch_length_m = float(pitch.get("length_m", 105.0))
    pitch_width_m = float(pitch.get("width_m", 68.0))

    keypoints_cfg = data.get("keypoints_m", {})
    if not keypoints_cfg:
        raise ValueError(f"Missing keypoints_m in {path}")

    indexed: Dict[int, np.ndarray] = {}
    for key, value in keypoints_cfg.items():
        idx = int(key) - 1
        if idx < 0:
            raise ValueError(f"Invalid keypoint index in world JSON: {key}")
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Invalid keypoint coordinates in world JSON for key {key}")
        indexed[idx] = np.array([float(value[0]), float(value[1])], dtype=np.float32)

    n = max(indexed.keys()) + 1
    world = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        if i not in indexed:
            raise ValueError(f"Missing world keypoint mapping for index {i + 1:02d}")
        world[i] = indexed[i]
    return pitch_length_m, pitch_width_m, world


def _transform_world_points(
    points: np.ndarray,
    mode: str,
    pitch_length_m: float,
    pitch_width_m: float,
) -> np.ndarray:
    transformed = points.copy()
    if mode in ("mirror_x", "mirror_xy"):
        transformed[:, 0] = pitch_length_m - transformed[:, 0]
    if mode in ("mirror_y", "mirror_xy"):
        transformed[:, 1] = pitch_width_m - transformed[:, 1]
    return transformed


def _median_reprojection_error_m(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    h_img_to_pitch: np.ndarray,
    inlier_mask: Optional[np.ndarray],
) -> float:
    if len(src_pts) == 0:
        return -1.0
    src = src_pts.reshape(-1, 1, 2).astype(np.float32)
    pred_dst = cv2.perspectiveTransform(src, h_img_to_pitch).reshape(-1, 2)
    errs = np.linalg.norm(pred_dst - dst_pts, axis=1)
    if inlier_mask is not None:
        errs = errs[inlier_mask]
    if len(errs) == 0:
        return -1.0
    return float(np.median(errs))


def _fit_best_homography(
    src_pts: np.ndarray,
    dst_pts_base: np.ndarray,
    pitch_length_m: float,
    pitch_width_m: float,
    ransac_thresh_m: float,
    world_mode: str,
) -> HomographyCandidate:
    modes = [world_mode] if world_mode != "auto" else list(MIRROR_MODES)
    candidates: List[HomographyCandidate] = []

    for mode in modes:
        dst_pts = _transform_world_points(dst_pts_base, mode, pitch_length_m, pitch_width_m)
        h_img_to_pitch, mask = cv2.findHomography(
            srcPoints=src_pts,
            dstPoints=dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh_m,
        )
        if h_img_to_pitch is None or mask is None:
            candidates.append(
                HomographyCandidate(
                    mode=mode,
                    h_img_to_pitch=None,
                    inlier_mask=None,
                    num_inliers=0,
                    inlier_ratio=-1.0,
                    reproj_error_m=-1.0,
                    dst_pts=dst_pts,
                )
            )
            continue

        inlier_mask = mask.ravel().astype(bool)
        num_inliers = int(inlier_mask.sum())
        inlier_ratio = float(num_inliers / max(len(src_pts), 1))
        reproj_error = _median_reprojection_error_m(
            src_pts=src_pts,
            dst_pts=dst_pts,
            h_img_to_pitch=h_img_to_pitch,
            inlier_mask=inlier_mask,
        )
        candidates.append(
            HomographyCandidate(
                mode=mode,
                h_img_to_pitch=h_img_to_pitch,
                inlier_mask=inlier_mask,
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                reproj_error_m=reproj_error,
                dst_pts=dst_pts,
            )
        )

    def score(c: HomographyCandidate) -> tuple[float, int, float]:
        return (c.inlier_ratio, c.num_inliers, -c.reproj_error_m if c.reproj_error_m >= 0 else -9999.0)

    return max(candidates, key=score)


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.array(values, dtype=np.float32), q))


def _safe_mean(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.array(values, dtype=np.float32)))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Validate pitch-keypoint index stability by tracking per-index inlier rates "
            "from frame-wise homography fitting."
        )
    )
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument(
        "--pitch-weights",
        default=str(project_root / "models/pitch_kpts32_y8s_960_e1502.pt"),
        help="Path to pitch keypoint model weights.",
    )
    parser.add_argument(
        "--world-points-json",
        default=str(project_root / "configs/pitch_kpts32_world.json"),
        help="Path to world keypoint coordinates JSON.",
    )
    parser.add_argument("--device", default="cpu", help="Inference device for pitch model.")
    parser.add_argument("--imgsz", type=int, default=960, help="Pitch model inference size.")
    parser.add_argument("--conf-thresh", type=float, default=0.15, help="Keypoint confidence threshold.")
    parser.add_argument("--stride", type=int, default=1, help="Analyze every Nth frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on analyzed frame count.")
    parser.add_argument("--min-points", type=int, default=4, help="Minimum valid keypoints needed to fit homography.")
    parser.add_argument(
        "--ransac-thresh-m",
        type=float,
        default=2.0,
        help="RANSAC reprojection threshold in meters.",
    )
    parser.add_argument(
        "--world-mode",
        choices=["auto", "identity", "mirror_x", "mirror_y", "mirror_xy"],
        default="auto",
        help="World-point transform mode while fitting homography.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "outputs/keypoint_index_stability"),
        help="Directory to save reports.",
    )
    args = parser.parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.min_points < 4:
        raise ValueError("--min-points must be >= 4")

    video_path = _resolve(args.video, project_root)
    weights_path = _resolve(args.pitch_weights, project_root)
    world_json_path = _resolve(args.world_points_json, project_root)
    output_dir = _resolve(args.output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Pitch weights not found: {weights_path}")
    if not world_json_path.is_file():
        raise FileNotFoundError(f"World points JSON not found: {world_json_path}")

    pitch_length_m, pitch_width_m, world_pts = _load_world_points(world_json_path)
    n_keypoints = len(world_pts)

    model = YOLO(str(weights_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    index_state = {
        i: {
            "seen": 0,
            "tested": 0,
            "inlier": 0,
            "conf": [],
            "err_m": [],
        }
        for i in range(n_keypoints)
    }
    frame_rows: List[Dict[str, object]] = []

    analyzed = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if (frame_idx - 1) % args.stride != 0:
            continue
        if args.max_frames is not None and analyzed >= args.max_frames:
            break
        analyzed += 1

        result = model(frame, device=args.device, imgsz=args.imgsz, verbose=False)[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            frame_rows.append(
                {
                    "frame": frame_idx,
                    "status": "no_detection",
                    "num_points": 0,
                    "best_mode": "n/a",
                    "num_inliers": 0,
                    "inlier_ratio": -1.0,
                    "reproj_error_m": -1.0,
                }
            )
            continue

        det_idx = 0
        if result.boxes is not None and len(result.boxes) > 0 and result.boxes.conf is not None:
            det_idx = int(np.argmax(result.boxes.conf.cpu().numpy()))

        xy_full = result.keypoints.xy.cpu().numpy()[det_idx].astype(np.float32)
        if hasattr(result.keypoints, "conf") and result.keypoints.conf is not None:
            conf_full = result.keypoints.conf.cpu().numpy()[det_idx].astype(np.float32)
        else:
            conf_full = np.ones((xy_full.shape[0],), dtype=np.float32)

        n = min(len(xy_full), len(conf_full), n_keypoints)
        xy = xy_full[:n]
        conf = conf_full[:n]

        valid = conf >= args.conf_thresh
        valid &= np.isfinite(xy).all(axis=1)
        valid &= (xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)
        idxs = np.where(valid)[0]

        for kp_idx in idxs:
            index_state[kp_idx]["seen"] += 1
            index_state[kp_idx]["conf"].append(float(conf[kp_idx]))

        if len(idxs) < args.min_points:
            frame_rows.append(
                {
                    "frame": frame_idx,
                    "status": "low_points",
                    "num_points": int(len(idxs)),
                    "best_mode": "n/a",
                    "num_inliers": 0,
                    "inlier_ratio": -1.0,
                    "reproj_error_m": -1.0,
                }
            )
            continue

        src_pts = xy[idxs].astype(np.float32)
        dst_pts = world_pts[idxs].astype(np.float32)
        best = _fit_best_homography(
            src_pts=src_pts,
            dst_pts_base=dst_pts,
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
            ransac_thresh_m=args.ransac_thresh_m,
            world_mode=args.world_mode,
        )

        if best.h_img_to_pitch is None or best.inlier_mask is None:
            frame_rows.append(
                {
                    "frame": frame_idx,
                    "status": "find_h_failed",
                    "num_points": int(len(idxs)),
                    "best_mode": best.mode,
                    "num_inliers": 0,
                    "inlier_ratio": -1.0,
                    "reproj_error_m": -1.0,
                }
            )
            continue

        pred_dst = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), best.h_img_to_pitch).reshape(-1, 2)
        errs = np.linalg.norm(pred_dst - best.dst_pts, axis=1)

        for local_i, kp_idx in enumerate(idxs):
            index_state[kp_idx]["tested"] += 1
            is_inlier = bool(best.inlier_mask[local_i])
            if is_inlier:
                index_state[kp_idx]["inlier"] += 1
            index_state[kp_idx]["err_m"].append(float(errs[local_i]))

        frame_rows.append(
            {
                "frame": frame_idx,
                "status": "ok",
                "num_points": int(len(idxs)),
                "best_mode": best.mode,
                "num_inliers": best.num_inliers,
                "inlier_ratio": best.inlier_ratio,
                "reproj_error_m": best.reproj_error_m,
            }
        )

    cap.release()

    frame_df = pd.DataFrame(frame_rows).sort_values("frame")
    frame_report_path = output_dir / f"{video_path.stem}_frame_report.csv"
    frame_df.to_csv(frame_report_path, index=False)

    index_rows: List[Dict[str, object]] = []
    for i in range(n_keypoints):
        s = index_state[i]
        tested = int(s["tested"])
        inlier = int(s["inlier"])
        inlier_rate = float(inlier / tested) if tested > 0 else float("nan")
        index_rows.append(
            {
                "index_1based": i + 1,
                "world_x_m": float(world_pts[i, 0]),
                "world_y_m": float(world_pts[i, 1]),
                "seen_count": int(s["seen"]),
                "tested_count": tested,
                "inlier_count": inlier,
                "inlier_rate": inlier_rate,
                "mean_conf": _safe_mean(s["conf"]),
                "median_err_m": _percentile(s["err_m"], 50),
                "p90_err_m": _percentile(s["err_m"], 90),
            }
        )

    index_df = pd.DataFrame(index_rows).sort_values(
        by=["inlier_rate", "median_err_m", "seen_count"],
        ascending=[True, False, False],
        na_position="last",
    )
    index_report_path = output_dir / f"{video_path.stem}_per_index_report.csv"
    index_df.to_csv(index_report_path, index=False)

    mode_counts = frame_df[frame_df["status"] == "ok"]["best_mode"].value_counts()
    ok_df = frame_df[frame_df["status"] == "ok"]
    print("=" * 72)
    print("Keypoint Index Stability Report")
    print("=" * 72)
    print(f"Video: {video_path}")
    print(f"Analyzed frames: {len(frame_df)}")
    print(f"Frames with valid homography fit: {len(ok_df)}")
    print(f"Fit rate: {(len(ok_df) / max(len(frame_df), 1)) * 100.0:.2f}%")
    if len(ok_df):
        print(f"Median inlier ratio: {ok_df['inlier_ratio'].median():.4f}")
        print(f"Median reprojection error (m): {ok_df['reproj_error_m'].median():.4f}")
    print("Best-mode counts:")
    if len(mode_counts):
        print(mode_counts.to_string())
    else:
        print("  (none)")
    print(f"Frame report: {frame_report_path}")
    print(f"Per-index report: {index_report_path}")
    print("\nMost unstable indices (tested_count >= 20):")
    unstable = index_df[index_df["tested_count"] >= 20].head(12)
    if unstable.empty:
        print("  No indices had enough samples (>=20) for a robust ranking.")
    else:
        print(
            unstable[
                [
                    "index_1based",
                    "world_x_m",
                    "world_y_m",
                    "tested_count",
                    "inlier_rate",
                    "mean_conf",
                    "median_err_m",
                    "p90_err_m",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
