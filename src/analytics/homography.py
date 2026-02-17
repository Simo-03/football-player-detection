import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.core.types import Track


@dataclass(frozen=True)
class HomographyMetrics:
    valid: bool
    estimated_this_frame: bool
    used_fallback: bool
    num_points: int
    num_inliers: int
    inlier_ratio: float
    reproj_error_m: float
    stale_frames: int


class PitchHomography:
    """
    Estimates image->pitch homography from detected pitch keypoints and projects tracks to pitch meters.
    """

    def __init__(
        self,
        world_points_json: str,
        keypoint_conf_threshold: float = 0.2,
        min_points: int = 6,
        min_inliers: int = 7,
        ransac_reproj_threshold_m: float = 1.2,
        min_inlier_ratio: float = 0.6,
        min_inlier_x_span_m: float = 8.0,
        min_inlier_y_span_m: float = 20.0,
        max_reproj_error_m: float = 1.5,
        max_h_delta_m: float = 6.0,
        max_stale_frames: int = 15,
        position_smoothing_alpha: float = 0.7,
        max_player_step_m: float = 3.0,
        max_ball_step_m: float = 6.0,
    ):
        self.world_points_json = Path(world_points_json)
        self.keypoint_conf_threshold = keypoint_conf_threshold
        self.min_points = min_points
        self.min_inliers = min_inliers
        self.ransac_reproj_threshold_m = ransac_reproj_threshold_m
        self.min_inlier_ratio = min_inlier_ratio
        self.min_inlier_x_span_m = min_inlier_x_span_m
        self.min_inlier_y_span_m = min_inlier_y_span_m
        self.max_reproj_error_m = max_reproj_error_m
        self.max_h_delta_m = max_h_delta_m
        self.max_stale_frames = max_stale_frames
        self.position_smoothing_alpha = position_smoothing_alpha
        self.max_player_step_m = max_player_step_m
        self.max_ball_step_m = max_ball_step_m

        self.pitch_length_m, self.pitch_width_m, self.world_keypoints_m = self._load_world_points(self.world_points_json)

        self.h_img_to_pitch: Optional[np.ndarray] = None
        self.stale_frames: int = 0
        self.track_position_ema: Dict[int, np.ndarray] = {}

    def _load_world_points(self, path: Path) -> Tuple[float, float, np.ndarray]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        pitch_cfg = data.get("pitch", {})
        pitch_length_m = float(pitch_cfg.get("length_m", 105.0))
        pitch_width_m = float(pitch_cfg.get("width_m", 68.0))

        keypoints_cfg = data.get("keypoints_m", {})
        if not keypoints_cfg:
            raise ValueError(f"Missing 'keypoints_m' in {path}")

        indexed: Dict[int, np.ndarray] = {}
        for key, value in keypoints_cfg.items():
            idx = int(key) - 1
            if idx < 0:
                raise ValueError(f"Invalid keypoint index '{key}' in {path}")
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError(f"Invalid keypoint coordinates for '{key}' in {path}")
            indexed[idx] = np.array([float(value[0]), float(value[1])], dtype=np.float32)

        n_keypoints = max(indexed.keys()) + 1
        world_keypoints = np.zeros((n_keypoints, 2), dtype=np.float32)
        for idx in range(n_keypoints):
            if idx not in indexed:
                raise ValueError(f"Missing keypoint mapping for index {idx + 1:02d} in {path}")
            world_keypoints[idx] = indexed[idx]

        return pitch_length_m, pitch_width_m, world_keypoints

    def _select_correspondences(
        self,
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = min(len(keypoints_xy), len(keypoints_conf), len(self.world_keypoints_m))
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

        xy = keypoints_xy[:n]
        conf = keypoints_conf[:n]

        valid = conf >= self.keypoint_conf_threshold
        valid &= np.isfinite(xy).all(axis=1)
        valid &= (xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)

        idxs = np.where(valid)[0]
        if len(idxs) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

        src_pts = xy[idxs].astype(np.float32)
        dst_pts = self.world_keypoints_m[idxs].astype(np.float32)
        return src_pts, dst_pts

    def _median_reprojection_error_m(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        h_img_to_pitch: np.ndarray,
        inlier_mask: Optional[np.ndarray] = None,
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

    def _median_h_delta_m(self, src_pts: np.ndarray, new_h_img_to_pitch: np.ndarray) -> float:
        """
        Compares current H vs previous H in destination (meter) space on current frame points.
        """
        if self.h_img_to_pitch is None or len(src_pts) == 0:
            return -1.0

        src = src_pts.reshape(-1, 1, 2).astype(np.float32)
        prev_dst = cv2.perspectiveTransform(src, self.h_img_to_pitch).reshape(-1, 2)
        curr_dst = cv2.perspectiveTransform(src, new_h_img_to_pitch).reshape(-1, 2)
        deltas = np.linalg.norm(curr_dst - prev_dst, axis=1)
        return float(np.median(deltas))

    def _fallback_or_fail(self, metrics: HomographyMetrics) -> HomographyMetrics:
        if self.h_img_to_pitch is not None and self.stale_frames < self.max_stale_frames:
            self.stale_frames += 1
            return HomographyMetrics(
                valid=True,
                estimated_this_frame=metrics.estimated_this_frame,
                used_fallback=True,
                num_points=metrics.num_points,
                num_inliers=metrics.num_inliers,
                inlier_ratio=metrics.inlier_ratio,
                reproj_error_m=metrics.reproj_error_m,
                stale_frames=self.stale_frames,
            )

        self.h_img_to_pitch = None
        self.stale_frames = 0
        return HomographyMetrics(
            valid=False,
            estimated_this_frame=metrics.estimated_this_frame,
            used_fallback=False,
            num_points=metrics.num_points,
            num_inliers=metrics.num_inliers,
            inlier_ratio=metrics.inlier_ratio,
            reproj_error_m=metrics.reproj_error_m,
            stale_frames=self.stale_frames,
        )

    def update(self, keypoints_xy: np.ndarray, keypoints_conf: np.ndarray) -> HomographyMetrics:
        src_pts, dst_pts = self._select_correspondences(keypoints_xy, keypoints_conf)
        num_points = len(src_pts)

        if num_points < self.min_points:
            return self._fallback_or_fail(
                HomographyMetrics(
                    valid=False,
                    estimated_this_frame=False,
                    used_fallback=False,
                    num_points=num_points,
                    num_inliers=0,
                    inlier_ratio=-1.0,
                    reproj_error_m=-1.0,
                    stale_frames=self.stale_frames,
                )
            )

        h_img_to_pitch, mask = cv2.findHomography(
            srcPoints=src_pts,
            dstPoints=dst_pts,
            method=cv2.RANSAC,
            # dst_pts are in pitch meters, so this threshold is also in meters.
            ransacReprojThreshold=self.ransac_reproj_threshold_m,
        )

        if h_img_to_pitch is None or mask is None:
            return self._fallback_or_fail(
                HomographyMetrics(
                    valid=False,
                    estimated_this_frame=False,
                    used_fallback=False,
                    num_points=num_points,
                    num_inliers=0,
                    inlier_ratio=-1.0,
                    reproj_error_m=-1.0,
                    stale_frames=self.stale_frames,
                )
            )

        inlier_mask = mask.ravel().astype(bool)
        num_inliers = int(inlier_mask.sum())
        inlier_ratio = float(num_inliers / max(num_points, 1))
        reproj_error_m = self._median_reprojection_error_m(src_pts, dst_pts, h_img_to_pitch, inlier_mask=inlier_mask)
        inlier_dst = dst_pts[inlier_mask] if len(dst_pts) == len(inlier_mask) else np.zeros((0, 2), dtype=np.float32)
        inlier_x_span = float(inlier_dst[:, 0].max() - inlier_dst[:, 0].min()) if len(inlier_dst) else 0.0
        inlier_y_span = float(inlier_dst[:, 1].max() - inlier_dst[:, 1].min()) if len(inlier_dst) else 0.0
        inlier_src = src_pts[inlier_mask] if len(src_pts) == len(inlier_mask) else np.zeros((0, 2), dtype=np.float32)
        h_delta_m = self._median_h_delta_m(inlier_src, h_img_to_pitch)

        accepted = (
            num_inliers >= self.min_inliers
            and inlier_ratio >= self.min_inlier_ratio
            and inlier_x_span >= self.min_inlier_x_span_m
            and inlier_y_span >= self.min_inlier_y_span_m
            and reproj_error_m >= 0.0
            and reproj_error_m <= self.max_reproj_error_m
            and (h_delta_m < 0.0 or h_delta_m <= self.max_h_delta_m)
        )

        if accepted:
            self.h_img_to_pitch = h_img_to_pitch
            self.stale_frames = 0
            return HomographyMetrics(
                valid=True,
                estimated_this_frame=True,
                used_fallback=False,
                num_points=num_points,
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                reproj_error_m=reproj_error_m,
                stale_frames=self.stale_frames,
            )

        return self._fallback_or_fail(
            HomographyMetrics(
                valid=False,
                estimated_this_frame=True,
                used_fallback=False,
                num_points=num_points,
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                reproj_error_m=reproj_error_m,
                stale_frames=self.stale_frames,
            )
        )

    def _project_image_point(self, x: float, y: float) -> Optional[np.ndarray]:
        if self.h_img_to_pitch is None:
            return None

        src = np.array([[[x, y]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, self.h_img_to_pitch).reshape(2)

        px = float(np.clip(dst[0], 0.0, self.pitch_length_m))
        py = float(np.clip(dst[1], 0.0, self.pitch_width_m))
        return np.array([px, py], dtype=np.float32)

    def _smooth_pitch_point(self, track_id: int, point: np.ndarray, cls_name: str) -> np.ndarray:
        if track_id < 0:
            return point
        if track_id not in self.track_position_ema:
            self.track_position_ema[track_id] = point
            return point

        prev = self.track_position_ema[track_id]
        max_step = self.max_ball_step_m if cls_name == "Ball" else self.max_player_step_m
        if max_step > 0:
            delta = point - prev
            dist = float(np.linalg.norm(delta))
            if dist > max_step and dist > 1e-6:
                point = prev + (delta / dist) * max_step

        smoothed = self.position_smoothing_alpha * prev + (1.0 - self.position_smoothing_alpha) * point
        self.track_position_ema[track_id] = smoothed
        return smoothed

    def project_tracks(self, tracks: List[Track]) -> None:
        if self.h_img_to_pitch is None:
            for track in tracks:
                track.pitch_x_m = None
                track.pitch_y_m = None
            return

        for track in tracks:
            if track.cls_name == "Ball":
                x, y = track.center
            else:
                x, y = track.foot_position

            pitch_point = self._project_image_point(x, y)
            if pitch_point is None:
                track.pitch_x_m = None
                track.pitch_y_m = None
                continue

            pitch_point = self._smooth_pitch_point(track.track_id, pitch_point, track.cls_name)
            track.pitch_x_m = float(pitch_point[0])
            track.pitch_y_m = float(pitch_point[1])
