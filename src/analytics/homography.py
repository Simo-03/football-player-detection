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
    status: str
    reject_reason: str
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
        world_transform_mode: str = "auto",
        keypoint_conf_threshold: float = 0.2,
        min_points: int = 6,
        min_inliers: int = 6,
        ransac_reproj_threshold_m: float = 1.5,
        min_inlier_ratio: float = 0.30,
        min_inlier_x_span_m: float = 8.0,
        min_inlier_y_span_m: float = 10.0,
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
        self.world_transform_mode = world_transform_mode

        if self.min_points < 4:
            raise ValueError(f"min_points must be >= 4, got {self.min_points}")
        if self.min_inliers < 4:
            raise ValueError(f"min_inliers must be >= 4, got {self.min_inliers}")
        if self.min_inliers > self.min_points:
            raise ValueError(
                f"Invalid homography config: min_inliers ({self.min_inliers}) "
                f"cannot be greater than min_points ({self.min_points})"
            )
        valid_modes = {"identity", "mirror_x", "mirror_y", "mirror_xy", "auto"}
        if self.world_transform_mode not in valid_modes:
            raise ValueError(
                f"Invalid world_transform_mode '{self.world_transform_mode}'. "
                f"Expected one of: {', '.join(sorted(valid_modes))}"
            )

        self.pitch_length_m, self.pitch_width_m, self.world_keypoints_m = self._load_world_points(self.world_points_json)

        self.h_img_to_pitch: Optional[np.ndarray] = None
        self.stale_frames: int = 0
        self.track_position_ema: Dict[int, np.ndarray] = {}
        self._last_src_pts: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._last_inlier_mask: Optional[np.ndarray] = None
        self._active_world_transform: str = "identity"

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

    def _candidate_world_transforms(self) -> List[str]:
        all_modes = ["identity", "mirror_x", "mirror_y", "mirror_xy"]
        if self.world_transform_mode != "auto":
            return [self.world_transform_mode]
        if self._active_world_transform in all_modes:
            return [self._active_world_transform] + [m for m in all_modes if m != self._active_world_transform]
        return all_modes

    def _transform_world_points(self, points: np.ndarray, mode: str) -> np.ndarray:
        transformed = points.copy()
        if mode in ("mirror_x", "mirror_xy"):
            transformed[:, 0] = self.pitch_length_m - transformed[:, 0]
        if mode in ("mirror_y", "mirror_xy"):
            transformed[:, 1] = self.pitch_width_m - transformed[:, 1]
        return transformed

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
                status="fallback",
                reject_reason=metrics.reject_reason,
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
            status="invalid",
            reject_reason=metrics.reject_reason,
            num_points=metrics.num_points,
            num_inliers=metrics.num_inliers,
            inlier_ratio=metrics.inlier_ratio,
            reproj_error_m=metrics.reproj_error_m,
            stale_frames=self.stale_frames,
        )

    def update(self, keypoints_xy: np.ndarray, keypoints_conf: np.ndarray) -> HomographyMetrics:
        src_pts, dst_pts = self._select_correspondences(keypoints_xy, keypoints_conf)
        self._last_src_pts = src_pts
        self._last_inlier_mask = None
        num_points = len(src_pts)

        if num_points < self.min_points:
            return self._fallback_or_fail(
                HomographyMetrics(
                    valid=False,
                    estimated_this_frame=False,
                    used_fallback=False,
                    status="invalid",
                    reject_reason="low_points",
                    num_points=num_points,
                    num_inliers=0,
                    inlier_ratio=-1.0,
                    reproj_error_m=-1.0,
                    stale_frames=self.stale_frames,
                )
            )

        candidates: List[Dict[str, object]] = []
        for transform_mode in self._candidate_world_transforms():
            transformed_dst_pts = self._transform_world_points(dst_pts, transform_mode)
            h_img_to_pitch, mask = cv2.findHomography(
                srcPoints=src_pts,
                dstPoints=transformed_dst_pts,
                method=cv2.RANSAC,
                # transformed_dst_pts are in pitch meters, so this threshold is also in meters.
                ransacReprojThreshold=self.ransac_reproj_threshold_m,
            )

            if h_img_to_pitch is None or mask is None:
                candidates.append(
                    {
                        "mode": transform_mode,
                        "h": None,
                        "inlier_mask": None,
                        "num_inliers": 0,
                        "inlier_ratio": -1.0,
                        "reproj_error_m": -1.0,
                        "inlier_x_span": 0.0,
                        "inlier_y_span": 0.0,
                        "h_delta_m": -1.0,
                        "reject_reason": "find_h_failed",
                        "accepted": False,
                    }
                )
                continue

            inlier_mask = mask.ravel().astype(bool)
            num_inliers = int(inlier_mask.sum())
            inlier_ratio = float(num_inliers / max(num_points, 1))
            reproj_error_m = self._median_reprojection_error_m(
                src_pts,
                transformed_dst_pts,
                h_img_to_pitch,
                inlier_mask=inlier_mask,
            )
            inlier_dst = (
                transformed_dst_pts[inlier_mask]
                if len(transformed_dst_pts) == len(inlier_mask)
                else np.zeros((0, 2), dtype=np.float32)
            )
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
            if num_inliers < self.min_inliers:
                reject_reason = "low_inliers"
            elif inlier_ratio < self.min_inlier_ratio:
                reject_reason = "low_inlier_ratio"
            elif inlier_x_span < self.min_inlier_x_span_m:
                reject_reason = "low_x_span"
            elif inlier_y_span < self.min_inlier_y_span_m:
                reject_reason = "low_y_span"
            elif reproj_error_m < 0.0:
                reject_reason = "invalid_reproj"
            elif reproj_error_m > self.max_reproj_error_m:
                reject_reason = "high_reproj_error"
            elif h_delta_m >= 0.0 and h_delta_m > self.max_h_delta_m:
                reject_reason = "high_h_delta"
            else:
                reject_reason = "accepted" if accepted else "quality_gate_failed"

            candidates.append(
                {
                    "mode": transform_mode,
                    "h": h_img_to_pitch,
                    "inlier_mask": inlier_mask,
                    "num_inliers": num_inliers,
                    "inlier_ratio": inlier_ratio,
                    "reproj_error_m": reproj_error_m,
                    "inlier_x_span": inlier_x_span,
                    "inlier_y_span": inlier_y_span,
                    "h_delta_m": h_delta_m,
                    "reject_reason": reject_reason,
                    "accepted": accepted,
                }
            )

        accepted_candidates = [c for c in candidates if bool(c["accepted"])]

        if accepted_candidates:
            def accepted_score(candidate: Dict[str, object]) -> tuple[float, int, float, float]:
                reproj = float(candidate["reproj_error_m"])
                h_delta = float(candidate["h_delta_m"])
                if h_delta < 0.0:
                    h_delta = 0.0
                return (
                    float(candidate["inlier_ratio"]),
                    int(candidate["num_inliers"]),
                    -reproj,
                    -h_delta,
                )

            best_accepted = max(accepted_candidates, key=accepted_score)

            if self.world_transform_mode == "auto":
                previous_mode_candidate = next(
                    (c for c in accepted_candidates if c["mode"] == self._active_world_transform),
                    None,
                )
                if previous_mode_candidate is not None:
                    prev_inlier_ratio = float(previous_mode_candidate["inlier_ratio"])
                    prev_reproj = float(previous_mode_candidate["reproj_error_m"])
                    best_inlier_ratio = float(best_accepted["inlier_ratio"])
                    best_reproj = float(best_accepted["reproj_error_m"])
                    if prev_inlier_ratio >= (best_inlier_ratio - 0.05) and prev_reproj <= (best_reproj + 0.25):
                        best_accepted = previous_mode_candidate

            self._last_inlier_mask = best_accepted["inlier_mask"]
            self.h_img_to_pitch = best_accepted["h"]  # type: ignore[assignment]
            self.stale_frames = 0
            self._active_world_transform = str(best_accepted["mode"])
            return HomographyMetrics(
                valid=True,
                estimated_this_frame=True,
                used_fallback=False,
                status=f"fresh/{self._active_world_transform}",
                reject_reason="accepted",
                num_points=num_points,
                num_inliers=int(best_accepted["num_inliers"]),
                inlier_ratio=float(best_accepted["inlier_ratio"]),
                reproj_error_m=float(best_accepted["reproj_error_m"]),
                stale_frames=self.stale_frames,
            )

        def reject_score(candidate: Dict[str, object]) -> tuple[int, float, float]:
            reproj = float(candidate["reproj_error_m"])
            reproj_term = -reproj if reproj >= 0 else float("-inf")
            return (
                int(candidate["num_inliers"]),
                float(candidate["inlier_ratio"]),
                reproj_term,
            )

        best_reject = max(candidates, key=reject_score)
        self._last_inlier_mask = best_reject["inlier_mask"]  # type: ignore[assignment]
        reject_reason = f"{best_reject['mode']}:{best_reject['reject_reason']}"

        return self._fallback_or_fail(
            HomographyMetrics(
                valid=False,
                estimated_this_frame=True,
                used_fallback=False,
                status="invalid",
                reject_reason=reject_reason,
                num_points=num_points,
                num_inliers=int(best_reject["num_inliers"]),
                inlier_ratio=float(best_reject["inlier_ratio"]),
                reproj_error_m=float(best_reject["reproj_error_m"]),
                stale_frames=self.stale_frames,
            )
        )

    def _draw_world_line_on_image(
        self,
        frame: np.ndarray,
        h_pitch_to_img: np.ndarray,
        p1_m: Tuple[float, float],
        p2_m: Tuple[float, float],
        color: Tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        world = np.array([[p1_m, p2_m]], dtype=np.float32)
        img_pts = cv2.perspectiveTransform(world, h_pitch_to_img).reshape(-1, 2)
        if not np.isfinite(img_pts).all():
            return
        if float(np.max(np.abs(img_pts))) > 1e6:
            return
        p1 = (int(round(float(img_pts[0, 0]))), int(round(float(img_pts[0, 1]))))
        p2 = (int(round(float(img_pts[1, 0]))), int(round(float(img_pts[1, 1]))))
        cv2.line(frame, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    def _draw_projected_pitch_lines(self, frame: np.ndarray) -> None:
        if self.h_img_to_pitch is None:
            return

        try:
            h_pitch_to_img = np.linalg.inv(self.h_img_to_pitch).astype(np.float32)
        except np.linalg.LinAlgError:
            return

        line_color = (120, 255, 120)
        thick_color = (60, 220, 60)

        # Outer boundary.
        self._draw_world_line_on_image(frame, h_pitch_to_img, (0.0, 0.0), (self.pitch_length_m, 0.0), thick_color, 2)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m, 0.0), (self.pitch_length_m, self.pitch_width_m), thick_color, 2)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m, self.pitch_width_m), (0.0, self.pitch_width_m), thick_color, 2)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (0.0, self.pitch_width_m), (0.0, 0.0), thick_color, 2)

        # Halfway line.
        self._draw_world_line_on_image(
            frame,
            h_pitch_to_img,
            (self.pitch_length_m / 2.0, 0.0),
            (self.pitch_length_m / 2.0, self.pitch_width_m),
            line_color,
            1,
        )

        # Penalty boxes.
        self._draw_world_line_on_image(frame, h_pitch_to_img, (0.0, 13.84), (16.5, 13.84), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (16.5, 13.84), (16.5, 54.16), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (16.5, 54.16), (0.0, 54.16), line_color, 1)

        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m, 13.84), (self.pitch_length_m - 16.5, 13.84), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m - 16.5, 13.84), (self.pitch_length_m - 16.5, 54.16), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m - 16.5, 54.16), (self.pitch_length_m, 54.16), line_color, 1)

        # Goal boxes.
        self._draw_world_line_on_image(frame, h_pitch_to_img, (0.0, 24.84), (5.5, 24.84), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (5.5, 24.84), (5.5, 43.16), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (5.5, 43.16), (0.0, 43.16), line_color, 1)

        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m, 24.84), (self.pitch_length_m - 5.5, 24.84), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m - 5.5, 24.84), (self.pitch_length_m - 5.5, 43.16), line_color, 1)
        self._draw_world_line_on_image(frame, h_pitch_to_img, (self.pitch_length_m - 5.5, 43.16), (self.pitch_length_m, 43.16), line_color, 1)

        # Center circle.
        angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=True)
        circle_world = np.stack(
            [
                self.pitch_length_m / 2.0 + 9.15 * np.cos(angles),
                self.pitch_width_m / 2.0 + 9.15 * np.sin(angles),
            ],
            axis=1,
        ).astype(np.float32)
        circle_img = cv2.perspectiveTransform(circle_world.reshape(-1, 1, 2), h_pitch_to_img).reshape(-1, 2)
        if np.isfinite(circle_img).all():
            cv2.polylines(
                frame,
                [np.round(circle_img).astype(np.int32)],
                isClosed=True,
                color=line_color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    def draw_debug_overlay(self, frame: np.ndarray, metrics: HomographyMetrics) -> np.ndarray:
        self._draw_projected_pitch_lines(frame)

        if len(self._last_src_pts):
            for i, p in enumerate(self._last_src_pts):
                x, y = int(round(float(p[0]))), int(round(float(p[1])))
                color = (0, 255, 255)
                if self._last_inlier_mask is not None and i < len(self._last_inlier_mask):
                    color = (0, 220, 0) if bool(self._last_inlier_mask[i]) else (0, 0, 220)
                cv2.circle(frame, (x, y), 3, color, -1, lineType=cv2.LINE_AA)

        reproj_text = f"{metrics.reproj_error_m:.2f}m" if metrics.reproj_error_m >= 0 else "n/a"
        line1 = f"H {metrics.status} | inl {metrics.num_inliers}/{metrics.num_points} | err {reproj_text}"
        line2 = f"reason {metrics.reject_reason} | stale {metrics.stale_frames}"
        (w1, h1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        (w2, h2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        box_w = max(w1, w2) + 12
        box_h = h1 + h2 + 16
        cv2.rectangle(frame, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
        cv2.putText(frame, line1, (14, 8 + h1 + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, lineType=cv2.LINE_AA)
        cv2.putText(frame, line2, (14, 8 + h1 + h2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, lineType=cv2.LINE_AA)
        return frame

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
