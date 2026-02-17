from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class PitchKeypointResult:
    xy: np.ndarray
    conf: np.ndarray
    detected: bool
    bbox_conf: float = 0.0


class PitchKeypointDetector:
    """
    Thin wrapper around a YOLO pose model that returns one set of pitch keypoints.
    """

    def __init__(
        self,
        weights: str,
        device: str = "mps",
        image_size: int = 960,
        num_keypoints: int = 32,
    ):
        self.model = YOLO(weights)
        self.device = device
        self.image_size = image_size
        self.num_keypoints = num_keypoints

    def _empty_result(self) -> PitchKeypointResult:
        return PitchKeypointResult(
            xy=np.zeros((self.num_keypoints, 2), dtype=np.float32),
            conf=np.zeros((self.num_keypoints,), dtype=np.float32),
            detected=False,
            bbox_conf=0.0,
        )

    def detect(self, frame: np.ndarray) -> PitchKeypointResult:
        result = self.model(
            frame,
            device=self.device,
            imgsz=self.image_size,
            verbose=False,
        )[0]

        if result.keypoints is None or len(result.keypoints) == 0:
            return self._empty_result()

        det_idx = 0
        bbox_conf = 0.0
        if result.boxes is not None and len(result.boxes) > 0 and result.boxes.conf is not None:
            det_scores = result.boxes.conf.cpu().numpy()
            det_idx = int(np.argmax(det_scores))
            bbox_conf = float(det_scores[det_idx])

        keypoints_xy = result.keypoints.xy.cpu().numpy()[det_idx].astype(np.float32)
        if hasattr(result.keypoints, "conf") and result.keypoints.conf is not None:
            keypoints_conf = result.keypoints.conf.cpu().numpy()[det_idx].astype(np.float32)
        else:
            keypoints_conf = np.ones((keypoints_xy.shape[0],), dtype=np.float32)

        if keypoints_xy.shape[0] != self.num_keypoints:
            # Keep output shape stable for downstream logic.
            padded_xy = np.zeros((self.num_keypoints, 2), dtype=np.float32)
            padded_conf = np.zeros((self.num_keypoints,), dtype=np.float32)
            n = min(self.num_keypoints, keypoints_xy.shape[0])
            padded_xy[:n] = keypoints_xy[:n]
            padded_conf[:n] = keypoints_conf[:n]
            keypoints_xy = padded_xy
            keypoints_conf = padded_conf

        return PitchKeypointResult(
            xy=keypoints_xy,
            conf=keypoints_conf,
            detected=True,
            bbox_conf=bbox_conf,
        )
