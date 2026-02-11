from dataclasses import dataclass
from typing import Tuple, List

BBox = Tuple[int, int, int, int]

@dataclass(frozen=True)
class Detection:
    bbox: BBox
    conf: float
    cls_name: str    # class name
    cls_id: int # class id

@dataclass(frozen=True)
class Track:
    track_id: int
    detection: Detection

    @property
    def bbox(self) -> BBox:
        return self.detection.bbox # to call it like tracked_det.bbox instead of tracked_det.det.bbox
    
    @property
    def conf(self) -> float: 
        return self.detection.conf
    
    @property
    def cls_id(self) -> int: 
        return self.detection.cls_id
    
    @property
    def cls_name(self) -> str: 
        return self.detection.cls_name

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def foot_position(self) -> Tuple[float, float]:
        # assume the bottom of the bbox is the foot position
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))

@dataclass
class FrameData:
    frame_idx: int
    tracks: List[Track]
    width: int
    height: int

    @property
    def n_tracks(self) -> int: 
        return len(self.tracks)