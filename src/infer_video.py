import os
import csv
import itertools

from pathlib import Path
from ultralytics import YOLO

CLASSES = ["Ball", "Goalkeeper", "Player", "Referee"]

def infer_video(
    weights: str,
    video_path: str,
    output_path: str = "outputs/video_tracking",
    device: str = "mps",
    image_size: int = 640,
    iou_thresh: float = 0.6,
    conf_ball: float = 0.15,
    conf_player: float = 0.25,
    vid_stride: int = 1,
    tracker_cfg: str = "configs/bytetrack.yaml"
    ) -> None:
    """
    Infer video using the model and save the results to the output path.
    """
    os.makedirs(output_path, exist_ok=True)
    model = YOLO(weights)

    # run the model on the video 
    results = model.track(
        source=video_path,
        device=device,
        imgsz=image_size,
        conf=min(conf_ball, conf_player),
        iou=iou_thresh,
        save=True,              # saves annotated video
        save_txt=False,
        save_conf=False,
        project=output_path,
        name="tracked",
        tracker=tracker_cfg,    # uses configs/bytetrack.yaml
        vid_stride=vid_stride,
        stream=True,            # iterate frame by frame
        max_det=200,
        agnostic_nms=True,
        persist=True,           # keep track IDs across the whole video
    )

    # Determine the actual output directory (Ultralytics may create tracked, tracked2, etc.)
    # Peek at the first result to get save_dir without consuming the iterator
    output_path_obj = Path(output_path)
    out_dir_tracked = None
    csv_path = None
    
    # Use itertools.tee to peek at first result without consuming it
    results_iter1, results_iter2 = itertools.tee(results, 2)
    
    # Try to get save_dir from first result
    try:
        first_result = next(results_iter1)
        if hasattr(first_result, 'save_dir') and first_result.save_dir:
            out_dir_tracked = Path(first_result.save_dir)
        else:
            # Fallback: find the most recently modified tracked* directory
            tracked_dirs = sorted(output_path_obj.glob("tracked*"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
            if tracked_dirs:
                out_dir_tracked = tracked_dirs[0]
            else:
                out_dir_tracked = output_path_obj / "tracked"
    except StopIteration:
        # No results, use default
        out_dir_tracked = output_path_obj / "tracked"
    
    # Ensure the directory exists
    out_dir_tracked.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir_tracked / "detections.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "class", "class_name", "confidence", "x1", "y1", "x2", "y2", "width", "height"])

        frame_count = 0

        # iterate over the results (using the second iterator that includes the first result)
        for result in results_iter2:
            frame_count += 1

            # if there are no boxes, skip the frame
            if result.boxes is None or len(result.boxes) == 0:
                continue

            # get the boxes
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            # get the confidence
            conf = boxes.conf.cpu().numpy()

            # get the ids
            ids = None
            # if the boxes have ids, get the ids
            if hasattr(boxes, "id") and boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)

            # get the height and width of the image
            height, width = result.orig_img.shape[:2]

            for i, (x1, y1, x2, y2) in enumerate(xyxy):
                c = cls[i]
                p = float(conf[i])
                cname = CLASSES[c] if 0 <= c < len(CLASSES) else str(c)

                if cname == "Ball" and p < conf_ball:
                    continue
                if cname != "Ball" and p < conf_player:
                    continue

                if ids is not None and i < len(ids) and ids[i] is not None:
                    tid = int(ids[i])
                else:
                    tid = -1
                writer.writerow([
                    frame_count,
                    tid,
                    c,
                    cname,
                    f"{p:.4f}",
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                    width,
                    height,
                ])

    print(f"Saved annoted video to {out_dir_tracked}")
    print(f"Saved tracked csv to {csv_path}")
