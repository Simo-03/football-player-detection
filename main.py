import argparse
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent


DEFAULT_TRACKER_WEIGHTS = "models/best_players_gk_ball_960_s_e502.pt"
DEFAULT_PITCH_WEIGHTS = "models/pitch_kpts32_y8s_e200.pt"
DEFAULT_TRACKER_CFG = "configs/botsort.yaml"
DEFAULT_WORLD_POINTS_JSON = "configs/pitch_kpts32_world.json"
HOMOGRAPHY_PROFILES = {
    "strict": {
        "keypoint_conf_threshold": 0.2,
        "min_points": 6,
        "min_inliers": 6,
        "ransac_reproj_threshold_m": 1.5,
        "min_inlier_ratio": 0.6,
        "min_inlier_x_span_m": 8.0,
        "min_inlier_y_span_m": 20.0,
        "max_reproj_error_m": 1.5,
        "max_h_delta_m": 6.0,
    },
    "relaxed": {
        "keypoint_conf_threshold": 0.15,
        "min_points": 5,
        "min_inliers": 5,
        "ransac_reproj_threshold_m": 2.0,
        "min_inlier_ratio": 0.45,
        "min_inlier_x_span_m": 5.0,
        "min_inlier_y_span_m": 10.0,
        "max_reproj_error_m": 2.5,
        "max_h_delta_m": 9.0,
    },
}


def resolve_path(path_value: str, project_root: Path) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def read_video_metadata(video_path: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read video dimensions from: {video_path}")
    if fps <= 0:
        print("Warning: Could not read FPS from input video. Falling back to 25.0 FPS.")
        fps = 25.0
    return fps, width, height


def track_overlay_color(track) -> tuple[int, int, int]:
    if track.cls_name == "Ball":
        return (245, 245, 245)
    if track.cls_name == "Referee":
        return (0, 255, 255)
    if track.team_id is None:
        return (200, 200, 200)
    if track.team_id == 0:
        return (0, 0, 255)
    return (255, 0, 0)


def draw_track_ground_marker(
    img,
    track,
    color: tuple[int, int, int],
    label_text: str,
) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = track.bbox
    foot_x = int(round((x1 + x2) / 2.0))
    foot_y = int(round(y2))

    ellipse_width = max(1, x2 - x1)
    ring_rx = int(ellipse_width)
    ring_ry = max(1, int(0.35 * ellipse_width))

    ring_cx = max(0, min(w - 1, foot_x))
    ring_cy = max(0, min(h - 1, foot_y))
    cv2.ellipse(
        img,
        (ring_cx, ring_cy),
        (ring_rx, ring_ry),
        0.0,
        -45,
        235,
        color,
        2,
        lineType=cv2.LINE_4,
    )

    if not label_text:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    text_thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, text_thickness)
    pad_x = 6
    pad_y = 4
    plate_w = text_w + (2 * pad_x)
    plate_h = text_h + baseline + (2 * pad_y)

    plate_x1 = ring_cx - (plate_w // 2)
    plate_y1 = ring_cy + ring_ry + 4
    if plate_y1 + plate_h >= h:
        plate_y1 = max(0, ring_cy - ring_ry - plate_h - 4)
    plate_x1 = max(0, min(w - plate_w, plate_x1))
    plate_y1 = max(0, min(h - plate_h, plate_y1))
    plate_x2 = plate_x1 + plate_w
    plate_y2 = plate_y1 + plate_h

    cv2.rectangle(img, (plate_x1, plate_y1), (plate_x2, plate_y2), (225, 235, 210), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (plate_x1, plate_y1), (plate_x2, plate_y2), color, 1, lineType=cv2.LINE_AA)

    text_x = plate_x1 + pad_x
    text_y = plate_y2 - pad_y - baseline
    cv2.putText(
        img,
        label_text,
        (text_x, text_y),
        font,
        font_scale,
        (20, 20, 20),
        text_thickness,
        lineType=cv2.LINE_AA,
    )


def build_parser(project_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Football tracking pipeline with optional rendering and configurable input/output paths."
    )
    parser.add_argument("--video", required=True, help="Path to input video (required).")
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "outputs/video_tracking"),
        help="Base directory for run outputs (default: outputs/video_tracking).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run folder name under --output-dir (default: input video filename without extension).",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional rendered tracking video path. If omitted, no rendered video is written.",
    )
    parser.add_argument(
        "--save-yolo-video",
        action="store_true",
        help="Save Ultralytics tracker artifacts under --output-dir/--run-name (default: disabled).",
    )
    parser.add_argument(
        "--tracks-csv",
        default=None,
        help="Optional tracks CSV path (default: <output-dir>/<run-name>/tracks.csv).",
    )
    parser.add_argument(
        "--movement-summary-csv",
        default=None,
        help="Optional movement summary CSV path (default: <output-dir>/<run-name>/player_movement_summary.csv).",
    )
    parser.add_argument(
        "--tracker-weights",
        default=str(project_root / DEFAULT_TRACKER_WEIGHTS),
        help="Path to tracker model weights.",
    )
    parser.add_argument(
        "--pitch-weights",
        default=str(project_root / DEFAULT_PITCH_WEIGHTS),
        help="Path to pitch keypoint model weights.",
    )
    parser.add_argument(
        "--tracker-cfg",
        default=str(project_root / DEFAULT_TRACKER_CFG),
        help="Path to tracker config file.",
    )
    parser.add_argument(
        "--world-points-json",
        default=str(project_root / DEFAULT_WORLD_POINTS_JSON),
        help="Path to pitch keypoints world-coordinates JSON.",
    )
    parser.add_argument("--device", default="mps", help="Device for tracker model (default: mps).")
    parser.add_argument("--pitch-device", default="cpu", help="Device for pitch keypoint model (default: cpu).")
    parser.add_argument("--vid-stride", type=int, default=1, help="Process every Nth frame (default: 1).")
    parser.add_argument(
        "--homography-profile",
        choices=sorted(HOMOGRAPHY_PROFILES.keys()),
        default="strict",
        help="Homography quality-gate profile. Use 'relaxed' for harder camera angles.",
    )
    parser.add_argument(
        "--world-transform-mode",
        choices=["auto", "identity", "mirror_x", "mirror_y", "mirror_xy"],
        default="auto",
        help="World-point transform for homography. 'auto' tries mirrored variants and picks the best.",
    )
    parser.add_argument(
        "--disable-homography",
        action="store_true",
        help="Disable pitch projection/minimap coordinates (keeps raw tracking only).",
    )
    parser.add_argument(
        "--disable-team-assignment",
        action="store_true",
        help="Disable team color clustering and team labels.",
    )
    parser.add_argument(
        "--render-homography-debug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable homography debug overlay in --output-video (default: enabled).",
    )
    return parser


def main() -> None:
    args = build_parser(PROJECT_ROOT).parse_args()

    if args.vid_stride < 1:
        raise ValueError("--vid-stride must be >= 1")

    from src.analytics.homography import HomographyMetrics, PitchHomography
    from src.analytics.player_movement import PlayerMovementAnalyzer
    from src.analytics.team_assignment import TeamAssigner
    from src.io.csv_writer import CsvWriter
    from src.io.minimap_renderer import MinimapRenderer
    from src.vision.pitch_keypoint_detector import PitchKeypointDetector
    from src.vision.tracker import Tracker

    video_path = resolve_path(args.video, PROJECT_ROOT)
    tracker_weights = resolve_path(args.tracker_weights, PROJECT_ROOT)
    pitch_weights = resolve_path(args.pitch_weights, PROJECT_ROOT)
    tracker_cfg = resolve_path(args.tracker_cfg, PROJECT_ROOT)
    world_points_json = resolve_path(args.world_points_json, PROJECT_ROOT)

    require_file(video_path, "Input video")
    require_file(tracker_weights, "Tracker weights")
    require_file(tracker_cfg, "Tracker config")
    if not args.disable_homography:
        require_file(pitch_weights, "Pitch keypoint weights")
        require_file(world_points_json, "World-points JSON")

    output_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    run_name = args.run_name or video_path.stem
    run_output_dir = output_dir / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    tracks_csv_path = (
        resolve_path(args.tracks_csv, PROJECT_ROOT)
        if args.tracks_csv
        else run_output_dir / "tracks.csv"
    )
    tracks_csv_path.parent.mkdir(parents=True, exist_ok=True)

    movement_summary_path = (
        resolve_path(args.movement_summary_csv, PROJECT_ROOT)
        if args.movement_summary_csv
        else run_output_dir / "player_movement_summary.csv"
    )
    movement_summary_path.parent.mkdir(parents=True, exist_ok=True)

    output_video_path = resolve_path(args.output_video, PROJECT_ROOT) if args.output_video else None
    if output_video_path is not None:
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

    fps, width, height = read_video_metadata(video_path)
    video_writer = None
    if output_video_path is not None:
        video_writer = cv2.VideoWriter(
            str(output_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not video_writer.isOpened():
            raise RuntimeError(f"Could not open output video for writing: {output_video_path}")

    tracker = Tracker(
        weights=str(tracker_weights),
        tracker_cfg=str(tracker_cfg),
        device=args.device,
    )

    homography_profile_cfg = HOMOGRAPHY_PROFILES[args.homography_profile]
    pitch_detector = None
    homography_estimator = None
    if not args.disable_homography:
        pitch_detector = PitchKeypointDetector(
            weights=str(pitch_weights),
            device=args.pitch_device,
            image_size=960,
            num_keypoints=32,
        )
        homography_estimator = PitchHomography(
            world_points_json=str(world_points_json),
            world_transform_mode=args.world_transform_mode,
            keypoint_conf_threshold=homography_profile_cfg["keypoint_conf_threshold"],
            min_points=homography_profile_cfg["min_points"],
            min_inliers=homography_profile_cfg["min_inliers"],
            ransac_reproj_threshold_m=homography_profile_cfg["ransac_reproj_threshold_m"],
            min_inlier_ratio=homography_profile_cfg["min_inlier_ratio"],
            min_inlier_x_span_m=homography_profile_cfg["min_inlier_x_span_m"],
            min_inlier_y_span_m=homography_profile_cfg["min_inlier_y_span_m"],
            max_reproj_error_m=homography_profile_cfg["max_reproj_error_m"],
            max_h_delta_m=homography_profile_cfg["max_h_delta_m"],
            max_stale_frames=15,
            position_smoothing_alpha=0.7,
            max_player_step_m=3.0,
            max_ball_step_m=6.0,
        )

    pitch_length_m = homography_estimator.pitch_length_m if homography_estimator is not None else 105.0
    pitch_width_m = homography_estimator.pitch_width_m if homography_estimator is not None else 68.0
    minimap_renderer = MinimapRenderer(
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        minimap_width_px=360,
        minimap_height_px=232,
        margin_px=20,
    )
    team_assigner = TeamAssigner()
    movement_analyzer = PlayerMovementAnalyzer(fps=fps, tracked_classes=("Player", "Goalkeeper"))

    last_frame_idx = -1

    try:
        with CsvWriter(str(tracks_csv_path)) as csv_writer:
            for frame_data in tracker.frames(
                video_path=str(video_path),
                output_path=str(output_dir) if args.save_yolo_video else None,
                run_name=run_name,
                vid_stride=args.vid_stride,
                save=args.save_yolo_video,
            ):
                last_frame_idx = frame_data.frame_idx

                if not args.disable_team_assignment:
                    if frame_data.frame_idx <= 60 and frame_data.frame_idx % 5 == 0:
                        team_assigner.fit(frame_data.tracks, frame_data.img)
                    if frame_data.frame_idx == 61:
                        team_assigner.train_model()
                    if frame_data.frame_idx > 60:
                        team_assigner.predict(frame_data.img, frame_data.tracks)

                if args.disable_homography:
                    for track in frame_data.tracks:
                        track.pitch_x_m = None
                        track.pitch_y_m = None
                    homography_metrics = HomographyMetrics(
                        valid=False,
                        estimated_this_frame=False,
                        used_fallback=False,
                        status="disabled",
                        reject_reason="disabled",
                        num_points=0,
                        num_inliers=0,
                        inlier_ratio=-1.0,
                        reproj_error_m=-1.0,
                        stale_frames=0,
                    )
                else:
                    assert pitch_detector is not None
                    assert homography_estimator is not None
                    keypoint_result = pitch_detector.detect(frame_data.img)
                    homography_metrics = homography_estimator.update(
                        keypoints_xy=keypoint_result.xy,
                        keypoints_conf=keypoint_result.conf,
                    )
                    homography_estimator.project_tracks(frame_data.tracks)
                movement_analyzer.update(frame_data.frame_idx, frame_data.tracks)

                csv_writer.write_frame(
                    frame_data.frame_idx,
                    frame_data.tracks,
                    frame_data.width,
                    frame_data.height,
                    homography_valid=homography_metrics.valid,
                    homography_used_fallback=homography_metrics.used_fallback,
                    homography_stale_frames=homography_metrics.stale_frames,
                    homography_status=homography_metrics.status,
                    homography_reject_reason=homography_metrics.reject_reason,
                    homography_inlier_ratio=homography_metrics.inlier_ratio,
                    homography_reproj_error_m=homography_metrics.reproj_error_m,
                )

                if video_writer is None:
                    continue

                img = frame_data.img.copy()
                for track in frame_data.tracks:
                    color = track_overlay_color(track)
                    marker_label = str(track.track_id) if track.track_id >= 0 else "?"
                    draw_track_ground_marker(
                        img=img,
                        track=track,
                        color=color,
                        label_text=marker_label,
                    )

                if homography_metrics.valid:
                    if homography_metrics.used_fallback:
                        status_text = (
                            f"H: fallback {homography_metrics.stale_frames} "
                            f"({homography_metrics.reject_reason})"
                        )
                    else:
                        status_text = (
                            f"H: inl {homography_metrics.inlier_ratio:.2f} "
                            f"err {homography_metrics.reproj_error_m:.2f}m"
                        )
                else:
                    status_text = f"H: invalid ({homography_metrics.reject_reason})"

                if args.render_homography_debug and homography_estimator is not None:
                    homography_estimator.draw_debug_overlay(img, homography_metrics)

                minimap_renderer.overlay(img, frame_data.tracks, status_text=status_text)
                video_writer.write(img)
    finally:
        if video_writer is not None:
            video_writer.release()

    total_processed_frames = last_frame_idx + 1 if last_frame_idx >= 0 else 0
    movement_analyzer.write_summary(
        output_csv_path=str(movement_summary_path),
        total_frames=total_processed_frames,
    )


if __name__ == "__main__":
    main()
