from pathlib import Path
import sys
import cv2

# Add project root to sys.path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

from src.vision.tracker import Tracker
from src.vision.pitch_keypoint_detector import PitchKeypointDetector
from src.io.csv_writer import CsvWriter
from src.io.minimap_renderer import MinimapRenderer
from src.analytics.homography import PitchHomography
from src.analytics.team_assignment import TeamAssigner
from src.analytics.player_movement import PlayerMovementAnalyzer


def main():
    project_root = Path(__file__).resolve().parent
    render_homography_debug = True
    
    # Define the base output directory for YOLO project
    base_output_dir = project_root / "outputs/video_tracking"
    run_name = "botsort_test"
    
    # The actual directory where files will be saved is base_output_dir / run_name
    final_output_dir = base_output_dir / run_name
    final_output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = str(final_output_dir / "tracks.csv")

    # Video Writer
    video_out_path = str(final_output_dir / "tracking.mp4")
    # Get video properties from the first frame or open cap
    cap = cv2.VideoCapture(str(project_root / "assets/classico.mov"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0:
        print("Warning: Could not read FPS from input video. Falling back to 25.0 FPS.")
        fps = 25.0
    
    video_writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    t = Tracker(
        weights=str(project_root / "models/best_players_gk_ball_960_s_e502.pt"),
        tracker_cfg=str(project_root / "configs/botsort.yaml"),
        device="mps",
    )

    pitch_detector = PitchKeypointDetector(
        weights=str(project_root / "models/pitch_kpts32_y8s_960_e1502.pt"),
        device="cpu",
        image_size=960,
        num_keypoints=32,
    )

    homography_estimator = PitchHomography(
        world_points_json=str(project_root / "configs/pitch_kpts32_world.json"),
        keypoint_conf_threshold=0.2,
        min_points=6,
        min_inliers=6,
        ransac_reproj_threshold_m=1.5,
        min_inlier_ratio=0.6,
        min_inlier_x_span_m=8.0,
        min_inlier_y_span_m=20.0,
        max_reproj_error_m=1.5,
        max_h_delta_m=6.0,
        max_stale_frames=15,
        position_smoothing_alpha=0.7,
        max_player_step_m=3.0,
        max_ball_step_m=6.0,
    )

    minimap_renderer = MinimapRenderer(
        pitch_length_m=homography_estimator.pitch_length_m,
        pitch_width_m=homography_estimator.pitch_width_m,
        minimap_width_px=360,
        minimap_height_px=232,
        margin_px=20,
    )
    
    # Team Assigner
    team_assigner = TeamAssigner()
    movement_analyzer = PlayerMovementAnalyzer(fps=fps, tracked_classes=("Player", "Goalkeeper"))
    movement_summary_path = str(final_output_dir / "player_movement_summary.csv")
    last_frame_idx = -1

    with CsvWriter(csv_path) as csv_writer:
        for frame_data in t.frames(
                video_path=str(project_root / "assets/classico.mov"),
                output_path=str(base_output_dir), # Pass parent dir as 'project' to YOLO
                run_name=run_name, # Pass subdir name as 'name' to YOLO
                vid_stride=1,
            ):
            last_frame_idx = frame_data.frame_idx
            
            # Team Assignment Logic
            # 1. Fit Phase: Collect data from first ~60 frames
            if frame_data.frame_idx <= 60:
                if frame_data.frame_idx % 5 == 0: # Downsample for diversity
                    team_assigner.fit(frame_data.tracks, frame_data.img)
            
            # 2. Train Phase: At frame 61 (or after fitting buffer is full)
            if frame_data.frame_idx == 61:
                team_assigner.train_model()

            # 3. Predict Phase: Assign teams
            # We can predict even during fitting if we want, but it might be noisy. 
            # Or we can backfill later. For a causal pipeline, we predict once trained.
            if frame_data.frame_idx > 60:
                team_assigner.predict(frame_data.img, frame_data.tracks)
            
            # Homography Update + Projection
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

            # Visualization
            img = frame_data.img.copy()
            for track in frame_data.tracks:
                x1, y1, x2, y2 = track.bbox
                
                # Default color (white)
                color = (255, 255, 255)
                label = f"{track.track_id} {track.cls_name}"
                
                if track.team_id is not None:
                    # Team 0: Red, Team 1: Blue
                    if track.team_id == 0:
                        color = (0, 0, 255) # Red
                    else:
                        color = (255, 0, 0) # Blue
                    label += f" T{track.team_id}"
                if track.pitch_x_m is not None and track.pitch_y_m is not None:
                    label += f" ({track.pitch_x_m:.1f},{track.pitch_y_m:.1f})"
                live_speed_mps = movement_analyzer.get_live_speed_mps(
                    track_id=track.track_id,
                    current_frame_idx=frame_data.frame_idx,
                )
                if live_speed_mps is not None:
                    live_speed_kmh = live_speed_mps * 3.6
                    label += f" v:{live_speed_kmh:.1f}km/h"
                
                # Draw bbox
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - lh - 5), (x1 + lw, y1), color, -1)
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if homography_metrics.valid:
                if homography_metrics.used_fallback:
                    homography_status = f"H: fallback {homography_metrics.stale_frames} ({homography_metrics.reject_reason})"
                else:
                    homography_status = f"H: inl {homography_metrics.inlier_ratio:.2f} err {homography_metrics.reproj_error_m:.2f}m"
            else:
                homography_status = f"H: invalid ({homography_metrics.reject_reason})"

            if render_homography_debug:
                homography_estimator.draw_debug_overlay(img, homography_metrics)

            minimap_renderer.overlay(img, frame_data.tracks, status_text=homography_status)
            video_writer.write(img)

    total_processed_frames = last_frame_idx + 1 if last_frame_idx >= 0 else 0
    movement_analyzer.write_summary(
        output_csv_path=movement_summary_path,
        total_frames=total_processed_frames,
    )

    video_writer.release()

if __name__ == "__main__":
    main()
