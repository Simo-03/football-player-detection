from pathlib import Path
import sys
import cv2

# Add project root to sys.path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

from src.vision.tracker import Tracker
from src.io.csv_writer import CsvWriter
from src.analytics.team_assignment import TeamAssigner


def main():
    project_root = Path(__file__).resolve().parent
    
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
    
    video_writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    t = Tracker(
        weights=str(project_root / "models/best_players_gk_ball_960_s_e502.pt"),
        tracker_cfg=str(project_root / "configs/botsort.yaml"),
        device="mps",
    )
    
    # Team Assigner
    team_assigner = TeamAssigner()

    with CsvWriter(csv_path) as w:
        for frame_data in t.frames(
                video_path=str(project_root / "assets/classico.mov"),
                output_path=str(base_output_dir), # Pass parent dir as 'project' to YOLO
                run_name=run_name, # Pass subdir name as 'name' to YOLO
                vid_stride=1,
            ):
            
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
            
            w.write_frame(frame_data.frame_idx, frame_data.tracks, frame_data.width, frame_data.height)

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
                
                # Draw bbox
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - lh - 5), (x1 + lw, y1), color, -1)
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            video_writer.write(img)

    video_writer.release()

if __name__ == "__main__":
    main()