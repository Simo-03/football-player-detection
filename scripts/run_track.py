import sys

from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.vision.tracker import Tracker
from src.io.csv_writer import CsvWriter


def main():
    # Use absolute paths relative to project root
    project_root = Path(__file__).resolve().parent.parent

    t = Tracker(
        weights=str(project_root / "models/best_players_gk_ball_960_s_e502.pt"),
        tracker_cfg=str(project_root / "configs/botsort.yaml"),
        device="mps",
    )

    results = t.track_video(
        video_path=str(project_root / "assets/classico.mov"),
        output_path=str(project_root / "outputs/video_tracking"),
        run_name="botsort_test",
        vid_stride=1,
    )

    with CsvWriter("outputs/video_tracking/botsort_test/tracks.csv") as w:
        for frame_data in t.frames(
            video_path=str(project_root / "assets/classico.mov"),
            output_path=str(project_root / "outputs/video_tracking"),
            run_name="botsort_test",
            vid_stride=1,
        ):
            w.write_frame(frame_data.frame_idx, frame_data.tracks, frame_data.width, frame_data.height)

if __name__ == "__main__":
    main()