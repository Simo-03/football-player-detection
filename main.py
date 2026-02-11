import sys
from pathlib import Path
from src.infer_video import infer_video


def main(weights, input_path):
    """
    Wrapper around infer_video so you can run:
    python main.py weights.pt video.mp4
    OR
    python main.py weights.pt /path/to/videos/
    """
    input_path = Path(input_path)
    
    # helper to run single video
    def process_video(video_file):
        print(f"Processing {video_file}...")
        run_name = video_file.stem
        infer_video(weights, str(video_file), run_name=run_name)

    if input_path.is_dir():
        # extensions to look for
        video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
        files = [p for p in input_path.iterdir() if p.suffix.lower() in video_extensions]
        files.sort()
        
        if not files:
            print(f"No video files found in {input_path}")
            return

        print(f"Found {len(files)} videos in {input_path}")
        for video_file in files:
            process_video(video_file)
    elif input_path.is_file():
        process_video(input_path)
    else:
        print(f"Error: {input_path} is not a valid file or directory")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python main.py <weights> <video_or_directory>")
        sys.exit(1)
        
    # Command-line arguments
    weights = sys.argv[1]
    video   = sys.argv[2]

    main(weights, video)
