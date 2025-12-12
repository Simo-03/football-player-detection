import sys
from src.infer_video import infer_video


def main(weights, video):
    """
    Wrapper around infer_video so you can run:
    python main.py weights.pt video.mp4
    """
    infer_video(weights, video)


if __name__ == "__main__":
    # Command-line arguments
    weights = sys.argv[1] if len(sys.argv) > 1 else "models/best.pt"
    video   = sys.argv[2] if len(sys.argv) > 2 else "assets/classico.mov"

    main(weights, video)
