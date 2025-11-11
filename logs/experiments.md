# Runs

## Run 1: (football_v12)

- model: yolo11n.pt
- Device: CPU
- Epochs: 10
- Image size: 640
- Results:
  - Player - mAP50 $\approx$ 0.90
  - Referee - mAP50 $\approx$ 0.23
  - GK - mAP50 $\approx$ 0.20
  - Ball - mAP50 = 0
- Notes:
  - ball is not detected at all
  - Goalkeepers are being detected as players =
  - both the main ref and line refs are being detected but suffering in occlusions

## Run 2: (football_mps_v1)

- model: yolo11n.pt
- Device: MPS (GPU)
- Epochs: 10
- Image size: 640
- Results:
  - Player: mAP50 $\approx$ 0.90
  - Referee: mAP50 $\approx$ 0.26
  - GK: mAP50 $\approx$ 0.16
  - Ball: mAP50 = 0
- Notes:
  - MPS does work
  - Metrics are consistent with CPU's
  - Next step is to increase resolution to be able to detect the ball
