# Football Player Detection - Experiments Log

## Model: YOLO11s - players_gk_ball_960_s_e502 (Latest Training)

**Date:** December 2024  
**Training Platform:** Google Colab  
**Training Time:** 50 epochs completed in 0.434 hours (~26 minutes)

**Environment:**
- Ultralytics: 8.3.236
- Python: 3.12.12
- PyTorch: 2.9.0+cu126
- Device: CUDA:0 (Tesla T4, 15095MiB)

**Model Architecture:**
- Model: YOLO11s
- Parameters: 9,414,348
- GFLOPs: 21.3
- Layers: 100 (fused)
- Image Size: 960 (based on directory name)

**Training Configuration:**
- Epochs: 50
- Model Path: `/content/football-player-detection/football_fyp/players_gk_ball_960_s_e502/weights/`
- Best Model: `best.pt` (19.2MB, optimizer stripped)
- Last Model: `last.pt` (19.2MB, optimizer stripped)

**Validation Dataset:**
- Images: 75
- Instances: 1,825
- Dataset: `/content/football-player-detection/Football-(updated)-1/valid`

**Best Model Validation Results:**

| Class       | Precision | Recall | mAP50  | mAP50-95 |
|-------------|-----------|--------|--------|----------|
| **All**     | 0.912     | 0.787  | 0.830  | 0.604    |
| Ball        | 0.809     | 0.335  | 0.402  | 0.186    |
| Goalkeeper  | 0.980     | 0.843  | 0.937  | 0.675    |
| Player      | 0.926     | 0.981  | 0.989  | 0.819    |
| Referee     | 0.932     | 0.988  | 0.993  | 0.734    |

**Additional Validation Run:**

| Class       | Precision | Recall | mAP50  | mAP50-95 |
|-------------|-----------|--------|--------|----------|
| **All**     | 0.912     | 0.787  | 0.833  | 0.615    |
| Ball        | 0.809     | 0.334  | 0.411  | 0.186    |
| Goalkeeper  | 0.980     | 0.843  | 0.937  | 0.707    |
| Player      | 0.930     | 0.982  | 0.990  | 0.829    |
| Referee     | 0.928     | 0.988  | 0.993  | 0.740    |

**Performance:**
- Preprocess: 13.0ms
- Inference: 13.1ms
- Loss: 0.0ms
- Postprocess: 5.1ms
- **Total per image: ~31.2ms**

**Key Results:**
- ✅ Excellent Player detection: mAP50 = 0.989-0.990, Recall = 0.981-0.982
- ✅ Excellent Referee detection: mAP50 = 0.993, Recall = 0.988
- ✅ Strong Goalkeeper detection: mAP50 = 0.937, Recall = 0.843
- ⚠️ Ball detection challenging: mAP50 = 0.402-0.411, Recall = 0.334-0.335 (expected due to small size and motion blur)
- Overall mAP50: 0.830-0.833 (excellent performance)

---

## Model: YOLOv8s-pose - pitch_kpts32_y8s_960_e1502 (Keypoint Detection)

**Date:** December 2024  
**Training Platform:** Google Colab  
**Model Type:** Pose Estimation / Keypoint Detection

**Environment:**
- Ultralytics: 8.3.237
- Python: 3.12.12
- PyTorch: 2.9.0+cu126
- Device: CUDA:0 (Tesla T4, 15095MiB)

**Model Architecture:**
- Model: YOLOv8s-pose
- Parameters: 12,177,459
- GFLOPs: 32.5
- Layers: 81 (fused)
- Image Size: 960
- Keypoints: 32 (pitch keypoints)

**Training Configuration:**
- Epochs: 1502 (based on model name)
- Model Path: `/content/football-player-detection/football_fyp/pitch_kpts32_y8s_960_e1502/weights/`
- Best Model: `best.pt`

**Validation Dataset:**
- Images: 34
- Instances: 34
- Task: Pitch keypoint detection

**Best Model Validation Results:**

**Bounding Box Metrics:**

| Metric     | Value |
|------------|-------|
| Precision  | 0.998 |
| Recall     | 1.000 |
| mAP50      | 0.995 |
| mAP50-95   | 0.897 |

**Pose/Keypoint Metrics:**

| Metric     | Value |
|------------|-------|
| Precision  | 0.940 |
| Recall     | 0.941 |
| mAP50      | 0.936 |
| mAP50-95   | 0.452 |

**Performance:**
- Preprocess: 0.3ms
- Inference: 8.3ms
- Loss: 0.0ms
- Postprocess: 1.2ms
- **Total per image: ~9.8ms**

**Key Results:**
- ✅ **Excellent bounding box detection**: mAP50 = 0.995, Perfect recall (1.000)
- ✅ **Strong keypoint detection**: mAP50 = 0.936, Balanced precision/recall (~0.94)
- ✅ **Very fast inference**: ~9.8ms per image (faster than detection model)
- ✅ **High precision**: 0.998 box precision, 0.940 pose precision
- ⚠️ **Keypoint mAP50-95 lower** (0.452) - typical for keypoint tasks, stricter metric

**Use Case:** Pitch/keypoint detection for field calibration and player position analysis

---

## Tracking Configuration: ByteTrack (Optimized)

**Config File:** `configs/bytetrack.yaml`

**Current Settings (Optimized):**
```yaml
tracker_type: bytetrack

# Thresholds optimized based on actual confidence distributions
track_high_thresh: 0.6        # Increased from 0.45
new_track_thresh: 0.55        # Increased from 0.45
track_low_thresh: 0.1         # Keep low for ball tracking

# Tracking duration
max_time_lost: 50             # Increased from 30
track_buffer: 30

# Matching behaviour
match_thresh: 0.75            # Increased from 0.7
fuse_score: True

# Appearance / proximity heuristics
proximity_thresh: 0.5
appearance_thresh: 0.25

# Max detections per image
max_per_image: 200
```

**Optimization Results (tracked3/ run):**
- **Total detections:** 13,365
- **Unique track IDs:** 70 (down from 110, -36% improvement)
- **Short tracks (<10 detections):** 21 (30.0%, down from 49.1%)
- **Average track length:** 190.9 frames (up from 122.0, +57% improvement)
- **Tracks > 100 detections:** 34

**Class-Specific Tracking:**
- **Ball:** 21 tracks, 170 detections, 8.1 detections/track (38% fewer tracks vs baseline)
- **Goalkeeper:** 2 tracks, 418 detections, 209.0 detections/track (optimal)
- **Player:** 44 tracks, 11,920 detections, 270.9 detections/track (32% fewer tracks)
- **Referee:** 11 tracks, 857 detections, 77.9 detections/track (42% fewer tracks)

**Inference Parameters:**
- Image size: 640
- IOU threshold: 0.6
- Confidence (ball): 0.15
- Confidence (player/gk/ref): 0.25
- Video stride: 1
- Max detections: 200
- Agnostic NMS: True
- Persist: True

---

## Dataset Information

**Dataset:** Football Detection (Roboflow)
- Classes: 4 (Ball, Goalkeeper, Player, Referee)
- Workspace: football-players-detection-rm9qv
- Project: football-updated-g0fwo-kyewr
- Version: 1
- License: CC BY 4.0
- URL: https://universe.roboflow.com/football-players-detection-rm9qv/football-updated-g0fwo-kyewr/dataset/1

**Data Path:** `data/roboflow/football_detection/data.yaml`

---

## Key Findings

1. **YOLO11s trained for 50 epochs shows excellent performance**
   - Overall mAP50: 0.830-0.833
   - Fast training: 50 epochs in ~26 minutes on Tesla T4

2. **Player and Referee detection outstanding** (mAP50 > 0.99)
   - Player: 0.989-0.990 mAP50, 0.981-0.982 recall
   - Referee: 0.993 mAP50, 0.988 recall

3. **Goalkeeper detection strong**
   - mAP50: 0.937, Recall: 0.843
   - Precision: 0.980 (very low false positives)

4. **Ball detection remains challenging**
   - Lower recall (0.334-0.335) due to small size and motion blur
   - Reasonable precision (0.809) - when detected, usually correct
   - mAP50: 0.402-0.411 (acceptable for such a small, fast-moving object)

5. **Tracking optimization successful**
   - Reduced track fragmentation by 36%
   - Increased average track length by 57%
   - Better continuity for all classes

6. **ByteTrack thresholds optimized**
   - Higher thresholds (0.6/0.55) reduce false tracks
   - Increased max_time_lost (50) handles occlusions better
   - Tighter matching (0.75) reduces ID switches

7. **Keypoint detection model (YOLOv8s-pose) shows excellent performance**
   - Bounding box mAP50: 0.995 (near-perfect detection)
   - Keypoint mAP50: 0.936 (strong pose estimation)
   - Very fast inference: ~9.8ms per image
   - 32 keypoints for pitch calibration and field analysis

---

## Model Comparison

### Detection Models

| Model | Type | Epochs | Box mAP50 | Box Recall | Training Time |
|-------|------|--------|-----------|------------|---------------|
| YOLO11s (960px) | Detection | 50 | 0.830-0.833 | 0.787 | ~26 min |
| YOLO11n (640px) | Detection | 10 | 0.247-0.333 | 0.253-0.328 | - |

**Conclusion:** YOLO11s with 50 epochs and 960px input size significantly outperforms YOLO11n, achieving 2.5x better mAP50 and 2.4x better recall.

### Keypoint Detection Model

| Model | Type | Epochs | Box mAP50 | Pose mAP50 | Inference Speed |
|-------|------|--------|-----------|------------|-----------------|
| YOLOv8s-pose (960px, 32 kpts) | Pose/Keypoints | 1502 | 0.995 | 0.936 | ~9.8ms |

**Conclusion:** YOLOv8s-pose achieves excellent bounding box detection (mAP50: 0.995) and strong keypoint detection (mAP50: 0.936) for pitch calibration tasks. Very fast inference at ~9.8ms per image.
