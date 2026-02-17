import cv2
from ultralytics import YOLO
import sys

def visualize_keypoints(video_path, model_path, output_path):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Could not read video")
        return

    results = model(frame)
    result = results[0]
    
    # Plot standard result
    # res_plotted = result.plot()
    # But we want specifically to see the INDICES of the keypoints
    
    if result.keypoints is not None:
        # data is (num_dets, num_kpts, 2 or 3)
        # We assume 1 detection (the pitch)
        keypoints = result.keypoints.xy.cpu().numpy()[0] 
        print(f"Detected {len(keypoints)} keypoints")
        
        for i, (x, y) in enumerate(keypoints):
            if x == 0 and y == 0: continue # invisible/not detected
            
            cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.putText(frame, str(i), (int(x)+5, int(y)-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imwrite(output_path, frame)
    print(f"Saved visualization to {output_path}")

if __name__ == "__main__":
    visualize_keypoints(
        "assets/classico.mov", 
        "models/pitch_kpts32_y8s_960_e1502.pt", 
        "outputs/keypoint_debug.jpg"
    )
