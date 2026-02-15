import argparse
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score

def evaluate(tracks_csv: str, gt_file: str):
    # Load Tracks
    df = pd.read_csv(tracks_csv)
    
    # Filter for valid team predictions
    # Predictions are only valid after training (e.g. frame > 60) and where team_id != -1
    # We also only care about 'Player' class usually, but let's keep all assigned tracks
    pred_df = df[(df['team_id'] != -1) & (df['cls_name'] == 'Player')].copy()
    
    # Load Ground Truth
    # Format: track_id, team_id
    gt_map = {}
    with open(gt_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    tid = int(parts[0].strip())
                    team = int(parts[1].strip())
                    gt_map[tid] = team
                except ValueError:
                    continue
    
    # Compare
    y_true = []
    y_pred = []
    
    # We only evaluate tracks that exist in BOTH
    # Strategy: For each frame, if a track is present and has a GT, we compare.
    # This gives "Frame-Level Accuracy" which is what we usually want.
    
    matches = 0
    total = 0
    
    print(f"Loaded {len(gt_map)} ground truth tracks.")
    
    for _, row in pred_df.iterrows():
        track_id = int(row['track_id'])
        pred_team = int(row['team_id'])
        
        if track_id in gt_map:
            true_team = gt_map[track_id]
            y_true.append(true_team)
            y_pred.append(pred_team)
            total += 1
            if true_team == pred_team:
                matches += 1

    if total == 0:
        print("No overlapping tracks found between prediction and ground truth.")
        return

    acc = accuracy_score(y_true, y_pred)
    print("="*30)
    print(f"Evaluation Results ({total} samples)")
    print("="*30)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Team 0", "Team 1"]))
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    parser.add_argument("--gt", required=True, help="Path to ground truth txt (track_id, team_id)")
    args = parser.parse_args()
    
    evaluate(args.tracks, args.gt)
