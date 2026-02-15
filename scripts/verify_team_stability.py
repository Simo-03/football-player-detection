import pandas as pd
import numpy as np
import argparse
from collections import Counter

def verify_stability(tracks_csv: str):
    print(f"Loading {tracks_csv}...")
    df = pd.read_csv(tracks_csv)
    
    # Filter for Players only and assigned teams
    df = df[(df['cls_name'] == 'Player') & (df['team_id'] != -1)]
    
    if len(df) == 0:
        print("No assigned player tracks found.")
        return

    # Metric 1: Switch Rate
    # How often does a track_id change its team_id?
    switch_count = 0
    total_transitions = 0
    stable_tracks = 0
    unstable_tracks = 0
    
    track_ids = df['track_id'].unique()
    
    print(f"Analyzing {len(track_ids)} unique tracks...")
    
    for tid in track_ids:
        track_df = df[df['track_id'] == tid].sort_values('frame')
        teams = track_df['team_id'].values
        
        # Count transitions
        # A transition is when team[i] != team[i-1]
        if len(teams) > 1:
            transitions = np.sum(teams[1:] != teams[:-1])
            switch_count += transitions
            total_transitions += (len(teams) - 1)
            
            if transitions > 0:
                unstable_tracks += 1
            else:
                stable_tracks += 1
        else:
            stable_tracks += 1

    switch_rate = switch_count / total_transitions if total_transitions > 0 else 0
    percent_stable = stable_tracks / len(track_ids) * 100

    print("="*30)
    print("Stability Metrics")
    print("="*30)
    print(f"Total Switches: {switch_count}")
    print(f"Switch Rate (lower is better): {switch_rate:.4f}")
    print(f"Stable Tracks (0 switches): {stable_tracks} ({percent_stable:.1f}%)")
    print(f"Unstable Tracks: {unstable_tracks}")
    print("="*30) 
    
    # Suggestion
    if switch_rate < 0.01:
        print("Result: EXCELLENT STABILITY")
    elif switch_rate < 0.05:
        print("Result: GOOD STABILITY")
    else:
        print("Result: POOR STABILITY - Consider increasing EMA alpha or using a voting window.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", required=True, help="Path to tracks.csv")
    args = parser.parse_args()
    
    verify_stability(args.tracks)
