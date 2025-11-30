"""
Processing module for the football player detection functions.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent
OUTPUT_DIR = project_root / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def get_detections(csv_path: str) -> pd.DataFrame:
    """
    Get the detections from the csv file.
    Args:
        csv_path: The path to the csv file.
    Returns:
        A pandas dataframe with the detections.
    """
    df = pd.read_csv(csv_path)
    return df

def merge_roles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge the roles of the players.
    Args:
        df: The dataframe with the detections.
    Returns:
        A pandas dataframe with the merged roles.
    """
    df = df.copy()
    df["role"] = df["class_name"].replace({
        "Goalkeeper": "Player",
        "Player": "Player",
        "Referee": "Referee",
        "Ball": "Ball",
    })
    return df

def compute_centroids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the centroids of the boxes.
    Args:
        df: The dataframe with the detections.
    Returns:
        A pandas dataframe with the centroids.
    """
    df["centroid_x"] = (df["x1"] + df["x2"]) / 2
    df["centroid_y"] = (df["y1"] + df["y2"]) / 2
    return df


def normalize_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize pixel coordinates to 0-1 range based on video dimensions.
    Args:
        df: The dataframe with centroid coordinates.
    Returns:
        A pandas dataframe with normalized coordinates (centroid_x_norm, centroid_y_norm).
    """
    df = df.copy()
    # Get video dimensions (should be consistent, but take max to handle any edge cases)
    width = df["width"].iloc[0]
    height = df["height"].iloc[0]
    
    # Normalize to 0-1 range
    df["centroid_x_norm"] = df["centroid_x"] / width
    df["centroid_y_norm"] = df["centroid_y"] / height
    
    return df


def plot_player_trajectories(df: pd.DataFrame, normalized: bool = False) -> None:
    """
    Plot player trajectories.
    Args:
        df: The dataframe with player detections.
        normalized: If True, use normalized coordinates (0-1 range).
    """
    df = df.copy()
    player_df = df[df["role"] == "Player"]
    unique_ids = player_df["track_id"].unique()
    unique_ids = [tid for tid in unique_ids if tid != -1]
    unique_ids = unique_ids[:10]

    plt.figure(figsize=(8,8))

    x_col = "centroid_x_norm" if normalized else "centroid_x"
    y_col = "centroid_y_norm" if normalized else "centroid_y"

    for tid in unique_ids:
        path = player_df[player_df["track_id"] == tid]
        plt.plot(path[x_col], path[y_col], label=f"Player {tid}", alpha=0.6)

    plt.gca().invert_yaxis()
    title = "Player Trajectories (Normalized)" if normalized else "Player Trajectories"
    plt.title(title)
    xlabel = "X-Position (Normalized)" if normalized else "X-Position"
    ylabel = "Y-Position (Normalized)" if normalized else "Y-Position"
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    
    filename = "player_trajectories_normalized.png" if normalized else "player_trajectories.png"
    plt.savefig(OUTPUT_DIR / "video_tracking" / "tracked" / filename)
    plt.close()


def plot_player_heatmaps(df: pd.DataFrame, grid_size: int = 50, individual: bool = True, aggregate: bool = True) -> None:
    """
    Create heatmaps for player positions on the pitch.
    Args:
        df: The dataframe with player detections (must have normalized coordinates).
        grid_size: Resolution of the heatmap grid (grid_size x grid_size).
        individual: If True, create individual heatmaps for each player.
        aggregate: If True, create an aggregate heatmap for all players.
    """
    df = df.copy()
    player_df = df[df["role"] == "Player"]
    
    # Ensure normalized coordinates exist
    if "centroid_x_norm" not in player_df.columns or "centroid_y_norm" not in player_df.columns:
        player_df = normalize_coordinates(player_df)
    
    # Filter out invalid track IDs
    player_df = player_df[player_df["track_id"] != -1]
    
    # Aggregate heatmap for all players
    if aggregate:
        all_x = player_df["centroid_x_norm"].values
        all_y = player_df["centroid_y_norm"].values
        
        # Create 2D histogram
        heatmap, xedges, yedges = np.histogram2d(
            all_x, all_y, 
            bins=[grid_size, grid_size], 
            range=[[0, 1], [0, 1]]
        )
        heatmap = heatmap.T  # Transpose to match image coordinates
        
        plt.figure(figsize=(10, 8))
        plt.imshow(heatmap, extent=[0, 1, 0, 1], origin='lower', cmap='hot', interpolation='bilinear')
        plt.colorbar(label='Position Density')
        plt.title('Aggregate Player Position Heatmap (All Players)')
        plt.xlabel('X-Position (Normalized)')
        plt.ylabel('Y-Position (Normalized)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "video_tracking" / "tracked" / "player_heatmap_aggregate.png", dpi=150)
        plt.close()
    
    # Individual heatmaps for each player
    if individual:
        unique_ids = player_df["track_id"].unique()
        unique_ids = [tid for tid in unique_ids if tid != -1]
        
        # Create output directory for individual heatmaps
        heatmap_dir = OUTPUT_DIR / "video_tracking" / "tracked" / "player_heatmaps"
        heatmap_dir.mkdir(exist_ok=True)
        
        for tid in unique_ids:
            player_data = player_df[player_df["track_id"] == tid]
            
            if len(player_data) < 2:  # Need at least 2 points for meaningful heatmap
                continue
            
            x_coords = player_data["centroid_x_norm"].values
            y_coords = player_data["centroid_y_norm"].values
            
            # Create 2D histogram
            heatmap, xedges, yedges = np.histogram2d(
                x_coords, y_coords,
                bins=[grid_size, grid_size],
                range=[[0, 1], [0, 1]]
            )
            heatmap = heatmap.T
            
            plt.figure(figsize=(10, 8))
            plt.imshow(heatmap, extent=[0, 1, 0, 1], origin='lower', cmap='hot', interpolation='bilinear')
            plt.colorbar(label='Position Density')
            plt.title(f'Player {tid} Position Heatmap')
            plt.xlabel('X-Position (Normalized)')
            plt.ylabel('Y-Position (Normalized)')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(heatmap_dir / f"player_{tid}_heatmap.png", dpi=150)
            plt.close()
        
        print(f"Saved individual heatmaps to {heatmap_dir}")
