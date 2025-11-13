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


def plot_player_trajectories(df: pd.DataFrame) -> None:
    df = df.copy()
    player_df = df[df["role"] == "Player"]
    unique_ids = player_df["track_id"].unique()
    unique_ids = [tid for tid in unique_ids if tid != -1]
    unique_ids = unique_ids[:10]

    plt.figure(figsize=(8,8))

    for tid in unique_ids:
        path = player_df[player_df["track_id"] == tid]
        plt.plot(path["centroid_x"], path["centroid_y"], label=f"Player {tid}", alpha=0.6)

    plt.gca().invert_yaxis()
    plt.title("Player Trajectories")
    plt.xlabel("X-Position")
    plt.ylabel("Y-Position")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "video_tracking" / "tracked" / "player_trajectories.png")
    plt.close()
