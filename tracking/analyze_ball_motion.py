import pandas as pd
import numpy as np
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent

# Configuration
INPUT_CSV = str(PROJECT_ROOT / "ball_tracking_result.csv")
OUTPUT_CSV = str(PROJECT_ROOT / "ball_motion_analysis.csv")

FPS = 25

# Provisional thresholds
MIN_SPEED = 150
MIN_ACCELERATION = 500
# Configuration
INPUT_CSV = "ball_tracking_result.csv"
OUTPUT_CSV = "ball_motion_analysis.csv"

FPS = 25

# Provisional thresholds - will be calibrated using the video
MIN_SPEED = 150       # pixels/second
MIN_ACCELERATION = 500  # pixels/second²

# Load tracking data
df = pd.read_csv(INPUT_CSV)

# Keep original tracking information
df["time"] = (df["frame"] - 1) / FPS

# Calculate movement between consecutive frames
df["dx"] = df["x"].diff()
df["dy"] = df["y"].diff()

df["distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

df["dt"] = df["time"].diff()

# Avoid calculating speed across large gaps
valid = (
    (df["dt"] > 0) &
    (df["dt"] <= 1.5 / FPS)
)

df["speed"] = np.nan
df.loc[valid, "speed"] = (
    df.loc[valid, "distance"] / df.loc[valid, "dt"]
)

# Smooth speed to reduce detection noise
df["smooth_speed"] = (
    df["speed"].rolling(window=3, center=True, min_periods=1).median()
)

# Calculate acceleration
df["acceleration"] = (
    df["smooth_speed"].diff() / df["dt"]
)

# Candidate shot moments
df["possible_shot"] = (
    (df["smooth_speed"] >= MIN_SPEED) &
    (df["acceleration"].abs() >= MIN_ACCELERATION) &
    (df["status"] == "DETECTED")
)

# Save results
df.to_csv(OUTPUT_CSV, index=False)

print("\n===== BALL MOTION ANALYSIS =====")

candidates = df[df["possible_shot"]]

if candidates.empty:
    print("No possible shot detected with current thresholds.")
else:
    for _, row in candidates.iterrows():
        print(
            f"Possible event | "
            f"Frame: {int(row['frame'])} | "
            f"Time: {row['time']:.2f}s | "
            f"Speed: {row['smooth_speed']:.1f} px/s | "
            f"Acceleration: {row['acceleration']:.1f} px/s²"
        )

print(f"\nAnalysis saved to: {OUTPUT_CSV}")
