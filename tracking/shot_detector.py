import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = str(PROJECT_ROOT / "ball_motion_analysis.csv")

MIN_SHOT_SPEED = 180
MIN_POSITIVE_ACCELERATION = 1000

df = pd.read_csv(INPUT_CSV)

events = []

for i in range(2, len(df) - 7):

    current = df.iloc[i]

    if current["status"] != "DETECTED":
        continue

    if pd.isna(current["smooth_speed"]):
        continue

    if current["smooth_speed"] < MIN_SHOT_SPEED:
        continue

    if pd.isna(current["acceleration"]):
        continue

    if current["acceleration"] < MIN_POSITIVE_ACCELERATION:
        continue

    # Examine the following real detections
    window = df.iloc[i+1:i+8]
    window = window[window["status"] == "DETECTED"]

    if len(window) < 5:
        continue

    # Direction consistency
    dx = window["dx"].dropna()
    dy = window["dy"].dropna()

    if len(dx) < 5 or len(dy) < 5:
        continue

    horizontal_consistency = abs(dx.mean()) / (dx.abs().mean() + 1e-6)
    vertical_consistency = abs(dy.mean()) / (dy.abs().mean() + 1e-6)

    # Detect sustained upward movement in image
    upward_ratio = (dy < 0).mean()

    if horizontal_consistency < 0.55:
        continue

    if upward_ratio < 0.65:
        continue

    if vertical_consistency < 0.40:
        continue

    events.append({
        "frame": int(current["frame"]),
        "time": float(current["time"]),
        "speed": float(current["smooth_speed"]),
        "horizontal_consistency": horizontal_consistency,
        "upward_ratio": upward_ratio
    })

# Merge nearby candidates
grouped = []

for event in events:

    if not grouped or event["time"] - grouped[-1][-1]["time"] > 0.5:
        grouped.append([event])
    else:
        grouped[-1].append(event)

print("\n===== IMPROVED SHOT DETECTION =====")

for group in grouped:

    best = max(group, key=lambda e: e["speed"])

    print(
        f"Possible LOB SHOT | "
        f"Frame: {best['frame']} | "
        f"Time: {best['time']:.2f}s | "
        f"Speed: {best['speed']:.1f} px/s | "
        f"Direction consistency: {best['horizontal_consistency']:.2f}"
    )

if not grouped:
    print("No possible lob shot detected.")
