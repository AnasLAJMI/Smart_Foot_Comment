
import cv2
import pandas as pd

VIDEO_PATH = "test.mp4"
CSV_PATH = "ball_tracking_result.csv"
OUTPUT_PATH = "goal_tracking_debug.mp4"

df = pd.read_csv(CSV_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_PATH, fourcc, fps, (width, height)
)

frame_number = 1

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if 195 <= frame_number <= 241:

        row = df[df["frame"] == frame_number]

        if not row.empty:
            data = row.iloc[0]

            x = int(data["x"])
            y = int(data["y"])

            status = data["status"]
            confidence = data["confidence"]

            color = (
                (0, 255, 0)
                if status == "DETECTED"
                else (0, 255, 255)
            )

            cv2.circle(frame, (x, y), 7, color, 2)

            label = f"{status} | {confidence:.3f}" if pd.notna(confidence) else status

            cv2.putText(
                frame,
                label,
                (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Time: {(frame_number - 1) / fps:.2f}s",
                (5, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

        out.write(frame)

    frame_number += 1

cap.release()
out.release()

print("Saved:", OUTPUT_PATH)
