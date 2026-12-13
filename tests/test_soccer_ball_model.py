
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path

MODEL = "models/yolo-sn-ball-opt.pt"
VIDEO = "test.mp4"
OUTPUT = "soccer_ball_test.mp4"

print("CUDA:", torch.cuda.is_available())

if not Path(MODEL).exists():
    raise FileNotFoundError(MODEL)

if not Path(VIDEO).exists():
    raise FileNotFoundError(VIDEO)

model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

frame_number = 0
detections = 0

print("Starting ball detection on GPU...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.15,
        device=0,
        half=True,
        verbose=False
    )

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame, (cx, cy), 4, (0, 0, 255), -1
            )

            cv2.putText(
                frame,
                f"BALL {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            detections += 1

    writer.write(frame)
    frame_number += 1

    if frame_number % 100 == 0:
        print(
            f"Frames: {frame_number} | "
            f"Detections: {detections}"
        )

cap.release()
writer.release()

print("\nFinished!")
print("Frames:", frame_number)
print("Total detections:", detections)
print("Output:", OUTPUT)
