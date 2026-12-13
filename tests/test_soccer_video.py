
from ultralytics import YOLO
import cv2
import torch

MODEL_PATH = "models/yolo-sn-ball-opt.pt"
VIDEO_PATH = "test.mp4"
OUTPUT_PATH = "soccer_ball_result.mp4"

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_PATH, fourcc, fps, (width, height)
)

frame_count = 0
total_detections = 0

print("Starting video detection...")
print("GPU:", torch.cuda.get_device_name(0))

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.01,
        device=0,
        verbose=False
    )

    for result in results:
        boxes = result.boxes

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                total_detections += 1

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"BALL {confidence:.2f}",
                    (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

    out.write(frame)
    frame_count += 1

    if frame_count % 50 == 0:
        print(
            f"Frames: {frame_count} | "
            f"Detections: {total_detections}"
        )

cap.release()
out.release()

print("\n========== RESULTS ==========")
print("Frames:", frame_count)
print("Total detections:", total_detections)
print("Output:", OUTPUT_PATH)
