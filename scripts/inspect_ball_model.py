
from ultralytics import YOLO
import torch

model = YOLO("models/yolo-sn-ball-opt.pt")

print("\n========== MODEL INFO ==========")
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Model task:", model.task)
print("Model names:", model.names)

print("\n========== TEST IMAGE ==========")

import cv2

cap = cv2.VideoCapture("test.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Cannot read test.mp4")

print("Frame size:", frame.shape)

results = model.predict(
    frame,
    imgsz=1280,
    conf=0.01,
    device=0,
    verbose=False
)

for result in results:
    print("Boxes:", len(result.boxes))

    for box in result.boxes:
        print(
            "Class:", int(box.cls[0]),
            "Confidence:", round(float(box.conf[0]), 4),
            "Coordinates:", box.xyxy[0].tolist()
        )

print("\n========== DONE ==========")
