
from ultralytics import YOLO
import cv2
import math
import cv2


class BallDetector:
    def __init__(self, model_path="yolo26n.pt", confidence=0.25):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.ball_class = 32  # Sports ball (COCO)

        self.previous_position = None
        self.previous_time = None

    def detect(self, frame, current_time):
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            classes=[self.ball_class],
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                speed = None

                if self.previous_position is not None:
                    dx = center_x - self.previous_position[0]
                    dy = center_y - self.previous_position[1]
                    dt = current_time - self.previous_time

                    if dt > 0:
                        speed = math.sqrt(dx**2 + dy**2) / dt

                self.previous_position = (center_x, center_y)
                self.previous_time = current_time

                detections.append({
                    "position": (center_x, center_y),
                    "speed_pixels_per_second": speed,
                    "confidence": float(box.conf[0])
                })

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    6,
                    (0, 0, 255),
                    -1
                )

        return detections, frame
