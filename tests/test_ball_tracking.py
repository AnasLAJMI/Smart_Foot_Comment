
import cv2
import torch
import numpy as np
import os
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo-sn-ball-opt.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "data", "input", "test.mp4")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "output", "ball_tracking_test2.mp4")

CONFIDENCE = 0.15
IMAGE_SIZE = 640

# Maximum missed frames during normal movement
MAX_MISSED_FRAMES = 5

# Fast shot configuration
FAST_SHOT_SPEED = 250.0
FAST_SHOT_MAX_MISSED = 2

# ==========================================
# CHECK FILES
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ==========================================
# LOAD YOLO
# ==========================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

device = 0 if torch.cuda.is_available() else "cpu"

print("CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)

if not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS")

dt = 1.0 / fps

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("\nVideo FPS:", fps)
print("Video width:", width)
print("Video height:", height)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("VideoWriter failed to initialize")

print("Output:", OUTPUT_PATH)

# ==========================================
# KALMAN FILTER
# State: x, y, vx, vy
# Velocity: pixels / second
# ==========================================

kalman = cv2.KalmanFilter(4, 2)

kalman.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], dtype=np.float32)

kalman.transitionMatrix = np.array([
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=np.float32)

kalman.processNoiseCov = np.diag([
    2.0, 2.0, 80.0, 80.0
]).astype(np.float32)

kalman.measurementNoiseCov = (
    np.eye(2, dtype=np.float32) * 5.0
)

kalman.errorCovPost = np.eye(4, dtype=np.float32)

initialized = False
missed_frames = 0

# ==========================================
# COUNTERS
# ==========================================

frame_count = 0
detected_count = 0
predicted_count = 0

# ==========================================
# HELPER: INITIALIZE KALMAN
# ==========================================

def initialize_kalman(x, y):

    global initialized, missed_frames

    kalman.statePost = np.array([
        [np.float32(x)],
        [np.float32(y)],
        [0.0],
        [0.0]
    ], dtype=np.float32)

    kalman.statePre = kalman.statePost.copy()

    kalman.errorCovPost = np.eye(4, dtype=np.float32)

    initialized = True
    missed_frames = 0


# ==========================================
# MAIN LOOP
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        prediction = None

        # ==================================
        # UPDATE KALMAN TIME STEP
        # ==================================

        kalman.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # ==================================
        # KALMAN PREDICTION
        # ==================================

        if initialized:
            prediction = kalman.predict()

        # ==================================
        # YOLO DETECTION
        # ==================================

        results = model.predict(
            frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=device,
            verbose=False
        )

        best_detection = None
        best_confidence = 0.0

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                confidence = float(box.conf[0])

                if confidence > best_confidence:

                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2

                    best_detection = (
                        cx, cy, x1, y1, x2, y2
                    )

                    best_confidence = confidence

        # ==================================
        # REAL YOLO DETECTION
        # ==================================

        if best_detection is not None:

            cx, cy, x1, y1, x2, y2 = best_detection

            measurement = np.array([
                [np.float32(cx)],
                [np.float32(cy)]
            ])

            if not initialized:

                initialize_kalman(cx, cy)

            elif missed_frames > MAX_MISSED_FRAMES:

                # Reinitialize after long disappearance
                initialize_kalman(cx, cy)

            else:

                kalman.correct(measurement)

                missed_frames = 0

            detected_count += 1

            # Green = REAL DETECTION

            cv2.circle(
                frame,
                (int(cx), int(cy)),
                8,
                (0, 255, 0),
                -1
            )

            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"DETECTED {best_confidence:.2f}",
                (int(cx) + 10, int(cy) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        # ==================================
        # NO DETECTION
        # ==================================

        else:

            missed_frames += 1

            if initialized and prediction is not None:

                vx = float(kalman.statePost[2, 0])
                vy = float(kalman.statePost[3, 0])

                speed = np.sqrt(vx**2 + vy**2)

                # Fast shot = shorter prediction
                if speed >= FAST_SHOT_SPEED:
                    allowed_missed = FAST_SHOT_MAX_MISSED
                else:
                    allowed_missed = MAX_MISSED_FRAMES

                if missed_frames <= allowed_missed:

                    px = int(prediction[0, 0])
                    py = int(prediction[1, 0])

                    if 0 <= px < width and 0 <= py < height:

                        predicted_count += 1

                        # Yellow = ESTIMATED POSITION

                        cv2.circle(
                            frame,
                            (px, py),
                            8,
                            (0, 255, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"PREDICTED | Speed: {speed:.1f}",
                            (px + 10, py - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            2
                        )

                else:

                    # Stop using stale predictions
                    initialized = False

        # ==================================
        # INFORMATION
        # ==================================

        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Detections: {detected_count}",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Predictions: {predicted_count}",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        out.write(frame)

        if frame_count % 50 == 0:

            print(
                f"Frames: {frame_count} | "
                f"Detections: {detected_count} | "
                f"Predictions: {predicted_count} | "
                f"Missed: {missed_frames}"
            )

finally:

    cap.release()
    out.release()

# ==========================================
# RESULTS
# ==========================================

print("\n========== RESULTS ==========")
print("Total frames:", frame_count)
print("YOLO detections:", detected_count)
print("Predicted frames:", predicted_count)
print("Output:", OUTPUT_PATH)
print("DONE!")
