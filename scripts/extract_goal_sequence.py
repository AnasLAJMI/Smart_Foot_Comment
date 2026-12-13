
import cv2

VIDEO_PATH = "test.mp4"
OUTPUT_PATH = "goal_sequence.jpg"

times = [8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.4]

cap = cv2.VideoCapture(VIDEO_PATH)

frames = []

for t in times:

    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)

    ret, frame = cap.read()

    if not ret:
        print(f"Cannot read frame at {t}s")
        continue

    frame = cv2.resize(frame, (240, 426))

    cv2.putText(
        frame,
        f"{t}s",
        (5, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    frames.append(frame)

cap.release()

if len(frames) == 8:

    top = cv2.hconcat(frames[:4])
    bottom = cv2.hconcat(frames[4:])

    result = cv2.vconcat([top, bottom])

    cv2.imwrite(OUTPUT_PATH, result)

    print("Saved:", OUTPUT_PATH)

else:
    print("Not enough frames extracted.")
