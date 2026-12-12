import argparse
import csv
from collections import deque

import cv2

from ai_engine.video_processing.ball_detector import BallDetector
from ai_engine.video_processing.video_loader import VideoLoader
from ball_tracker import DETECTED, PREDICTED, BallTracker

WINDOW = "SmartFoot - Ball Detection"


def search_near(detector, frame, timestamp, center, size=200, out=640):
    """يقص المنطقة حول آخر موضع للكرة ويكبّرها ثم يعيد الكشف."""
    h, w = frame.shape[:2]
    cw, ch = min(size, w), min(size, h)
    x0 = max(0, min(int(center[0]) - cw // 2, w - cw))
    y0 = max(0, min(int(center[1]) - ch // 2, h - ch))
    scale = out / max(cw, ch)
    crop = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], None,
                      fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    found, _ = detector.detect(crop, timestamp)
    return [
        {**d, "position": (round(x0 + d["position"][0] / scale),
                           round(y0 + d["position"][1] / scale))}
        for d in found or []
    ]


def next_tile(frame, index):
    """يرجع مركز وحجم مربع من شبكة تغطي الصورة، مربع واحد لكل إطار."""
    h, w = frame.shape[:2]
    size = max(200, min(h, w) * 2 // 3)

    def centers(length):
        if length <= size:
            return [length // 2]
        n = -(-(length - size) // (size * 3 // 4)) + 1
        return [size // 2 + i * (length - size) // (n - 1) for i in range(n)]

    tiles = [(x, y) for y in centers(h) for x in centers(w)]
    return tiles[index % len(tiles)], size


def draw_ball(frame, ball, trail):
    for p1, p2 in zip(trail, list(trail)[1:]):
        cv2.line(frame, p1, p2, (0, 255, 255), 2)

    if ball is None:
        return

    x, y = ball["position"]

    if ball["status"] == PREDICTED:
        cv2.circle(frame, (x, y), 10, (0, 165, 255), 1)
        cv2.putText(frame, "PREDICTED", (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        return

    speed = ball["speed_pixels_per_second"]
    label = f"{ball['confidence']:.2f}"
    if speed is not None:
        label += f" | {speed:.0f} px/s"

    cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
    cv2.putText(frame, label, (x + 12, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default="test.mp4")
    parser.add_argument("--output", default="ball_positions.csv")
    args = parser.parse_args()

    detector = BallDetector()
    tracker = BallTracker()
    trail = deque(maxlen=20)
    frames = found = predicted = tile_index = 0
    rows = []

    try:
        with VideoLoader(args.video) as video:
            for frame_number, timestamp, frame in video.iter_frames():
                frames += 1

                # نمرر نسخة حتى لا تظهر رسومات الكاشف (كل الاكتشافات)
                detections, _ = detector.detect(frame.copy(), timestamp)
                detections = list(detections or [])

                # إذا لم توجد كرة قرب آخر موضع، نبحث بتكبير المنطقة
                if tracker.is_lost(timestamp):
                    # الكرة ضائعة: نتحقق من المرشح، وإلا نمسح الصورة
                    center = tracker.pending_position(timestamp)
                    size = 200
                    if center is None:
                        center, size = next_tile(frame, tile_index)
                        tile_index += 1
                    detections += search_near(
                        detector, frame, timestamp, center, size)
                else:
                    center = tracker.predicted_position(timestamp)
                    last = tracker.history[-1][1]
                    near = any(
                        abs(d["position"][0] - x) < 60
                        and abs(d["position"][1] - y) < 60
                        for d in detections
                        for x, y in (last, center)
                    )
                    if not near:
                        # نوسّع البحث كلما طال الغياب
                        missing = timestamp - tracker.history[-1][0]
                        size = int(200 + 400 * missing)
                        detections += search_near(
                            detector, frame, timestamp, center, size)

                ball = tracker.update(detections, timestamp)

                if ball:
                    detected = ball["status"] == DETECTED
                    speed = ball["speed_pixels_per_second"]
                    conf = ball["confidence"]

                    if detected:
                        found += 1
                        trail.append(ball["position"])  # المسار للمرصود فقط
                    else:
                        predicted += 1

                    rows.append([
                        frame_number,
                        f"{timestamp:.3f}",
                        *ball["position"],
                        "" if speed is None else f"{speed:.1f}",
                        "" if conf is None else f"{conf:.3f}",
                        ball["status"],
                    ])
                elif not tracker.history:
                    trail.clear()

                draw_ball(frame, ball, trail)
                cv2.imshow(WINDOW, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time", "x", "y", "speed_px_s",
                         "confidence", "status"])
        writer.writerows(rows)

    if frames:
        print(f"DETECTED: {found}/{frames} frames ({found / frames:.0%})")
        print(f"PREDICTED: {predicted}/{frames} frames")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()