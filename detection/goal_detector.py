"""
SmartFoot AI - evidence-based goal event classifier (single camera).

Verdicts: GOAL, SHOT_ON_TARGET, MISS, POST_OR_CROSSBAR, UNCERTAIN
It never calls a goal just because the ball overlaps the goal in the image.

Usage:
    python goal_detector.py --check                      # verify goal geometry
    python goal_detector.py --start 7.96 --end 10.5      # analyse one shot
"""

import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

VIDEO_PATH = str(PROJECT_ROOT / "test.mp4")
CSV_PATH = str(PROJECT_ROOT / "ball_tracking_result.csv")
OUTPUT_VIDEO = str(PROJECT_ROOT / "goal_result.mp4")
OUTPUT_JSON = str(PROJECT_ROOT / "goal_event.json")

# ---- Goal geometry, measured on REF_FRAME (240x426 video) ----
REF_FRAME = 232                      # t = 9.24 s
LEFT_TOP, RIGHT_TOP = (27, 94), (173, 113)
RIGHT_BASE, LEFT_BASE = (171, 182), (26, 157)
BACK_LEFT_BASE, BACK_RIGHT_BASE = (61, 152), (206, 176)
BACK_RIGHT_TOP = (236, 105)

MOUTH = np.float32([LEFT_TOP, RIGHT_TOP, RIGHT_BASE, LEFT_BASE])
SIDE_NET = np.float32([RIGHT_TOP, BACK_RIGHT_TOP, BACK_RIGHT_BASE, RIGHT_BASE])
# Ground surface inside the goal (behind the goal line)
FLOOR = np.float32([LEFT_BASE, BACK_LEFT_BASE, BACK_RIGHT_BASE, RIGHT_BASE])
WOODWORK = [(LEFT_BASE, LEFT_TOP), (LEFT_TOP, RIGHT_TOP),
            (RIGHT_TOP, RIGHT_BASE)]
STRUCTURE = cv2.convexHull(np.vstack([MOUTH, SIDE_NET, FLOOR]))

# ---- Thresholds ----
MIN_CONF = 0.25
BALL_RADIUS = 3.0
MAX_VEL_GAP = 0.2        # s, velocity only between close real detections
REST_TIME = 0.5          # s
REST_RADIUS = 3.0        # px
MISS_MARGIN = 10.0       # px
MISS_COUNT = 5


# ================= Camera motion =================
def frame_homography(src, dst):
    """Homography src -> dst from background features (None if unreliable)."""
    mask = np.full(src.shape, 255, np.uint8)
    h, w = src.shape
    mask[: int(h * 0.15), int(w * 0.7):] = 0       # static broadcast logo
    pts = cv2.goodFeaturesToTrack(src, 400, 0.01, 5, mask=mask)
    if pts is None or len(pts) < 15:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(src, dst, pts, None)
    ok = ok.ravel() == 1
    if ok.sum() < 15:
        return None
    H, inliers = cv2.findHomography(pts[ok], nxt[ok], cv2.RANSAC, 2.0)
    if H is None or inliers.sum() < 15:
        return None
    return H


def register(gray, ref):
    """{frame: H mapping that frame into the reference frame}."""
    to_ref = {ref: np.eye(3)}
    for step in (1, -1):
        f = ref + step
        while f in gray:
            H = frame_homography(gray[f], gray[f - step])
            if H is None:        # scene cut / not enough texture: stop here
                break
            to_ref[f] = to_ref[f - step] @ H
            f += step
    return to_ref


def warp(H, points):
    pts = np.float32(points).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


# ================= Classification =================
def inside(polygon, p, margin=0.0):
    """True if p is inside polygon by at least `margin` pixels."""
    return cv2.pointPolygonTest(polygon, (float(p[0]), float(p[1])), True) >= margin


def segment_distance(p, a, b):
    p, a, b = map(np.float32, (p, a, b))
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def turn_angle(a, b, c):
    """Direction change at b (degrees), or None if it cannot be measured."""
    if b[0] - a[0] > MAX_VEL_GAP or c[0] - b[0] > MAX_VEL_GAP:
        return None
    v1, v2 = b[1] - a[1], c[1] - b[1]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 2 or n2 < 2:
        return None
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))


def classify(obs):
    """obs: list of (time, np.array([x, y]) in reference coords), real only."""
    def result(verdict, reason, time=None):
        return {"verdict": verdict, "reason": reason, "time": time,
                "reliable_observations": len(obs)}

    if len(obs) < 5:
        return result("UNCERTAIN", "Fewer than 5 reliable detections.")

    # 1) GOAL: ball comes to rest on the ground behind the goal line
    for i, (t0, p0) in enumerate(obs):
        run = [(t0, p0)]
        for t, p in obs[i + 1:]:
            if t - run[-1][0] > MAX_VEL_GAP or np.linalg.norm(p - p0) > REST_RADIUS:
                break
            run.append((t, p))
        if (len(run) >= 5 and run[-1][0] - t0 >= REST_TIME
                and all(inside(FLOOR, p, BALL_RADIUS) for _, p in run)):
            return result("GOAL", "Ball at rest on the ground inside the goal, "
                                  "completely behind the goal line.", t0)

    # 2) Sharp deflection: woodwork, or stopped in front of the mouth
    for a, b, c in zip(obs, obs[1:], obs[2:]):
        angle = turn_angle(a, b, c)
        if angle is None:
            continue
        near = min(segment_distance(b[1], *s) for s in WOODWORK)
        if near <= BALL_RADIUS + 3 and angle > 70:
            return result("POST_OR_CROSSBAR",
                          f"{angle:.0f} deg deflection next to the frame.", b[0])
        if inside(MOUTH, b[1], 8) and angle > 120:
            return result("SHOT_ON_TARGET",
                          "Ball reversed inside the goal opening (save/block).", b[0])

    # 3) MISS: ends clearly away from the whole goal structure
    tail = obs[-MISS_COUNT:]
    if all(not inside(STRUCTURE, p, -MISS_MARGIN) for _, p in tail):
        d = [abs(cv2.pointPolygonTest(STRUCTURE, (float(p[0]), float(p[1])), True))
             for _, p in tail]
        if all(y > x for x, y in zip(d, d[1:])):
            return result("MISS", "Ball ends outside the goal and keeps moving away.",
                          tail[0][0])

    last_t, last_p = obs[-1]
    if inside(SIDE_NET, last_p):
        reason = ("Ball last seen beyond the near post, over the side net. One "
                  "camera cannot tell whether it is inside or outside the net.")
    else:
        reason = "No decisive visual evidence (crossing not observable)."
    return result("UNCERTAIN", reason, last_t)


# ================= Video I/O =================
def read_gray(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    gray, f = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        gray[f] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cap.release()
    if REF_FRAME not in gray:
        raise SystemExit("REF_FRAME is not in the video.")
    return gray, fps


def draw_goal(frame, from_ref):
    for poly, color in ((MOUTH, (0, 0, 255)), (SIDE_NET, (255, 128, 0)),
                        (FLOOR, (255, 0, 255))):
        cv2.polylines(frame, [np.int32(warp(from_ref, poly))], True, color, 1)
    line = np.int32(warp(from_ref, [LEFT_BASE, RIGHT_BASE]))
    cv2.line(frame, tuple(map(int, line[0])), tuple(map(int, line[1])),
             (0, 255, 255), 2)


def render(rows, to_ref, event, fps, start, end):
    cap = cv2.VideoCapture(VIDEO_PATH)
    size = (int(cap.get(3)), int(cap.get(4)))
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not out.isOpened():
        raise SystemExit("VideoWriter failed.")
    trail, f = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        t = (f - 1) / fps
        if f in to_ref:
            from_ref = np.linalg.inv(to_ref[f])
            draw_goal(frame, from_ref)
            if start <= t <= end and f in rows:
                trail.append((warp(to_ref[f], [rows[f][0]])[0], rows[f][1]))
            if trail:
                for p, (point, real) in zip(
                        warp(from_ref, [p for p, _ in trail]), trail):
                    color = (0, 255, 0) if real else (0, 255, 255)
                    cv2.circle(frame, (int(p[0]), int(p[1])), 2, color, -1)
        if event["time"] is not None and t >= event["time"]:
            cv2.putText(frame, event["verdict"], (8, size[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.write(frame)
    cap.release()
    out.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=7.96, help="shot time (s)")
    ap.add_argument("--end", type=float, default=11.0)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    gray, fps = read_gray(VIDEO_PATH)

    if args.check:
        cap = cv2.VideoCapture(VIDEO_PATH)
        for _ in range(REF_FRAME):
            ok, frame = cap.read()
        cap.release()
        draw_goal(frame, np.eye(3))
        cv2.imwrite(str(PROJECT_ROOT / "goal_geometry_check.jpg"),
                    cv2.resize(frame, None, fx=3, fy=3))
        print("Saved goal_geometry_check.jpg")
        return

    to_ref = register(gray, REF_FRAME)
    df = pd.read_csv(CSV_PATH)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

    rows, obs, lost = {}, [], 0
    for r in df.itertuples():
        f, t = int(r.frame), (int(r.frame) - 1) / fps
        if pd.isna(r.x) or pd.isna(r.y):
            continue
        real = r.status == "DETECTED" and r.confidence >= MIN_CONF
        if real or r.status == "INTERPOLATED":
            rows[f] = ((r.x, r.y), real)
        if real and args.start <= t <= args.end:
            if f in to_ref:
                obs.append((t, warp(to_ref[f], [(r.x, r.y)])[0]))
            else:
                lost += 1

    event = classify(obs)
    event["unregistered_detections"] = lost
    event["window"] = [args.start, args.end]
    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(event, file, indent=2)
    render(rows, to_ref, event, fps, args.start, args.end)

    print(json.dumps(event, indent=2))
    print("Video:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()