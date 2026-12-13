"""
SmartFoot AI - تتبع الكرة (معالجة غير فورية Offline)

المبدأ:
  1) YOLO يجمع كل المرشحين في كل إطار.
  2) نختار المسار الأكثر منطقية على كامل الفيديو (برمجة ديناميكية).
  3) نملأ الفجوات القصيرة فقط، وبين كشفين حقيقيين. لا يوجد أي استقراء نحو المستقبل.

الألوان: أخضر = كشف YOLO ، أصفر = موقع مستكمَل (تقدير)
"""

import csv
import math
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ============ الإعدادات ============
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Input and output paths

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo-sn-ball-opt.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "data", "input", "test.mp4")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "output", "ball_tracking_test2.mp4")
CSV_PATH = str(PROJECT_ROOT / "ball_tracking_result.csv")
IMGSZ = 1280            # الكرة صغيرة؛ استعمل 960 أو 640 إذا امتلأت ذاكرة GPU
CONF_MIN = 0.02        # منخفض لالتقاط الكرة السريعة، والمسار يصفّي الأخطاء
MAX_CANDIDATES = 10     # أقصى عدد مرشحين في الإطار

MAX_SPEED_WIDTHS = 2.5  # أقصى سرعة للكرة: عدد "عرض الصورة" في الثانية
JITTER_PX = 25          # سماحية اهتزاز الكشف والكاميرا
MAX_LINK_SEC = 0.8      # أقصى غياب يبقى بعده نفس المسار
MAX_FILL_SEC = 0.6     # أقصى فجوة نرسم فيها موقعاً مستكمَلاً
START_COST = 0.35       # كلفة بدء مسار جديد (ترفعها لتقليل الكشوفات الكاذبة)
CUT_THRESHOLD = 0.5     # أقل من هذا التشابه = تغيير لقطة
MIN_RUN = 2             # أقل عدد كشوفات في سلسلة حتى تُقبل
RUN_GAP = 3             # أكبر فارق إطارات داخل السلسلة الواحدة


def detect_all(model, device):
    """المرور الأول: المرشحون لكل إطار + رقم اللقطة."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    candidates, shots = [], []
    prev_hist, shot = None, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None and cv2.compareHist(
                prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_THRESHOLD:
            shot += 1
        prev_hist = hist
        shots.append(shot)

        result = model.predict(frame, imgsz=IMGSZ, conf=CONF_MIN,
                               device=device, verbose=False)[0]
        found = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                found.append({
                    "x": (x1 + x2) / 2, "y": (y1 + y2) / 2,
                    "box": (x1, y1, x2, y2),
                    "conf": float(box.conf[0]),
                })
        found.sort(key=lambda d: d["conf"], reverse=True)
        candidates.append(found[:MAX_CANDIDATES])

        if len(candidates) % 50 == 0:
            print(f"Detection: {len(candidates)} frames")

    cap.release()
    return candidates, shots, fps, width, height


def select_path(candidates, shots, fps, width):
    """المرور الثاني: أفضل سلسلة كشوفات على كامل الفيديو."""
    max_step = MAX_SPEED_WIDTHS * width / fps
    max_link = max(1, round(MAX_LINK_SEC * fps))

    nodes = []                 # (frame, detection, score, parent)
    by_frame = []
    best_before = (0.0, None)  # أفضل مسار منتهٍ: (score, node index)

    for f, dets in enumerate(candidates):
        current = []
        for det in dets:
            reward = det["conf"] + 0.1
            # بدء مقطع جديد
            score = best_before[0] + reward - START_COST
            parent = best_before[1]

            # أو متابعة مقطع موجود
            for g in range(max(0, f - max_link), f):
                if shots[g] != shots[f]:
                    continue
                gap = f - g
                limit = max_step * gap + JITTER_PX
                for i in by_frame[g]:
                    _, prev, prev_score, _ = nodes[i]
                    dist = math.hypot(det["x"] - prev["x"], det["y"] - prev["y"])
                    if dist > limit:
                        continue
                    s = (prev_score + reward
                         - 0.3 * dist / limit - 0.03 * (gap - 1))
                    if s > score:
                        score, parent = s, i

            current.append(len(nodes))
            nodes.append((f, det, score, parent))
        by_frame.append(current)

        # لا يصبح المسار "منتهياً" إلا بعد تجاوز مهلة الربط
        old = f - max_link
        if old >= 0:
            for i in by_frame[old]:
                if nodes[i][2] > best_before[0]:
                    best_before = (nodes[i][2], i)

    path = {}
    if nodes:
        i = max(range(len(nodes)), key=lambda k: nodes[k][2])
        while i is not None:
            f, det, _, parent = nodes[i]
            path[f] = det
            i = parent
    return path


def drop_sporadic(path, shots, fps, width):
    """يقسم المسار إلى سلاسل شبه متتالية ويحذف القصيرة (غالباً كشوفات كاذبة)."""
    max_step = MAX_SPEED_WIDTHS * width / fps
    runs, prev = [], None
    for f in sorted(path):
        new_run = prev is None or f - prev > RUN_GAP or shots[f] != shots[prev]
        if not new_run:
            dist = math.hypot(path[f]["x"] - path[prev]["x"],
                              path[f]["y"] - path[prev]["y"])
            new_run = dist > max_step * (f - prev) + JITTER_PX
        if new_run:
            runs.append([])
        runs[-1].append(f)
        prev = f

    return {f: path[f] for run in runs if len(run) >= MIN_RUN for f in run}


def build_track(path, shots, fps):
    """كشوفات حقيقية + استكمال الفجوات القصيرة داخل نفس اللقطة."""
    max_fill = round(MAX_FILL_SEC * fps)
    track = {f: ("DETECTED", d["x"], d["y"], d) for f, d in path.items()}
    frames = sorted(path)

    for a, b in zip(frames, frames[1:]):
        missing = b - a - 1
        if not 0 < missing <= max_fill or shots[a] != shots[b]:
            continue
        for f in range(a + 1, b):
            t = (f - a) / (b - a)
            x = path[a]["x"] + t * (path[b]["x"] - path[a]["x"])
            y = path[a]["y"] + t * (path[b]["y"] - path[a]["y"])
            track[f] = ("INTERPOLATED", x, y, None)
    return track


def render(track, fps, width, height):
    """المرور الثالث: كتابة الفيديو وملف CSV."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError("VideoWriter failed to initialize")

    written = 0
    with open(CSV_PATH, "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["frame", "status", "x", "y", "confidence"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            status, x, y, det = track.get(written, ("NONE", None, None, None))

            if status != "NONE":
                point = (int(x), int(y))
                if det is not None:
                    color, label = (0, 255, 0), f"DETECTED {det['conf']:.2f}"
                    x1, y1, x2, y2 = map(int, det["box"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, point, 4, color, -1)
                else:
                    color, label = (0, 255, 255), "INTERPOLATED"
                    cv2.circle(frame, point, 8, color, 2)
                cv2.putText(frame, label, (point[0] + 10, point[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            cv2.putText(frame, f"Frame: {written + 1}", (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            out.write(frame)
            log.writerow([
                written + 1, status,
                "" if x is None else round(x, 1),
                "" if y is None else round(y, 1),
                "" if det is None else round(det["conf"], 3),
            ])
            written += 1

    cap.release()
    out.release()
    return written


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name(0) if device == 0 else "CPU")

    model = YOLO(MODEL_PATH)
    candidates, shots, fps, width, height = detect_all(model, device)
    if not candidates:
        raise RuntimeError("No frames read from video")

    path = select_path(candidates, shots, fps, width)
    path = drop_sporadic(path, shots, fps, width)
    track = build_track(path, shots, fps)
    written = render(track, fps, width, height)

    # التحقق من أن الفيديو الناتج قابل للقراءة
    check = cv2.VideoCapture(OUTPUT_PATH)
    readable, _ = check.read()
    check.release()
    if not readable:
        raise RuntimeError("Output video is not readable")

    print("\n========== RESULTS ==========")
    print("Frames:", written)
    print("Detected:", len(path))
    print("Interpolated:", len(track) - len(path))
    print("No position:", written - len(track))
    print("Video:", os.path.abspath(OUTPUT_PATH))
    print("CSV:", os.path.abspath(CSV_PATH))


if __name__ == "__main__":
    main()
