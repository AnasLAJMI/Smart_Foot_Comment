from collections import deque
from math import exp, hypot

import numpy as np

DETECTED = "DETECTED"
PREDICTED = "PREDICTED"


class BallTracker:
    """تتبع كرة واحدة باستعمال مرشّح كالمان (سرعة ثابتة).

    update() ترجع قاموساً فيه status = DETECTED أو PREDICTED،
    أو None إذا لم توجد كرة أو لم يعد التوقع موثوقاً.
    """

    def __init__(
        self,
        start_conf=0.50,      # أقل ثقة لبدء التتبع
        reacquire_conf=0.70,  # ثقة تسمح بالانتقال إلى موضع بعيد
        max_speed=900,        # هامش البحث (بكسل/ثانية)
        base_gate=40,         # هامش ثابت بالبكسل
        max_gate=180,         # أقصى مسافة بحث
        max_predict=0.4,      # أقصى مدة توقع تُعرض (ثانية)
        max_gap=1.0,          # بعدها يُلغى التتبع (ثانية)
        speed_window=0.2,     # نافذة حساب السرعة (ثانية)
        accel_noise=1500,     # مقدار تغير الحركة المتوقع (بكسل/ثانية²)
        measure_noise=4,      # خطأ الكاشف (بكسل)
        max_std=60,           # أقصى عدم يقين مقبول للتوقع (بكسل)
        confirm_conf=0.35,    # ثقة المرشح عند استرجاع الكرة الضائعة
        confirm_hits=3,       # عدد مرات ظهوره قبل قبوله
    ):
        self.start_conf = start_conf
        self.reacquire_conf = reacquire_conf
        self.max_speed = max_speed
        self.base_gate = base_gate
        self.max_gate = max_gate
        self.max_predict = max_predict
        self.max_gap = max_gap
        self.speed_window = speed_window
        self.accel_noise = accel_noise
        self.measure_noise = measure_noise
        self.max_std = max_std
        self.confirm_conf = confirm_conf
        self.confirm_hits = confirm_hits
        self.pending = []  # مرشحون للاسترجاع: (time, (x, y), hits)
        self.reset()

    def reset(self):
        self.history = deque()  # المواضع المكتشفة فعلاً فقط: (time, (x, y))
        self.state = None       # [x, y, vx, vy]
        self.P = None           # عدم اليقين
        self.time = None        # وقت الحالة

    # ---------- الواجهة ----------

    def update(self, detections, timestamp):
        if self.history and timestamp - self.history[-1][0] > self.max_gap:
            self.reset()

        if self.state is not None:
            self._predict(timestamp)

        ball = self._select(detections or [], timestamp)
        if ball is None:
            return self._prediction(timestamp)

        self.pending = []
        position = ball["position"]
        if self.state is None:
            self._start(position, timestamp)
        else:
            self._correct(position, ball["confidence"])

        self.history.append((timestamp, position))
        while (len(self.history) > 2
               and timestamp - self.history[0][0] > self.speed_window):
            self.history.popleft()

        return {
            "status": DETECTED,
            "position": position,
            "confidence": ball["confidence"],
            "speed_pixels_per_second": self._speed(),
        }

    def predicted_position(self, timestamp):
        """الموضع المتوقع دون تغيير حالة المتتبّع (لقص منطقة البحث)."""
        if self.state is None:
            return None
        dt = max(0.0, timestamp - self.time)
        x, y, vx, vy = self.state
        return (round(float(x + vx * dt)), round(float(y + vy * dt)))

    def is_lost(self, timestamp):
        return (self.state is None
                or timestamp - self.history[-1][0] > self.max_predict)

    def pending_position(self, timestamp):
        """موضع مرشح ينتظر التأكيد (إن وجد)."""
        recent = [p for p in self.pending if timestamp - p[0] <= 0.2]
        return max(recent, key=lambda p: p[2])[1] if recent else None

    def _confirm(self, detections, timestamp):
        """يقبل كرة جديدة إذا ظهرت في نفس المنطقة عدة مرات متتالية."""
        old = [p for p in self.pending if timestamp - p[0] <= 0.2]
        new, matched, ready = [], set(), []

        for d in detections:
            if d["confidence"] < self.confirm_conf:
                continue
            x, y = d["position"]
            hits = 1
            for i, (_, (px, py), h) in enumerate(old):
                if hypot(x - px, y - py) <= 60:
                    hits = max(hits, h + 1)
                    matched.add(i)
            new.append((timestamp, (x, y), hits))
            if hits >= self.confirm_hits:
                ready.append(d)

        self.pending = new + [p for i, p in enumerate(old) if i not in matched]
        return max(ready, key=lambda d: d["confidence"]) if ready else None

    # ---------- كالمان ----------

    def _start(self, position, timestamp):
        self.state = np.array([position[0], position[1], 0.0, 0.0])
        self.P = np.diag([self.measure_noise ** 2] * 2 + [500.0 ** 2] * 2)
        self.time = timestamp

    def _predict(self, timestamp):
        dt = timestamp - self.time
        if dt <= 0:
            return

        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + G @ G.T * self.accel_noise ** 2
        self.time = timestamp

        # عند غياب الكرة نخفف السرعة تدريجياً حتى لا "يطير" التوقع
        if self.history and timestamp - self.history[-1][0] > 0.1:
            self.state[2:] *= exp(-dt / 0.5)

    def _correct(self, position, confidence):
        H = np.eye(2, 4)
        R = np.eye(2) * self.measure_noise ** 2 / max(confidence, 0.1)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ (np.array(position, dtype=float) - H @ self.state)
        self.P = (np.eye(4) - K @ H) @ self.P

    def _prediction(self, timestamp):
        if self.state is None:
            return None

        missing = timestamp - self.history[-1][0]
        std = float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))
        # بكشف واحد فقط لا نعرف اتجاه الكرة، فلا نتوقع
        if len(self.history) < 2 or missing > self.max_predict or std > self.max_std:
            return None

        return {
            "status": PREDICTED,
            "position": (round(float(self.state[0])), round(float(self.state[1]))),
            "confidence": None,
            "speed_pixels_per_second": None,  # لا سرعة لموضع غير مرصود
        }

    # ---------- اختيار الكرة والسرعة ----------

    def _select(self, detections, timestamp):
        if not detections:
            return None

        best = max(detections, key=lambda d: d["confidence"])

        if self.state is None:
            if best["confidence"] >= self.start_conf:
                return best
            return self._confirm(detections, timestamp)

        last_t, (lx, ly) = self.history[-1]
        px, py = self.state[0], self.state[1]
        gate = min(self.base_gate + self.max_speed * (timestamp - last_t),
                   self.max_gate)

        def distance(d):
            x, y = d["position"]
            return min(hypot(x - px, y - py), hypot(x - lx, y - ly))

        near = [d for d in detections if distance(d) <= gate]
        if near:
            return max(near, key=lambda d: d["confidence"] - 0.5 * distance(d) / gate)

        if best["confidence"] >= self.reacquire_conf:
            self.reset()
            return best

        # الكرة غائبة منذ مدة: نبحث في كل الصورة مع التأكيد
        if timestamp - last_t > 0.15:
            ball = self._confirm(detections, timestamp)
            if ball is not None:
                self.reset()
                return ball

        return None

    def _speed(self):
        if len(self.history) < 2:
            return None
        (t0, (x0, y0)), (t1, (x1, y1)) = self.history[0], self.history[-1]
        if t1 <= t0:
            return None
        return hypot(x1 - x0, y1 - y0) / (t1 - t0)