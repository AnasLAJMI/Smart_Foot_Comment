
from collections import deque
from math import hypot


class ShotDetector:
    def __init__(
        self,
        min_speed=250,
        min_acceleration=500,
        history_size=8,
        cooldown=1.5
    ):
        self.min_speed = min_speed
        self.min_acceleration = min_acceleration
        self.history = deque(maxlen=history_size)
        self.cooldown = cooldown
        self.last_shot_time = -cooldown

    def update(self, ball, timestamp):
        if ball is None:
            return None

        position = ball["position"]
        speed = ball["speed_pixels_per_second"]

        if speed is None:
            return None

        self.history.append({
            "time": timestamp,
            "position": position,
            "speed": speed
        })

        if len(self.history) < 3:
            return None

        previous = self.history[-2]
        dt = timestamp - previous["time"]

        if dt <= 0:
            return None

        acceleration = (
            speed - previous["speed"]
        ) / dt

        if timestamp - self.last_shot_time < self.cooldown:
            return None

        if (
            speed >= self.min_speed
            and acceleration >= self.min_acceleration
        ):
            self.last_shot_time = timestamp

            return {
                "event": "SHOT",
                "time": timestamp,
                "position": position,
                "speed": round(speed, 2),
                "acceleration": round(acceleration, 2)
            }

        return None
